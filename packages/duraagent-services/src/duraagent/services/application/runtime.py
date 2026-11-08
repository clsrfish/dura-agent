"""Service application boundary translating requests into Harness operations."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from types import CoroutineType
from typing import Any

from duraagent.harness.codec import encode_event
from duraagent.harness.domain import (
    ModelResultEvent,
    ModelSettings,
    OutcomeConfirmation,
    SessionChoices,
    UserInputEvent,
)
from duraagent.harness.domain._validation import finite_json, nonblank
from duraagent.harness.domain.events import Event, new_id
from duraagent.harness.runtime import (
    AnswerRejectedError,
    ConfirmationRejectedError,
    QuestionNotOpenError,
    RunLeaseLostError,
    Runtime,
    SessionAlreadyExistsError,
    SessionBindingError,
    SessionNotFoundError,
)
from duraagent.harness.runtime._contracts import Admission
from duraagent.services.protocol.contracts import (
    HistoryItem,
    Json,
    Outcome,
    RequestError,
    SessionState,
    SessionView,
)


def _operation[**P, R](
    method: Callable[P, Awaitable[R]],
) -> Callable[P, CoroutineType[Any, Any, R]]:
    @wraps(method)
    async def execute(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return await method(*args, **kwargs)
        except SessionNotFoundError as error:
            raise RequestError(code="session_not_found", message=str(error)) from error
        except SessionAlreadyExistsError as error:
            raise RequestError(code="session_exists", message=str(error)) from error
        except SessionBindingError as error:
            raise RequestError(code="binding_mismatch", message=str(error)) from error
        except QuestionNotOpenError as error:
            raise RequestError(code="question_not_open", message=str(error)) from error
        except AnswerRejectedError as error:
            raise RequestError(code="answer_rejected", message=str(error)) from error
        except ConfirmationRejectedError as error:
            raise RequestError(code="confirmation_rejected", message=str(error)) from error
        except RunLeaseLostError as error:
            raise RequestError(code="execution_conflict", message=str(error)) from error

    return execute


@contextmanager
def _request_values() -> Iterator[None]:
    try:
        yield
    except ValueError as error:
        raise RequestError(code="invalid_request", message=str(error)) from error


def _event(event: Event) -> dict[str, Json]:
    value = json.loads(encode_event(event))
    if not isinstance(value, dict):
        raise TypeError("An Event encoding must be a JSON object")
    return value


class RuntimeEndpoint:
    """Expose a host-owned Runtime without exposing its objects to clients."""

    def __init__(self, runtime: Runtime):
        self._runtime = runtime

    @_operation
    async def create(
        self,
        *,
        session_id: str,
        model: str,
        system_prompt: str = "",
        reasoning_effort: str | None = None,
    ) -> SessionView:
        with _request_values():
            nonblank(session_id, "session_id")
            choices = SessionChoices(
                model=ModelSettings(name=model, reasoning_effort=reasoning_effort),
                system_prompt=system_prompt,
            )
        await self._runtime.create_session(
            session_id=session_id,
            config=choices,
            exist_ok=False,
        )
        return await self._snapshot(session_id)

    @_operation
    async def send(
        self,
        *,
        session_id: str,
        content: str,
        input_id: str | None = None,
    ) -> SessionView:
        with _request_values():
            message = UserInputEvent(
                session_id=session_id,
                content=content,
                event_id=new_id() if input_id is None else input_id,
            )
        admission = await self._runtime.submit_event(message)
        return await self._advance(session_id, admission)

    @_operation
    async def resume(self, *, session_id: str) -> SessionView:
        with _request_values():
            nonblank(session_id, "session_id")
        return await self._advance(session_id)

    @_operation
    async def status(self, *, session_id: str) -> SessionView:
        with _request_values():
            nonblank(session_id, "session_id")
        return await self._snapshot(session_id)

    @_operation
    async def history(self, *, session_id: str) -> list[HistoryItem]:
        with _request_values():
            nonblank(session_id, "session_id")
        entries = await self._runtime.store.read_history(session_id=session_id)
        if not entries:
            raise RequestError(code="session_not_found", message=f"Unknown Session: {session_id}")
        return [
            {
                "index": entry.index,
                "recorded_at": entry.recorded_at.isoformat(),
                "event": _event(entry.event),
            }
            for entry in entries
        ]

    @_operation
    async def answer(
        self,
        *,
        session_id: str,
        question_id: str,
        value: Json,
    ) -> SessionView:
        with _request_values():
            nonblank(session_id, "session_id")
            nonblank(question_id, "question_id")
            finite_json(value)
        admission = await self._runtime.answer_question(
            session_id=session_id,
            question_id=question_id,
            value=value,
        )
        return await self._advance(session_id, admission)

    @_operation
    async def confirm(
        self,
        *,
        session_id: str,
        call_id: str,
        outcome: Outcome,
        result: Json,
    ) -> SessionView:
        with _request_values():
            confirmation = OutcomeConfirmation(
                session_id=session_id,
                call_id=call_id,
                outcome=outcome,
                result=result,
            )
        await self._runtime.restore(session_id=session_id)
        await self._runtime.confirm_outcome(
            session_id=session_id,
            call_id=call_id,
            outcome=confirmation.outcome,
            result=confirmation.result,
        )
        return await self._advance(session_id)

    async def _advance(self, session_id: str, admission: Admission | None = None) -> SessionView:
        await self._runtime.run(session_id=session_id)
        report = await self._snapshot(session_id)
        if admission is not None:
            if not isinstance(admission.item, Event):
                raise TypeError("Client input admission must contain an Event")
            report["admission"] = {
                "created": admission.created,
                "event_id": admission.item.event_id,
            }
        return report

    async def _snapshot(self, session_id: str) -> SessionView:
        session, pending = await self._runtime.inspect_state(session_id=session_id)
        calls = session.calls
        request = session.next_request()
        current = calls.get(request.call_id) if request is not None else None
        latest = next(
            (
                event
                for event in reversed(session.history)
                if isinstance(event, ModelResultEvent) and calls[event.call_id].parent is None
            ),
            None,
        )
        state: SessionState
        if current is not None and current.blocked:
            state = "unresolved"
        elif current is not None and current.dependency_wait is not None:
            state = "waiting"
        elif request is not None or pending:
            state = "pending"
        elif latest is not None and latest.outcome == "failed":
            state = "failed"
        else:
            state = "idle"
        required = {question.event_id for question in session.required_questions}
        config = session.config
        return {
            "session_id": session.session_id,
            "choices": {
                "system_prompt": config.system_prompt,
                "model": {
                    "name": config.model.name,
                    "reasoning_effort": config.model.reasoning_effort,
                    "context_window_tokens": config.model.context_window_tokens,
                },
                "max_operations_per_run": config.max_operations_per_run,
                "tools": list(config.tools) if config.tools is not None else None,
            },
            "state": state,
            "pending_inputs": [
                {"event_id": event.event_id, "type": type(event).__name__} for event in pending
            ],
            "active_calls": [
                {
                    "call_id": call.request.call_id,
                    "kind": call.request.kind,
                    "dependencies": list(call.dependencies),
                    "assignment": _event(call.assignment) if call.assignment is not None else None,
                    "unresolved": _event(call.unresolved) if call.unresolved is not None else None,
                }
                for call in calls.values()
                if not call.finished
            ],
            "questions": [
                {
                    "question_id": question.event_id,
                    "call_id": question.call_id,
                    "value": question.value,
                    "answer_kind": question.answer_kind,
                    "answer_version": question.answer_version,
                    "required": question.event_id in required,
                }
                for question in session.open_questions
            ],
            "latest_model_result": (
                {
                    "call_id": latest.call_id,
                    "outcome": latest.outcome,
                    "content": latest.content,
                    "error": latest.error,
                }
                if latest is not None
                else None
            ),
        }
