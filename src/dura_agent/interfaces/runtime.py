"""Host-side adaptation of an existing Runtime to the client protocol."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from types import CoroutineType
from typing import Any

from dura_agent.application import (
    AnswerRejectedError,
    ConfirmationRejectedError,
    QuestionNotOpenError,
    RunLeaseLostError,
    SessionBindingError,
    SessionNotFoundError,
)
from dura_agent.application._contracts import Admission
from dura_agent.application._runtime import Runtime
from dura_agent.codec import encode_fact
from dura_agent.domain import (
    ModelResult,
    ModelSettings,
    OutcomeConfirmation,
    Session,
    SessionChoices,
    UserInput,
)
from dura_agent.domain._records import Fact, new_id
from dura_agent.domain._validation import finite_json, nonblank

from .protocol import HistoryItem, Json, Outcome, RequestError, SessionState, SessionView


def _operation[**P, R](
    method: Callable[P, Awaitable[R]],
) -> Callable[P, CoroutineType[Any, Any, R]]:
    @wraps(method)
    async def execute(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return await method(*args, **kwargs)
        except SessionNotFoundError as error:
            raise RequestError(code="session_not_found", message=str(error)) from error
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


def _fact(fact: Fact) -> dict[str, Json]:
    value = json.loads(encode_fact(fact))
    if not isinstance(value, dict):
        raise TypeError("A Fact encoding must be a JSON object")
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
        if await self._runtime.store.read_history(session_id=session_id):
            raise RequestError(
                code="session_exists",
                message=f"Session already exists: {session_id}; use send or resume",
            )
        session = await self._runtime.create_session(
            session_id=session_id,
            config=choices,
        )
        return await self._snapshot(session)

    @_operation
    async def send(
        self,
        *,
        session_id: str,
        content: str,
        input_id: str | None = None,
    ) -> SessionView:
        with _request_values():
            message = UserInput(
                session_id=session_id,
                content=content,
                fact_id=new_id() if input_id is None else input_id,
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
        return await self._snapshot(await self._runtime.inspect(session_id=session_id))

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
                "fact": _fact(entry.fact),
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
        report = await self._snapshot(await self._runtime.restore(session_id=session_id))
        if admission is not None:
            if not isinstance(admission.item, Fact):
                raise TypeError("Client input admission must contain a Fact")
            report["admission"] = {"created": admission.created, "fact_id": admission.item.fact_id}
        return report

    async def _snapshot(self, session: Session) -> SessionView:
        pending = await self._runtime.store.pending_inputs(session_id=session.session_id)
        calls = session.calls
        request = session.next_request()
        current = calls.get(request.call_id) if request is not None else None
        latest = next(
            (
                fact
                for fact in reversed(session.history)
                if isinstance(fact, ModelResult) and calls[fact.call_id].parent is None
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
        required = {question.fact_id for question in session.required_questions}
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
                {"fact_id": fact.fact_id, "type": type(fact).__name__} for fact in pending
            ],
            "active_calls": [
                {
                    "call_id": call.request.call_id,
                    "kind": call.request.kind,
                    "dependencies": list(call.dependencies),
                    "assignment": _fact(call.assignment) if call.assignment is not None else None,
                    "unresolved": _fact(call.unresolved) if call.unresolved is not None else None,
                }
                for call in calls.values()
                if not call.finished
            ],
            "questions": [
                {
                    "question_id": question.fact_id,
                    "call_id": question.call_id,
                    "value": question.value,
                    "answer_kind": question.answer_kind,
                    "answer_version": question.answer_version,
                    "required": question.fact_id in required,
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
