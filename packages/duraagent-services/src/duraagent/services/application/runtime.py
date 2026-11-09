"""Service application boundary translating requests into Harness operations."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from types import CoroutineType
from typing import Any

from duraagent.harness.codec import decode_event, encode_event
from duraagent.harness.domain import (
    ModelResultEvent,
    ModelSettings,
    ResumeRequestedEvent,
    SessionChoices,
    ToolReportedEvent,
    ToolResponse,
    TurnLimitReachedEvent,
    UserInputEvent,
)
from duraagent.harness.domain._validation import nonblank
from duraagent.harness.domain.events import Event, new_id
from duraagent.harness.runtime import (
    ExecutionNotFoundError,
    InputRejectedError,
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
        admission = await self._admit(message)
        return await self._advance(session_id, admission)

    @_operation
    async def resume(self, *, session_id: str, input_id: str | None = None) -> SessionView:
        with _request_values():
            event = ResumeRequestedEvent(
                session_id=session_id, event_id=new_id() if input_id is None else input_id
            )
        await self._admit(event)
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
    async def submit_event(
        self,
        *,
        session_id: str,
        event: dict[str, Json],
    ) -> SessionView:
        with _request_values():
            incoming = decode_event(json.dumps(event, allow_nan=False))
            if incoming.session_id != session_id:
                raise ValueError("Event belongs to another Session")
        admission = await self._admit(incoming)
        return await self._advance(session_id, admission)

    @_operation
    async def submit_tool_result(
        self,
        *,
        session_id: str,
        call_id: str,
        execution_id: str,
        result: Json,
        outcome: Outcome = "succeeded",
    ) -> SessionView:
        with _request_values():
            event = ToolReportedEvent(
                session_id=session_id,
                report=ToolResponse(
                    session_id=session_id,
                    call_id=call_id,
                    execution_id=execution_id,
                    result=result,
                    outcome=outcome,
                ),
            )
        admission = await self._admit(event)
        return await self._advance(session_id, admission)

    async def _admit(self, event: Event) -> Admission:
        try:
            return await self._runtime.submit_event(event)
        except (InputRejectedError, ExecutionNotFoundError) as error:
            raise RequestError(code="invalid_request", message=str(error)) from error

    async def _advance(self, session_id: str, admission: Admission | None = None) -> SessionView:
        await self._runtime.wait_idle(session_id=session_id)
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
                if isinstance(event, ModelResultEvent) and calls[event.call_id].recipient is None
            ),
            None,
        )
        state: SessionState
        if not pending and isinstance(session.history[-1], TurnLimitReachedEvent):
            state = "idle"
        elif current is not None and (
            current.waiting or (current.request.kind == "tool" and current.start is not None)
        ):
            state = "waiting"
        elif request is not None or pending:
            state = "pending"
        elif latest is not None and latest.outcome == "failed":
            state = "failed"
        else:
            state = "idle"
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
                    "status": call.status,
                    "waiting": call.waiting,
                    "execution_id": call.execution_id,
                    "request": _event(call.request),
                    "start": _event(call.start) if call.start is not None else None,
                }
                for call in calls.values()
                if not call.finished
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
