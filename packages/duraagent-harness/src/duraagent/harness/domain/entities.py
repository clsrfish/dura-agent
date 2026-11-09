"""Call entities owned and reconstructed by the Session aggregate."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ._validation import matches_schema
from .events import (
    CallEvent,
    CallRequestEvent,
    CallStartedEvent,
    FinalResultEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ToolCallRequestEvent,
    ToolResultEvent,
)

if TYPE_CHECKING:
    from .aggregate_roots import Session


@dataclass(frozen=True, init=False, eq=False)
class ModelCall:
    _session: Session
    _request: ModelCallRequestEvent
    _events: tuple[CallEvent, ...]

    def __init__(self, session: Session, call_id: str):
        request, events = session._call_records(call_id)
        if not isinstance(request, ModelCallRequestEvent):
            raise ValueError("Request has the wrong Call family")
        object.__setattr__(self, "_session", session)
        object.__setattr__(self, "_request", request)
        object.__setattr__(self, "_events", events)

    @property
    def _call_id(self) -> str:
        return self._request.call_id

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, ModelCall)
            and self.request == other.request
            and self._events == other._events
            and self.derived == other.derived
        )

    @property
    def request(self) -> ModelCallRequestEvent:
        return deepcopy(self._request)

    @property
    def derived(self) -> tuple[ModelCall | ToolCall, ...]:
        return self._session.derived_calls(self._call_id)

    @property
    def recipient(self) -> tuple[str, str, str] | None:
        return self._session.call_recipient(self._call_id)

    @property
    def result(self) -> ModelResultEvent | None:
        return next(
            (deepcopy(event) for event in self._events if isinstance(event, ModelResultEvent)),
            None,
        )

    @property
    def finished(self) -> bool:
        return self.result is not None

    @property
    def outcome(self) -> str | None:
        result = self.result
        return result.outcome if result is not None else None

    @property
    def start(self) -> CallStartedEvent | None:
        return next(
            (deepcopy(event) for event in self._events if isinstance(event, CallStartedEvent)),
            None,
        )

    @property
    def status(self) -> str:
        return "completed" if self.finished else "executing" if self.start else "before"

    @property
    def execution_id(self) -> str | None:
        start = self.start
        return start.execution_id if start is not None else None

    @property
    def waiting(self) -> bool:
        return self._session.call_waiting(self._call_id)

    def received(self, point: str) -> tuple[ModelCall | ToolCall, ...]:
        return self._session.received_calls(self._call_id, point)

    def derive(self, request: CallRequestEvent, *, point: str, key: str) -> CallRequestEvent:
        return self._session.derive_call(self._call_id, request, point=point, key=key)

    def _check_transition(self, event: CallEvent, *, abandoned: bool = False) -> None:
        request = self.request
        if event.call_id != request.call_id or event.session_id != request.session_id:
            raise ValueError("Call record belongs to a different Call")
        if self.finished:
            raise ValueError("A Final result cannot be replaced or reopened")
        if isinstance(event, CallStartedEvent):
            if self.start is not None:
                raise ValueError("A Call can only start once")
            if event.result_spec is not None:
                raise ValueError("Model execution cannot carry Tool result constraints")
        elif isinstance(event, FinalResultEvent):
            if not isinstance(event, ModelResultEvent):
                raise ValueError("Result has the wrong Call family")
            if abandoned and (self.start is not None or event.outcome != "failed"):
                raise ValueError("Abandonment may only fail queued, undelivered work")
        else:
            raise ValueError("Unknown Call transition")


@dataclass(frozen=True, init=False, eq=False)
class ToolCall:
    _session: Session
    _request: ToolCallRequestEvent
    _events: tuple[CallEvent, ...]

    def __init__(self, session: Session, call_id: str):
        request, events = session._call_records(call_id)
        if not isinstance(request, ToolCallRequestEvent):
            raise ValueError("Request has the wrong Call family")
        object.__setattr__(self, "_session", session)
        object.__setattr__(self, "_request", request)
        object.__setattr__(self, "_events", events)

    @property
    def _call_id(self) -> str:
        return self._request.call_id

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, ToolCall)
            and self.request == other.request
            and self._events == other._events
            and self.derived == other.derived
        )

    @property
    def request(self) -> ToolCallRequestEvent:
        return deepcopy(self._request)

    @property
    def derived(self) -> tuple[ModelCall | ToolCall, ...]:
        return self._session.derived_calls(self._call_id)

    @property
    def recipient(self) -> tuple[str, str, str] | None:
        return self._session.call_recipient(self._call_id)

    @property
    def result(self) -> ToolResultEvent | None:
        return next(
            (deepcopy(event) for event in self._events if isinstance(event, ToolResultEvent)),
            None,
        )

    @property
    def finished(self) -> bool:
        return self.result is not None

    @property
    def outcome(self) -> str | None:
        result = self.result
        return result.outcome if result is not None else None

    @property
    def start(self) -> CallStartedEvent | None:
        return next(
            (deepcopy(event) for event in self._events if isinstance(event, CallStartedEvent)),
            None,
        )

    @property
    def status(self) -> str:
        return "completed" if self.finished else "executing" if self.start else "before"

    @property
    def execution_id(self) -> str | None:
        start = self.start
        return start.execution_id if start is not None else None

    @property
    def waiting(self) -> bool:
        return self._session.call_waiting(self._call_id)

    def received(self, point: str) -> tuple[ModelCall | ToolCall, ...]:
        return self._session.received_calls(self._call_id, point)

    def derive(self, request: CallRequestEvent, *, point: str, key: str) -> CallRequestEvent:
        return self._session.derive_call(self._call_id, request, point=point, key=key)

    def _check_transition(self, event: CallEvent, *, abandoned: bool = False) -> None:
        request = self.request
        if event.call_id != request.call_id or event.session_id != request.session_id:
            raise ValueError("Call record belongs to a different Call")
        if self.finished:
            raise ValueError("A Final result cannot be replaced or reopened")
        if isinstance(event, CallStartedEvent):
            if self.start is not None:
                raise ValueError("A Call can only start once")
            if event.result_spec is None:
                raise ValueError("Tool execution requires a result specification")
            return
        if not isinstance(event, FinalResultEvent):
            raise ValueError("Unknown Call transition")
        if not isinstance(event, ToolResultEvent):
            raise ValueError("Result has the wrong Call family")
        if abandoned and (self.start is not None or event.outcome != "failed"):
            raise ValueError("Abandonment may only fail queued, undelivered work")
        result = event
        if (result.model_call_id, result.proposal_id) != (
            request.model_call_id,
            request.proposal_id,
        ):
            raise ValueError("Tool result changed its proposal origin")
        start = self.start
        if result.outcome == "succeeded" and start is None:
            raise ValueError("Unstarted work cannot succeed")
        if start is None and result.execution_id is not None:
            raise ValueError("Result refers to an unknown execution")
        if start is not None and (result.outcome == "succeeded" or result.execution_id is not None):
            if result.execution_id != start.execution_id or result.received_at is None:
                raise ValueError("Tool result requires its execution identity and receipt time")
            if start.result_spec is None:
                raise ValueError("Tool execution has no result specification")
            deadline = start.result_spec.expires_at
            if deadline is not None and result.received_at >= deadline:
                raise ValueError("Tool response missed its deadline")
            if result.outcome == "succeeded":
                matches_schema(result.result, start.result_spec.result_schema)
