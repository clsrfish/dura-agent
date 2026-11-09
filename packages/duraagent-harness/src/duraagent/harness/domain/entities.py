"""Call entities owned and reconstructed by the Session aggregate."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ._validation import json_equal, matches_schema
from .events import (
    CallEvent,
    CallRequestEvent,
    CallStartedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ToolAssignmentEvent,
    ToolCallRequestEvent,
    ToolResultEvent,
)

if TYPE_CHECKING:
    from .aggregate_roots import Session


@dataclass(frozen=True, init=False, eq=False)
class Call:
    _session: Session
    _request: CallRequestEvent
    _events: tuple[CallEvent, ...]

    def __init__(self, session: Session, call_id: str):
        request, events = session._call_records(call_id)
        object.__setattr__(self, "_session", session)
        object.__setattr__(self, "_request", request)
        object.__setattr__(self, "_events", events)

    @property
    def _call_id(self) -> str:
        return self._request.call_id

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Call)
            and self.request == other.request
            and self._events == other._events
            and self.derived == other.derived
        )

    @property
    def request(self) -> CallRequestEvent:
        return deepcopy(self._request)

    @property
    def derived(self) -> tuple[Call, ...]:
        return self._session.derived_calls(self._call_id)

    @property
    def recipient(self) -> tuple[str, str, str] | None:
        return self._session.call_recipient(self._call_id)

    @property
    def result(self) -> ModelResultEvent | ToolResultEvent | None:
        return next(
            (
                deepcopy(event)
                for event in self._events
                if isinstance(event, ModelResultEvent | ToolResultEvent)
            ),
            None,
        )

    @property
    def model_result(self) -> ModelResultEvent | None:
        result = self.result
        return result if isinstance(result, ModelResultEvent) else None

    @property
    def tool_result(self) -> ToolResultEvent | None:
        result = self.result
        return result if isinstance(result, ToolResultEvent) else None

    @property
    def finished(self) -> bool:
        return self.result is not None

    @property
    def outcome(self) -> str | None:
        result = self.result
        return result.outcome if result is not None else None

    @property
    def start(self) -> CallStartedEvent | ToolAssignmentEvent | None:
        return next(
            (
                deepcopy(event)
                for event in self._events
                if isinstance(event, CallStartedEvent | ToolAssignmentEvent)
            ),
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

    def received(self, point: str) -> tuple[Call, ...]:
        return self._session.received_calls(self._call_id, point)

    @property
    def assignment(self) -> ToolAssignmentEvent | None:
        start = self.start
        return start if isinstance(start, ToolAssignmentEvent) else None

    @property
    def pending_assignment(self) -> ToolAssignmentEvent | None:
        return self.assignment if not self.finished and not self.waiting else None

    def derive(self, request: CallRequestEvent, *, point: str, key: str) -> CallRequestEvent:
        return self._session.derive_call(self._call_id, request, point=point, key=key)

    def _check_transition(self, event: CallEvent, *, abandoned: bool = False) -> None:
        request = self.request
        if event.call_id != request.call_id or event.session_id != request.session_id:
            raise ValueError("Call record belongs to a different Call")
        if self.finished:
            raise ValueError("A Final result cannot be replaced or reopened")
        if isinstance(event, CallStartedEvent):
            if not isinstance(request, ModelCallRequestEvent) or self.start is not None:
                raise ValueError("Only an unstarted Model Call can start")
        elif isinstance(event, ToolAssignmentEvent):
            if not isinstance(request, ToolCallRequestEvent) or self.start is not None:
                raise ValueError("Only an unassigned Tool Call can be assigned")
            if event.tool_name != request.name or not json_equal(
                event.terms.arguments, request.arguments
            ):
                raise ValueError("Assignment changed the requested work")
        elif isinstance(event, ModelResultEvent | ToolResultEvent):
            self._check_result(event, abandoned=abandoned)
        else:
            raise ValueError("Unknown Call transition")

    def _check_result(self, result: ModelResultEvent | ToolResultEvent, *, abandoned: bool) -> None:
        request = self.request
        if isinstance(request, ModelCallRequestEvent) != isinstance(result, ModelResultEvent):
            raise ValueError("Result has the wrong Call family")
        if abandoned and (self.start is not None or result.outcome != "failed"):
            raise ValueError("Abandonment may only fail queued, undelivered work")
        if isinstance(request, ToolCallRequestEvent) and isinstance(result, ToolResultEvent):
            if (result.model_call_id, result.proposal_id) != (
                request.model_call_id,
                request.proposal_id,
            ):
                raise ValueError("Tool result changed its proposal origin")
            assignment = self.assignment
            if result.outcome == "succeeded" and assignment is None:
                raise ValueError("Unassigned work cannot succeed")
            if assignment is None and result.assignment_id is not None:
                raise ValueError("Result refers to an unknown assignment")
            if assignment is not None and (
                result.outcome == "succeeded" or result.assignment_id is not None
            ):
                if result.assignment_id != assignment.event_id or result.received_at is None:
                    raise ValueError("Tool result requires its assignment and receipt time")
                deadline = assignment.terms.expires_at
                if deadline is not None and result.received_at >= deadline:
                    raise ValueError("Tool receipt missed its deadline")
                if result.outcome == "succeeded":
                    matches_schema(result.result, assignment.terms.result_schema)
