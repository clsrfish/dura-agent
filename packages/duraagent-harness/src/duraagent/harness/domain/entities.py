"""Call entities owned and reconstructed by the Session aggregate."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ._validation import json_equal, matches_schema, nonblank
from .events import (
    CallEvent,
    CallRequestEvent,
    Event,
    FinalResultEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    OutcomeUnresolvedEvent,
    PrerequisitesRequiredEvent,
    ToolAssignmentEvent,
    ToolCallRequestEvent,
    ToolResultEvent,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .aggregate_roots import Session


@dataclass(frozen=True, init=False, eq=False)
class Call:
    _session: Session
    _call_id: str

    def __init__(self, request: CallRequestEvent, history: Iterable[Event]):
        from .aggregate_roots import Session

        session = Session.replay(history)
        if session._requests.get(request.call_id) != request:
            raise ValueError("A Call requires its accepted request")
        object.__setattr__(self, "_session", session)
        object.__setattr__(self, "_call_id", request.call_id)

    @classmethod
    def _owned(cls, session: Session, call_id: str) -> Call:
        call = object.__new__(cls)
        object.__setattr__(call, "_session", session)
        object.__setattr__(call, "_call_id", call_id)
        return call

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Call)
            and self._call_id == other._call_id
            and self._session._history == other._session._history
        )

    @property
    def request(self) -> CallRequestEvent:
        return deepcopy(self._session._requests[self._call_id])

    @property
    def parent(self) -> Call | None:
        identity = self.request.parent_request_id
        if identity is None:
            return None
        request = self._session._events[identity]
        if not isinstance(request, CallRequestEvent):
            raise ValueError("Parent must be a Call request")
        return Call._owned(self._session, request.call_id)

    @property
    def children(self) -> tuple[Call, ...]:
        return tuple(
            Call._owned(self._session, request.call_id)
            for request in self._session._requests.values()
            if request.parent_request_id == self.request.event_id
        )

    @property
    def _events(self) -> tuple[CallEvent, ...]:
        return tuple(
            event
            for event in self._session._history
            if isinstance(event, CallEvent) and event.call_id == self._call_id
        )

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
    def unresolved(self) -> OutcomeUnresolvedEvent | None:
        if self.finished:
            return None
        return next(
            (
                deepcopy(event)
                for event in reversed(self._events)
                if isinstance(event, OutcomeUnresolvedEvent)
            ),
            None,
        )

    @property
    def blocked(self) -> bool:
        return self.unresolved is not None

    @property
    def dependency_wait(self) -> CallRequestEvent | PrerequisitesRequiredEvent | None:
        if self.finished or self.blocked:
            return None
        wait = next(
            (
                event
                for event in reversed(self._events)
                if isinstance(event, PrerequisitesRequiredEvent)
            ),
            self.request,
        )
        return (
            deepcopy(wait)
            if any(not self._session._complete(identity) for identity in wait.dependencies)
            else None
        )

    @property
    def dependencies(self) -> tuple[str, ...]:
        wait = self.dependency_wait
        return (
            tuple(
                identity for identity in wait.dependencies if not self._session._complete(identity)
            )
            if wait is not None
            else ()
        )

    @property
    def assignment(self) -> ToolAssignmentEvent | None:
        return next(
            (deepcopy(event) for event in self._events if isinstance(event, ToolAssignmentEvent)),
            None,
        )

    @property
    def pending_assignment(self) -> ToolAssignmentEvent | None:
        return (
            self.assignment
            if not self.finished and not self.blocked and self.dependency_wait is None
            else None
        )

    def request_child(
        self, request: CallRequestEvent, *, key: str, origin_id: str | None = None
    ) -> CallRequestEvent:
        nonblank(key, "child key")
        if self.finished or self.blocked or self.dependency_wait is not None:
            raise ValueError("Child work requires a runnable parent")
        if request.session_id != self.request.session_id or request.parent_request_id is not None:
            raise ValueError("Child work must be an unowned proposal in this Session")
        return replace(
            request,
            parent_request_id=self.request.event_id,
            child_key=key,
            origin_id=origin_id,
            correlation_id=self.request.correlation_id,
        )

    def _check_transition(self, event: CallEvent, *, abandoned: bool = False) -> None:
        request = self.request
        if event.call_id != request.call_id or event.session_id != request.session_id:
            raise ValueError("Lifecycle record belongs to a different Call")
        if self.finished:
            raise ValueError("A Final result cannot be replaced or reopened")
        if self.blocked:
            if not isinstance(event, FinalResultEvent) or event.confirmation is None:
                raise ValueError("Unresolved work requires explicit confirmation")
        elif isinstance(event, FinalResultEvent) and event.confirmation is not None:
            raise ValueError("Only unresolved work can be confirmed")
        if self.dependency_wait is not None and not abandoned:
            raise ValueError("Call prerequisites have not completed")
        if isinstance(event, ToolAssignmentEvent):
            self._check_assignment(event)
        elif isinstance(event, ModelResultEvent | ToolResultEvent):
            self._check_result(event, abandoned=abandoned)
        elif isinstance(event, OutcomeUnresolvedEvent) and event.evidence is not None:
            expected = (
                ModelResultEvent if isinstance(request, ModelCallRequestEvent) else ToolResultEvent
            )
            if not isinstance(event.evidence, expected):
                raise ValueError("Evidence has the wrong Call family")

    def _check_assignment(self, assignment: ToolAssignmentEvent) -> None:
        request = self.request
        if not isinstance(request, ToolCallRequestEvent) or self.assignment is not None:
            raise ValueError("Only an unassigned Tool Call can be assigned")
        if any(not child.finished for child in self.children):
            raise ValueError("Child work must complete before assignment")
        if assignment.tool_name != request.name or not json_equal(
            assignment.terms.arguments, request.arguments
        ):
            raise ValueError("Assignment changed the requested work")

    def _check_result(self, result: ModelResultEvent | ToolResultEvent, *, abandoned: bool) -> None:
        request = self.request
        if isinstance(request, ModelCallRequestEvent) != isinstance(result, ModelResultEvent):
            raise ValueError("Result has the wrong Call family")
        if result.outcome == "succeeded" and any(not child.finished for child in self.children):
            raise ValueError("Children must finish before successful parent completion")
        if abandoned and (self.assignment is not None or result.outcome != "failed"):
            raise ValueError("Abandonment may only fail queued, unassigned work")
        if isinstance(request, ToolCallRequestEvent) and isinstance(result, ToolResultEvent):
            if (result.model_call_id, result.proposal_id) != (
                request.model_call_id,
                request.proposal_id,
            ):
                raise ValueError("Tool result changed its proposal origin")
            assignment = self.assignment
            if result.outcome == "succeeded" and assignment is None:
                raise ValueError("Unassigned work cannot succeed")
            if result.confirmation is None:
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
