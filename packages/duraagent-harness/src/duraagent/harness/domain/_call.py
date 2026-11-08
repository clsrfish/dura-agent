from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ._records import (
    CallFact,
    CallRequest,
    Fact,
    FinalResult,
    ModelCallRequest,
    ModelResult,
    OutcomeUnresolved,
    PrerequisitesRequired,
    ToolAssignment,
    ToolCallRequest,
    ToolResult,
)
from ._validation import json_equal, matches_schema, nonblank

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ._session import Session


@dataclass(frozen=True, init=False, eq=False)
class Call:
    _session: Session
    _call_id: str

    def __init__(self, request: CallRequest, history: Iterable[Fact]):
        from ._session import Session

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
    def request(self) -> CallRequest:
        return deepcopy(self._session._requests[self._call_id])

    @property
    def parent(self) -> Call | None:
        identity = self.request.parent_request_id
        if identity is None:
            return None
        request = self._session._facts[identity]
        if not isinstance(request, CallRequest):
            raise ValueError("Parent must be a Call request")
        return Call._owned(self._session, request.call_id)

    @property
    def children(self) -> tuple[Call, ...]:
        return tuple(
            Call._owned(self._session, request.call_id)
            for request in self._session._requests.values()
            if request.parent_request_id == self.request.fact_id
        )

    @property
    def _events(self) -> tuple[CallFact, ...]:
        return tuple(
            fact
            for fact in self._session._history
            if isinstance(fact, CallFact) and fact.call_id == self._call_id
        )

    @property
    def result(self) -> ModelResult | ToolResult | None:
        return next(
            (deepcopy(fact) for fact in self._events if isinstance(fact, ModelResult | ToolResult)),
            None,
        )

    @property
    def model_result(self) -> ModelResult | None:
        result = self.result
        return result if isinstance(result, ModelResult) else None

    @property
    def tool_result(self) -> ToolResult | None:
        result = self.result
        return result if isinstance(result, ToolResult) else None

    @property
    def finished(self) -> bool:
        return self.result is not None

    @property
    def outcome(self) -> str | None:
        result = self.result
        return result.outcome if result is not None else None

    @property
    def unresolved(self) -> OutcomeUnresolved | None:
        if self.finished:
            return None
        return next(
            (
                deepcopy(fact)
                for fact in reversed(self._events)
                if isinstance(fact, OutcomeUnresolved)
            ),
            None,
        )

    @property
    def blocked(self) -> bool:
        return self.unresolved is not None

    @property
    def dependency_wait(self) -> CallRequest | PrerequisitesRequired | None:
        if self.finished or self.blocked:
            return None
        wait = next(
            (fact for fact in reversed(self._events) if isinstance(fact, PrerequisitesRequired)),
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
    def assignment(self) -> ToolAssignment | None:
        return next(
            (deepcopy(fact) for fact in self._events if isinstance(fact, ToolAssignment)), None
        )

    @property
    def pending_assignment(self) -> ToolAssignment | None:
        return (
            self.assignment
            if not self.finished and not self.blocked and self.dependency_wait is None
            else None
        )

    def request_child(
        self, request: CallRequest, *, key: str, origin_id: str | None = None
    ) -> CallRequest:
        nonblank(key, "child key")
        if self.finished or self.blocked or self.dependency_wait is not None:
            raise ValueError("Child work requires a runnable parent")
        if request.session_id != self.request.session_id or request.parent_request_id is not None:
            raise ValueError("Child work must be an unowned proposal in this Session")
        return replace(
            request,
            parent_request_id=self.request.fact_id,
            child_key=key,
            origin_id=origin_id,
            correlation_id=self.request.correlation_id,
        )

    def _check_transition(self, fact: CallFact, *, abandoned: bool = False) -> None:
        request = self.request
        if fact.call_id != request.call_id or fact.session_id != request.session_id:
            raise ValueError("Lifecycle record belongs to a different Call")
        if self.finished:
            raise ValueError("A Final result cannot be replaced or reopened")
        if self.blocked:
            if not isinstance(fact, FinalResult) or fact.confirmation is None:
                raise ValueError("Unresolved work requires explicit confirmation")
        elif isinstance(fact, FinalResult) and fact.confirmation is not None:
            raise ValueError("Only unresolved work can be confirmed")
        if self.dependency_wait is not None and not abandoned:
            raise ValueError("Call prerequisites have not completed")
        if isinstance(fact, ToolAssignment):
            self._check_assignment(fact)
        elif isinstance(fact, ModelResult | ToolResult):
            self._check_result(fact, abandoned=abandoned)
        elif isinstance(fact, OutcomeUnresolved) and fact.evidence is not None:
            expected = ModelResult if isinstance(request, ModelCallRequest) else ToolResult
            if not isinstance(fact.evidence, expected):
                raise ValueError("Evidence has the wrong Call family")

    def _check_assignment(self, assignment: ToolAssignment) -> None:
        request = self.request
        if not isinstance(request, ToolCallRequest) or self.assignment is not None:
            raise ValueError("Only an unassigned Tool Call can be assigned")
        if any(not child.finished for child in self.children):
            raise ValueError("Child work must complete before assignment")
        if assignment.tool_name != request.name or not json_equal(
            assignment.terms.arguments, request.arguments
        ):
            raise ValueError("Assignment changed the requested work")

    def _check_result(self, result: ModelResult | ToolResult, *, abandoned: bool) -> None:
        request = self.request
        if isinstance(request, ModelCallRequest) != isinstance(result, ModelResult):
            raise ValueError("Result has the wrong Call family")
        if result.outcome == "succeeded" and any(not child.finished for child in self.children):
            raise ValueError("Children must finish before successful parent completion")
        if abandoned and (self.assignment is not None or result.outcome != "failed"):
            raise ValueError("Abandonment may only fail queued, unassigned work")
        if isinstance(request, ToolCallRequest) and isinstance(result, ToolResult):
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
                    if result.assignment_id != assignment.fact_id or result.received_at is None:
                        raise ValueError("Tool result requires its assignment and receipt time")
                    deadline = assignment.terms.expires_at
                    if deadline is not None and result.received_at >= deadline:
                        raise ValueError("Tool receipt missed its deadline")
                    if result.outcome == "succeeded":
                        matches_schema(result.result, assignment.terms.result_schema)
