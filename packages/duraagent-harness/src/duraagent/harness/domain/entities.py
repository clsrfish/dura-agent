"""Call entities owned and reconstructed by the Session aggregate."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ._validation import json_equal, matches_schema
from .events import (
    CallAttemptFailedEvent,
    CallEvent,
    CallRequestEvent,
    CallRetryScheduledEvent,
    CallStartedEvent,
    FinalResultEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ToolCallRequestEvent,
    ToolResultEvent,
)

if TYPE_CHECKING:
    from .aggregate_roots import Session


def _check_attempt(
    event: CallAttemptFailedEvent | CallRetryScheduledEvent,
    start: CallStartedEvent | None,
    failure: CallAttemptFailedEvent | None,
    retry: CallRetryScheduledEvent | None,
) -> None:
    if start is None:
        raise ValueError("Attempt facts require a started Call")
    if isinstance(event, CallRetryScheduledEvent):
        if failure is None or event.causation_id != failure.event_id:
            raise ValueError("Retry must refer to this Call's latest failed attempt")
        if retry is not None:
            raise ValueError("The failed attempt already has a retry arrangement")


@dataclass(frozen=True, eq=False)
class ModelCall:
    _session: Session = field(repr=False)
    _request: ModelCallRequestEvent
    _start: CallStartedEvent | None = None
    _result: ModelResultEvent | None = None
    _attempt_failure: CallAttemptFailedEvent | None = None
    _retry: CallRetryScheduledEvent | None = None

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, ModelCall)
            and json_equal(
                (self.request, self.start, self.result, self.attempt_failure, self.retry),
                (other.request, other.start, other.result, other.attempt_failure, other.retry),
            )
            and self.derived == other.derived
        )

    @property
    def request(self) -> ModelCallRequestEvent:
        return deepcopy(self._request)

    @property
    def derived(self) -> tuple[ModelCall | ToolCall, ...]:
        return self._session.derived_calls(self._request.call_id)

    @property
    def recipient(self) -> tuple[str, str, str] | None:
        return self._session.call_recipient(self._request.call_id)

    @property
    def result(self) -> ModelResultEvent | None:
        return deepcopy(self._result)

    @property
    def attempt_failure(self) -> CallAttemptFailedEvent | None:
        return deepcopy(self._attempt_failure)

    @property
    def retry(self) -> CallRetryScheduledEvent | None:
        return deepcopy(self._retry)

    @property
    def finished(self) -> bool:
        return self.result is not None

    @property
    def outcome(self) -> str | None:
        result = self.result
        return result.outcome if result is not None else None

    @property
    def start(self) -> CallStartedEvent | None:
        return deepcopy(self._start)

    @property
    def status(self) -> str:
        return "completed" if self.finished else "executing" if self.start else "before"

    @property
    def waiting(self) -> bool:
        return self._session.call_waiting(self._request.call_id)

    def received(self, point: str) -> tuple[ModelCall | ToolCall, ...]:
        return self._session.received_calls(self._request.call_id, point)

    def derive(self, request: CallRequestEvent, *, point: str, key: str) -> CallRequestEvent:
        return self._session.derive_call(self._request.call_id, request, point=point, key=key)

    def _check_transition(self, event: CallEvent, *, abandoned: bool = False) -> None:
        request = self.request
        if event.call_id != request.call_id or event.session_id != request.session_id:
            raise ValueError("Call record belongs to a different Call")
        if self.finished:
            raise ValueError("A Final result cannot be replaced or reopened")
        if isinstance(event, CallAttemptFailedEvent | CallRetryScheduledEvent):
            _check_attempt(event, self.start, self.attempt_failure, self.retry)
        elif isinstance(event, CallStartedEvent):
            if self.start is not None:
                raise ValueError("A Call can only start once")
            if event.result_spec is not None or event.arguments is not None:
                raise ValueError("Model execution cannot carry Tool start constraints")
        elif isinstance(event, FinalResultEvent):
            if not isinstance(event, ModelResultEvent):
                raise ValueError("Result has the wrong Call family")
            if event.outcome == "succeeded" and self.start is None:
                raise ValueError("Unstarted work cannot succeed")
            if abandoned and (self.start is not None or event.outcome != "failed"):
                raise ValueError("Abandonment may only fail queued, undelivered work")
        else:
            raise ValueError("Unknown Call transition")


@dataclass(frozen=True, eq=False)
class ToolCall:
    _session: Session = field(repr=False)
    _request: ToolCallRequestEvent
    _start: CallStartedEvent | None = None
    _result: ToolResultEvent | None = None
    _attempt_failure: CallAttemptFailedEvent | None = None
    _retry: CallRetryScheduledEvent | None = None

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, ToolCall)
            and json_equal(
                (self.request, self.start, self.result, self.attempt_failure, self.retry),
                (other.request, other.start, other.result, other.attempt_failure, other.retry),
            )
            and self.derived == other.derived
        )

    @property
    def request(self) -> ToolCallRequestEvent:
        return deepcopy(self._request)

    @property
    def derived(self) -> tuple[ModelCall | ToolCall, ...]:
        return self._session.derived_calls(self._request.call_id)

    @property
    def recipient(self) -> tuple[str, str, str] | None:
        return self._session.call_recipient(self._request.call_id)

    @property
    def result(self) -> ToolResultEvent | None:
        return deepcopy(self._result)

    @property
    def attempt_failure(self) -> CallAttemptFailedEvent | None:
        return deepcopy(self._attempt_failure)

    @property
    def retry(self) -> CallRetryScheduledEvent | None:
        return deepcopy(self._retry)

    @property
    def finished(self) -> bool:
        return self.result is not None

    @property
    def outcome(self) -> str | None:
        result = self.result
        return result.outcome if result is not None else None

    @property
    def start(self) -> CallStartedEvent | None:
        return deepcopy(self._start)

    @property
    def status(self) -> str:
        return "completed" if self.finished else "executing" if self.start else "before"

    @property
    def waiting(self) -> bool:
        return self._session.call_waiting(self._request.call_id)

    def received(self, point: str) -> tuple[ModelCall | ToolCall, ...]:
        return self._session.received_calls(self._request.call_id, point)

    def derive(self, request: CallRequestEvent, *, point: str, key: str) -> CallRequestEvent:
        return self._session.derive_call(self._request.call_id, request, point=point, key=key)

    def _check_transition(self, event: CallEvent, *, abandoned: bool = False) -> None:
        request = self.request
        if event.call_id != request.call_id or event.session_id != request.session_id:
            raise ValueError("Call record belongs to a different Call")
        if self.finished:
            raise ValueError("A Final result cannot be replaced or reopened")
        if isinstance(event, CallAttemptFailedEvent | CallRetryScheduledEvent):
            _check_attempt(event, self.start, self.attempt_failure, self.retry)
            return
        if isinstance(event, CallStartedEvent):
            if self.start is not None:
                raise ValueError("A Call can only start once")
            if event.result_spec is None:
                raise ValueError("Tool execution requires a result specification")
            if event.model is not None:
                raise ValueError("Tool execution cannot carry Model settings")
            return
        if not isinstance(event, FinalResultEvent):
            raise ValueError("Unknown Call transition")
        if not isinstance(event, ToolResultEvent):
            raise ValueError("Result has the wrong Call family")
        if abandoned and (self.start is not None or event.outcome != "failed"):
            raise ValueError("Abandonment may only fail queued, undelivered work")
        result = event
        start = self.start
        if result.outcome == "succeeded" and start is None:
            raise ValueError("Unstarted work cannot succeed")
        if start is None and result.received_at is not None:
            raise ValueError("Unstarted work cannot receive a tool response")
        if start is not None and (result.outcome == "succeeded" or result.received_at is not None):
            if result.received_at is None:
                raise ValueError("Tool result requires its receipt time")
            if start.result_spec is None:
                raise ValueError("Tool execution has no result specification")
            deadline = start.result_spec.expires_at
            if deadline is not None and result.received_at >= deadline:
                raise ValueError("Tool response missed its deadline")
            if result.outcome == "succeeded":
                matches_schema(result.result, start.result_spec.result_schema)
