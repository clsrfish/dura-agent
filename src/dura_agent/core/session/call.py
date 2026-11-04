"""A call's identity, lifecycle and prerequisites, expressed by event facts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from dura_agent.core.session.events import (
    EVENT_ADAPTER,
    CallAwaitingEvent,
    CallRequestedEvent,
    CallResultEvent,
    Event,
    ExtensionEvent,
    ModelCallFinishedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    validate_call_origin,
)
from dura_agent.core.tools.contracts import ToolOutcome


def pending_requests(history: Sequence[Event]) -> tuple[CallRequestedEvent | ExtensionEvent, ...]:
    finished = {event.operation_id for event in history if isinstance(event, CallResultEvent)}
    answered = {
        event.in_reply_to
        for event in history
        if isinstance(event, ExtensionEvent) and event.in_reply_to is not None
    }
    return tuple(
        event
        for event in history
        if isinstance(event, CallRequestedEvent | ExtensionEvent)
        and event.operation_id not in finished
        and (
            isinstance(event, CallRequestedEvent)
            or (event.reply_name is not None and event.event_id not in answered)
        )
    )


@dataclass(frozen=True, slots=True)
class Call:
    """An event-backed call, with no separately maintained lifecycle state.

    The request identifies the call. History supplies its facts, children and the
    results or replies that satisfy its dependencies.
    """

    requested: CallRequestedEvent
    history: tuple[Event, ...]

    def __post_init__(self) -> None:
        if self.requested not in self.history:
            raise ValueError("a call requires its committed request event")
        if any(event.session_id != self.requested.session_id for event in self.history):
            raise ValueError("call history belongs to a different Session")

    @property
    def events(self) -> tuple[Event, ...]:
        return tuple(
            event
            for event in self.history
            if getattr(event, "operation_id", None) == self.requested.operation_id
        )

    @property
    def requested_event_index(self) -> int:
        return self.history.index(self.requested)

    @property
    def children(self) -> tuple[CallRequestedEvent, ...]:
        return tuple(
            event
            for event in self.history
            if isinstance(event, CallRequestedEvent)
            and event.parent_event_id == self.requested.event_id
        )

    @property
    def waits(self) -> tuple[CallAwaitingEvent, ...]:
        return tuple(event for event in self.events if isinstance(event, CallAwaitingEvent))

    @property
    def dispatch(self) -> ToolCallDispatchedEvent | None:
        return next(
            (event for event in self.events if isinstance(event, ToolCallDispatchedEvent)), None
        )

    @property
    def result(self) -> CallResultEvent | None:
        return next((event for event in self.events if isinstance(event, CallResultEvent)), None)

    @property
    def model_result(self) -> ModelCallFinishedEvent | None:
        result = self.result
        return result if isinstance(result, ModelCallFinishedEvent) else None

    @property
    def tool_result(self) -> ToolCallFinishedEvent | None:
        result = self.result
        return result if isinstance(result, ToolCallFinishedEvent) else None

    @property
    def outcome(self) -> ToolOutcome | None:
        result = self.result
        return result.outcome if result is not None else None

    @property
    def finished(self) -> bool:
        return self.result is not None

    @property
    def failure(self) -> CallAwaitingEvent | None:
        return next((event for event in reversed(self.waits) if event.error is not None), None)

    @property
    def blocked(self) -> bool:
        return self.failure is not None and not self.finished

    @property
    def status(self) -> Literal["pending", "blocked", "completed"]:
        return "completed" if self.finished else "blocked" if self.blocked else "pending"

    @property
    def dependencies(self) -> tuple[CallRequestedEvent | ExtensionEvent, ...]:
        if self.finished:
            return ()
        waits = self.waits
        wait = waits[-1] if waits else self.requested
        requests = {event.event_id: event for event in pending_requests(self.history)}
        return tuple(requests[key] for key in wait.dependencies if key in requests)

    @property
    def dependency_wait(self) -> CallRequestedEvent | CallAwaitingEvent | None:
        """The request or wait event whose prerequisites still prevent progress."""
        if self.finished:
            return None
        waits = self.waits
        wait = waits[-1] if waits else self.requested
        return wait if self.blocked or self.dependencies else None

    @property
    def pending_dispatch(self) -> ToolCallDispatchedEvent | None:
        """A committed tool dispatch awaiting its final result."""
        if self.dependency_wait is not None or self.finished:
            return None
        return self.dispatch

    @property
    def parent(self) -> Call | None:
        if self.requested.parent_event_id is None:
            return None
        request = next(
            (event for event in self.history if event.event_id == self.requested.parent_event_id),
            None,
        )
        if not isinstance(request, CallRequestedEvent):
            raise ValueError("child references an unknown or non-request parent event")
        return Call(request, self.history)

    def request_child(
        self, request: CallRequestedEvent, *, key: str, source_id: str | None = None
    ) -> CallRequestedEvent:
        """Assign this call as parent without changing the proposed input or identity."""
        if request.session_id != self.requested.session_id:
            raise ValueError("child request belongs to a different Session")
        child = EVENT_ADAPTER.validate_python(
            request.model_dump(mode="python")
            | {
                "parent_event_id": self.requested.event_id,
                "child_key": key,
                "source_id": source_id,
                "correlation_id": self.requested.correlation_id,
            },
            strict=True,
        )
        if not isinstance(child, CallRequestedEvent):
            raise ValueError("children must be concrete call requests")
        self.validate_child_request(child)
        return child

    def validate_child_request(self, child: CallRequestedEvent) -> None:
        validate_call_origin(child)
        if (
            child.session_id != self.requested.session_id
            or child.parent_event_id != self.requested.event_id
        ):
            raise ValueError("child request does not belong to this call")
        if self.finished or self.blocked or self.dependency_wait is not None:
            raise ValueError("child does not match a runnable parent operation")
        if child.source_id is not None and self.dispatch is not None:
            raise ValueError("before-interceptors cannot create children after dispatch")
        if any(
            request.child_key == child.child_key and request.source_id == child.source_id
            for request in self.children
        ):
            raise ValueError("child call site already exists")
        ancestor = self
        while (parent := ancestor.parent) is not None:
            if (
                child.source_id is not None
                and ancestor.requested.source_id == child.source_id
                and parent.requested.kind == self.requested.kind
                and ancestor.requested.child_key == child.child_key
            ):
                raise ValueError("recursive interceptor child dependency")
            ancestor = parent

    def validate_parent_failure(self, event: CallResultEvent) -> None:
        self._validate_ownership(event)
        parent = self.parent
        if (
            parent is None
            or self.dispatch is not None
            or self.children
            or event.outcome != "failed"
        ):
            raise ValueError("only a queued child can fail outside the active call")
        result = parent.result
        if result is None or result.outcome != "failed":
            raise ValueError("queued child failure requires a failed parent result")
        if event.causation_id != result.event_id:
            raise ValueError("queued child failure must be caused by its failed parent")

    def validate_fact(self, event: Event) -> None:
        self._validate_transition(event)
        if isinstance(event, ToolCallFinishedEvent) and event.outcome == "unknown":
            raise ValueError("an uncertain receipt cannot finish a call")

    def validate_result(self, event: CallResultEvent) -> CallResultEvent:
        """Accept a provisional result without treating an unknown receipt as final."""
        validated = EVENT_ADAPTER.validate_python(event.model_dump(mode="python"), strict=True)
        if not isinstance(validated, CallResultEvent):
            raise ValueError("execution output must be a call result")
        self._validate_transition(validated)
        return validated

    def _validate_transition(self, event: Event) -> None:
        self._validate_ownership(event)
        if not isinstance(
            event, ExtensionEvent | CallAwaitingEvent | ToolCallDispatchedEvent | CallResultEvent
        ):
            raise ValueError("a call requires a lifecycle or extension fact")
        if not isinstance(event, ExtensionEvent) and not event.event_type.startswith(
            f"{self.requested.kind}_call_"
        ):
            raise ValueError("event does not match the call kind")
        if self.finished:
            raise ValueError("operation already completed")
        if self.blocked and not isinstance(event, CallResultEvent):
            raise ValueError("a blocked operation requires a final result")
        if isinstance(event, CallAwaitingEvent):
            if event.error is not None:
                if event.source_id is not None or event.dependencies != (self.requested.event_id,):
                    raise ValueError("final-result wait must refer to its own call request")
            elif event.details is not None:
                raise ValueError("error details belong to a final-result wait")
        wait = self.dependency_wait
        if (
            wait is not None
            and not (isinstance(event, ExtensionEvent) and event.phase == "input")
            and not (
                isinstance(wait, CallAwaitingEvent)
                and wait.error is not None
                and isinstance(event, CallResultEvent)
            )
        ):
            parent = self.parent
            if not (
                isinstance(event, CallResultEvent)
                and event.outcome == "failed"
                and parent is not None
                and parent.outcome == "failed"
            ):
                raise ValueError("operation must receive its dependency before continuing")
            self.validate_parent_failure(event)
        if (
            isinstance(event, ToolCallDispatchedEvent | CallAwaitingEvent)
            and event.operation_fingerprint != self.requested.fingerprint
        ):
            raise ValueError("event refers to different operation input")
        if (
            isinstance(event, ToolCallDispatchedEvent)
            or (isinstance(event, CallResultEvent) and event.outcome != "failed")
        ) and any(not Call(child, self.history).finished for child in self.children):
            raise ValueError("execution must wait for pending child operations")
        if (
            isinstance(event, ToolCallFinishedEvent)
            and self.dispatch is None
            and event.outcome != "failed"
        ):
            raise ValueError("an undispatched tool call can only finish as failed")
        if isinstance(event, ExtensionEvent):
            if event.hook != f"{self.requested.kind}_call":
                raise ValueError("extension event hook does not match operation")
            if (
                event.phase == "completion"
                and self.requested.kind == "tool"
                and self.dispatch is None
            ):
                raise ValueError("tool completion facts require a dispatched call")
        elif isinstance(event, ToolCallDispatchedEvent):
            if (
                self.requested.kind != "tool"
                or event.tool_name != self.requested.name
                or self.dispatch is not None
            ):
                raise ValueError("request does not match the tool operation")
        elif isinstance(event, ToolCallFinishedEvent):
            request = self.dispatch
            if event.request_id is not None:
                if (
                    request is None
                    or event.request_id != request.request.request_id
                    or event.received_at is None
                ):
                    raise ValueError("tool result does not match the pending dispatch")
                expired = (
                    event.outcome == "failed"
                    and request.request.expires_at is not None
                    and event.received_at >= request.request.expires_at
                )
                if not expired:
                    request.request.validate_result(
                        event.result, received_at=event.received_at, outcome=event.outcome
                    )
            elif request is not None and not self.blocked:
                raise ValueError("a dispatched tool result requires its receipt")

    def _validate_ownership(self, event: Event) -> None:
        if (
            event.session_id != self.requested.session_id
            or getattr(event, "operation_id", None) != self.requested.operation_id
        ):
            raise ValueError("event does not belong to this call")
