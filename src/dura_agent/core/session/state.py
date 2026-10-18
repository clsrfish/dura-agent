from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import UTC

from pydantic import BaseModel, ConfigDict, JsonValue

from dura_agent.core.approval import validate_approval
from dura_agent.core.events import (
    ApprovalExpiredEvent,
    ApprovalRequestedEvent,
    ApprovalResolvedEvent,
    Event,
    ExtensionArtifactRecordedEvent,
    InterceptionFailedEvent,
    InterceptionPassedEvent,
    InterceptionRejectedEvent,
    OperationCompletedEvent,
    OperationRequestedEvent,
    OperationResolvedEvent,
    OperationStartedEvent,
    ReasoningEvent,
    SessionStartedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    UserMessageEvent,
)
from dura_agent.core.operations import Operation
from dura_agent.core.session.models import AgentSessionRecord, SessionId
from dura_agent.core.storage import EventEnvelope
from dura_agent.core.tools.contracts import ToolCall

OPERATION_FACTS = (
    ExtensionArtifactRecordedEvent,
    InterceptionFailedEvent,
    InterceptionPassedEvent,
    InterceptionRejectedEvent,
    ApprovalRequestedEvent,
    ToolCallDispatchedEvent,
    ApprovalResolvedEvent,
    ApprovalExpiredEvent,
    OperationStartedEvent,
    OperationCompletedEvent,
    OperationResolvedEvent,
)


def _completion_blocks(event: OperationCompletedEvent) -> bool:
    return event.outcome == "unknown" or event.error is not None


class SessionProgress(BaseModel):
    """Minimal event-derived progress shared by replay and indexed worker discovery.

    Storage may persist this disposable projection, but does not own its transitions.
    """

    model_config = ConfigDict(extra="forbid")

    next_event_index: int = 0
    model_pending: bool = False
    pending_tools: int = 0
    active_operation_id: str | None = None
    blocked: bool = False
    waiting: ApprovalRequestedEvent | ToolCallDispatchedEvent | None = None

    def apply(self, event: Event) -> None:
        if isinstance(event, SessionStartedEvent):
            if self.next_event_index != 0:
                raise ValueError("Session creation must be the first event")
        elif isinstance(event, UserMessageEvent):
            self.model_pending = True
        elif isinstance(event, ReasoningEvent):
            self.model_pending = False
            self.pending_tools += len(event.tool_calls)
        elif isinstance(event, ToolCallFinishedEvent):
            if event.outcome != "unknown":
                self.pending_tools -= 1
                self.model_pending = True
            if isinstance(self.waiting, ToolCallDispatchedEvent):
                self.waiting = None
        elif isinstance(event, OperationRequestedEvent):
            self.active_operation_id = event.operation.operation_id
            self.blocked = False
            self.waiting = None
        elif isinstance(event, ApprovalRequestedEvent | ToolCallDispatchedEvent):
            self.waiting = event
        elif isinstance(
            event, ApprovalResolvedEvent | ApprovalExpiredEvent | InterceptionRejectedEvent
        ):
            self.waiting = None
        elif isinstance(event, InterceptionFailedEvent):
            self.blocked = True
            self.waiting = None
        elif isinstance(event, OperationCompletedEvent):
            self.blocked = _completion_blocks(event)
            self.waiting = None
            if not self.blocked:
                self.active_operation_id = None
        elif isinstance(event, OperationResolvedEvent):
            self.active_operation_id = None
            self.blocked = False
            self.waiting = None
        self.next_event_index += 1

    def ready_at(
        self, *, updated_at: str, pending_message: bool, pending_response: bool
    ) -> str | None:
        if self.blocked:
            return None
        if self.waiting is not None:
            if pending_response:
                return updated_at
            expires_at = self.waiting.request.expires_at
            return expires_at.astimezone(UTC).isoformat() if expires_at is not None else None
        if self.active_operation_id or self.pending_tools or self.model_pending or pending_message:
            return updated_at
        return None

    def validate_reply(self, event: ApprovalResolvedEvent | ToolCallFinishedEvent) -> None:
        if (
            self.blocked
            or self.waiting is None
            or self.waiting.request.request_id != event.request_id
            or self.active_operation_id != event.operation_id
            or isinstance(self.waiting, ApprovalRequestedEvent)
            != isinstance(event, ApprovalResolvedEvent)
            or (
                isinstance(self.waiting, ToolCallDispatchedEvent)
                and isinstance(event, ToolCallFinishedEvent)
                and self.waiting.tool_call_id != event.tool_call_id
            )
        ):
            raise ValueError("request is no longer pending")


@dataclass
class OperationState:
    """Project one operation; waiting awaits a reply, blocked requires explicit resolution."""

    requested: OperationRequestedEvent
    requested_event_index: int
    passed: dict[str, InterceptionPassedEvent] = field(default_factory=dict)
    requests: dict[str, ApprovalRequestedEvent] = field(default_factory=dict)
    responses: dict[str, ApprovalResolvedEvent] = field(default_factory=dict)
    dispatch: ToolCallDispatchedEvent | None = None
    tool_result: ToolCallFinishedEvent | None = None
    started: OperationStartedEvent | None = None
    completed: OperationCompletedEvent | None = None
    resolved: bool = False
    rejected: InterceptionRejectedEvent | None = None
    interception_failed: InterceptionFailedEvent | None = None
    expired: ApprovalExpiredEvent | None = None

    @property
    def operation(self) -> Operation:
        return self.requested.operation

    @property
    def waiting(self) -> ApprovalRequestedEvent | ToolCallDispatchedEvent | None:
        if (
            self.rejected is not None
            or self.expired is not None
            or self.blocked
            or self.resolved
            or self.completed is not None
        ):
            return None
        if self.dispatch is not None and self.tool_result is None:
            return self.dispatch
        return next(
            (
                request
                for request_id, request in self.requests.items()
                if request_id not in self.responses
            ),
            None,
        )

    @property
    def blocked(self) -> bool:
        return not self.resolved and (
            self.interception_failed is not None
            or (self.completed is not None and _completion_blocks(self.completed))
        )


class AgentSession:
    """Rebuildable in-memory view of a persisted record and ordered events.

    It neither invokes models or tools nor owns a run lease.
    """

    def __init__(
        self,
        *,
        record: AgentSessionRecord,
        history: Iterable[EventEnvelope] = (),
    ) -> None:
        self.record = record
        self._history: list[EventEnvelope] = []
        self._tool_calls: dict[str, ToolCall] = {}
        self._pending_tool_calls: dict[str, ToolCall] = {}
        self._finished_tool_call_ids: set[str] = set()
        self.progress = SessionProgress()
        self._request_ids: set[str] = set()
        self.operations: dict[str, OperationState] = {}
        self.artifacts: list[ExtensionArtifactRecordedEvent] = []
        for envelope in history:
            self.apply(envelope)

    @property
    def session_id(self) -> SessionId:
        return self.record.session_id

    @property
    def metadata(self) -> dict[str, JsonValue]:
        return dict(self.record.metadata)

    @property
    def history(self) -> tuple[EventEnvelope, ...]:
        return tuple(self._history)

    @property
    def next_event_index(self) -> int:
        return self.progress.next_event_index

    @property
    def last_event(self) -> Event | None:
        if not self._history:
            return None
        return self._history[-1].event

    def apply(self, envelope: EventEnvelope) -> None:
        if envelope.event_index != self.next_event_index:
            raise ValueError(
                f"expected event index {self.next_event_index}, got {envelope.event_index}"
            )
        self.validate_events((envelope.event,))
        self._project_event(envelope.event)
        self.progress.apply(envelope.event)
        self._history.append(envelope)

    def pending_tool_calls(self) -> tuple[ToolCall, ...]:
        return tuple(self._pending_tool_calls.values())

    def validate_events(self, events: Iterable[Event]) -> None:
        """Validate a batch on a temporary projection, preserving state on failure.

        Later events in the batch may reference earlier facts in the same batch.
        """
        known: set[str] = set()
        finished: set[str] = set()
        projections: dict[str, OperationState] = {}
        new_requests: set[str] = set()
        active_id = self.progress.active_operation_id
        for offset, event in enumerate(events):
            if event.session_id != self.session_id:
                raise ValueError("event belongs to a different agent session")
            available_index = self.next_event_index + offset - 1
            if isinstance(event, SessionStartedEvent):
                if self.next_event_index + offset != 0:
                    raise ValueError("Session creation must be the first event")
                if (
                    event.config != self.record.config
                    or not event.binding.matches(self.record.binding)
                    or event.metadata != self.record.metadata
                ):
                    raise ValueError("Session record differs from its creation fact")
            if isinstance(event, ExtensionArtifactRecordedEvent):
                covered = event.artifact.covers_through_event_index
                if covered is not None and covered > available_index:
                    raise ValueError("artifact references future history")
            if isinstance(event, ReasoningEvent):
                for call in event.tool_calls:
                    if call.tool_call_id in known or call.tool_call_id in self._tool_calls:
                        raise ValueError(f"duplicate tool_call_id: {call.tool_call_id}")
                    known.add(call.tool_call_id)
            elif isinstance(event, ToolCallFinishedEvent):
                if event.tool_call_id not in known and event.tool_call_id not in self._tool_calls:
                    raise ValueError(f"tool result references unknown call: {event.tool_call_id}")
                if (
                    event.tool_call_id in finished
                    or event.tool_call_id in self._finished_tool_call_ids
                ):
                    raise ValueError(f"tool call already finished: {event.tool_call_id}")
                if event.outcome != "unknown":
                    finished.add(event.tool_call_id)
            if isinstance(event, OperationRequestedEvent):
                requested_id = event.operation.operation_id
                if requested_id in self.operations or requested_id in projections:
                    raise ValueError("duplicate operation_id")
                if event.operation_id != requested_id:
                    raise ValueError("operation event identity mismatch")
                if active_id is not None:
                    raise ValueError("cannot request an operation while another is active")
                projections[requested_id] = OperationState(
                    requested=event, requested_event_index=self.next_event_index + offset
                )
                active_id = requested_id
            elif isinstance(event, OPERATION_FACTS) or (
                isinstance(event, ToolCallFinishedEvent) and event.request_id is not None
            ):
                operation_id = event.operation_id
                if operation_id is None:
                    raise ValueError("event references unknown operation")
                if operation_id not in projections:
                    source = self.operations.get(operation_id)
                    if source is None:
                        raise ValueError("event references unknown operation")
                    projections[operation_id] = replace(
                        source,
                        passed=dict(source.passed),
                        requests=dict(source.requests),
                        responses=dict(source.responses),
                    )
                operation = projections[operation_id]
                if isinstance(event, ApprovalRequestedEvent | ToolCallDispatchedEvent):
                    request_id = event.request.request_id
                    if request_id in self._request_ids or request_id in new_requests:
                        raise ValueError("duplicate request")
                    new_requests.add(request_id)
                self._apply_operation_fact(operation, event)
                if isinstance(event, OperationResolvedEvent) or (
                    isinstance(event, OperationCompletedEvent) and not operation.blocked
                ):
                    active_id = None

    def _project_event(self, event: Event) -> None:
        if isinstance(event, ReasoningEvent):
            for call in event.tool_calls:
                self._tool_calls[call.tool_call_id] = call
                self._pending_tool_calls[call.tool_call_id] = call
        elif isinstance(event, ToolCallFinishedEvent):
            if event.outcome != "unknown":
                self._finished_tool_call_ids.add(event.tool_call_id)
                self._pending_tool_calls.pop(event.tool_call_id)
            if event.request_id is not None:
                assert event.operation_id is not None
                self._apply_operation_fact(self.operations[event.operation_id], event)
        elif isinstance(event, OperationRequestedEvent):
            self.operations[event.operation.operation_id] = OperationState(
                requested=event, requested_event_index=self.next_event_index
            )
        elif isinstance(event, OPERATION_FACTS):
            assert event.operation_id is not None
            operation = self.operations[event.operation_id]
            self._apply_operation_fact(operation, event)
            if isinstance(event, ExtensionArtifactRecordedEvent):
                self.artifacts.append(event)
            if isinstance(event, ApprovalRequestedEvent | ToolCallDispatchedEvent):
                self._request_ids.add(event.request.request_id)

    @staticmethod
    def _apply_operation_fact(operation: OperationState, event: Event) -> None:
        if (
            operation.completed is not None
            or operation.interception_failed is not None
            or operation.resolved
        ) and not isinstance(event, OperationResolvedEvent):
            raise ValueError("operation already completed")
        if (
            isinstance(
                event,
                InterceptionPassedEvent
                | InterceptionRejectedEvent
                | ApprovalRequestedEvent
                | ToolCallDispatchedEvent,
            )
            and event.operation_fingerprint != operation.operation.fingerprint
        ):
            raise ValueError("interception refers to different operation input")
        if isinstance(event, ExtensionArtifactRecordedEvent):
            expected_hook = f"{operation.operation.kind}_call"
            if event.hook != expected_hook:
                raise ValueError("artifact hook does not match operation")
            if event.phase == "completion" and operation.started is None:
                raise ValueError("completion artifact requires a started operation")
        elif isinstance(event, InterceptionFailedEvent):
            operation.interception_failed = event
        elif isinstance(event, InterceptionPassedEvent):
            if event.interceptor_id in operation.passed:
                raise ValueError("interceptor decision already recorded")
            operation.passed[event.interceptor_id] = event
        elif isinstance(event, InterceptionRejectedEvent):
            if operation.rejected is not None:
                raise ValueError("operation already rejected")
            operation.rejected = event
        elif isinstance(event, ToolCallDispatchedEvent):
            if (
                operation.operation.kind != "tool"
                or event.tool_call_id != operation.operation.operation_id
                or event.tool_name != operation.operation.name
                or operation.started is None
                or operation.waiting is not None
                or operation.dispatch is not None
            ):
                raise ValueError("request does not match the tool operation")
            operation.dispatch = event
        elif isinstance(event, ToolCallFinishedEvent):
            request = operation.dispatch
            if (
                request is None
                or event.request_id != request.request.request_id
                or event.tool_call_id != operation.operation.operation_id
                or operation.tool_result is not None
                or event.received_at is None
            ):
                raise ValueError("tool result does not match the pending dispatch")
            if event.actor_id is not None:
                request.request.validate_result(
                    event.result,
                    actor_id=event.actor_id,
                    received_at=event.received_at,
                    outcome=event.outcome,
                )
            elif (
                event.outcome != "failed"
                or request.request.expires_at is None
                or event.received_at < request.request.expires_at
            ):
                raise ValueError("tool call expiration requires an expired request")
            operation.tool_result = event
        elif isinstance(event, ApprovalRequestedEvent):
            if operation.waiting is not None or operation.expired is not None:
                raise ValueError("operation already waiting or expired")
            if event.request.request_id in operation.requests:
                raise ValueError("duplicate request")
            operation.requests[event.request.request_id] = event
        elif isinstance(event, ApprovalResolvedEvent):
            request_id = event.response.request_id
            if request_id not in operation.requests:
                raise ValueError("response references unknown request")
            if operation.rejected is not None or operation.expired is not None:
                raise ValueError("operation already rejected or expired")
            if request_id in operation.responses:
                raise ValueError("duplicate input response")
            validate_approval(
                operation.requests[request_id].request, event.response, now=event.received_at
            )
            operation.responses[request_id] = event
        elif isinstance(event, ApprovalExpiredEvent):
            if (
                not isinstance(operation.waiting, ApprovalRequestedEvent)
                or operation.waiting.request.request_id != event.request_id
            ):
                raise ValueError("expiration references a non-pending request")
            operation.expired = event
        elif isinstance(event, OperationStartedEvent):
            if operation.waiting is not None:
                raise ValueError("cannot start operation while waiting for input")
            operation.started = event
        elif isinstance(event, OperationCompletedEvent):
            if operation.started is None or operation.started.attempt_id != event.attempt_id:
                raise ValueError("completion references unknown attempt")
            operation.completed = event
        elif isinstance(event, OperationResolvedEvent):
            if not operation.blocked:
                raise ValueError("only a blocked operation can be resolved")
            operation.resolved = True

    @property
    def active_operation(self) -> OperationState | None:
        if self.progress.active_operation_id is None:
            return None
        return self.operations[self.progress.active_operation_id]

    def next_operation(self) -> Operation | None:
        """Derive a candidate without executing it, prioritizing existing operations.

        A new operation's identity becomes durable when its Requested event is committed.
        """
        if self.active_operation is not None:
            return self.active_operation.operation.model_copy(deep=True)
        pending = self.pending_tool_calls()
        if pending:
            call = pending[0]
            return Operation(
                operation_id=call.tool_call_id,
                kind="tool",
                name=call.name,
                arguments=call.arguments,
            ).model_copy(deep=True)
        if self.progress.model_pending:
            return Operation(kind="model", name="model")
        return None

    @property
    def max_operations_per_run(self) -> int:
        return self.record.config.max_operations_per_run

    @classmethod
    def from_history(cls, history: Iterable[EventEnvelope]) -> AgentSession:
        """Restore business state solely from its creation fact and subsequent events."""
        envelopes = tuple(history)
        if not envelopes or not isinstance(envelopes[0].event, SessionStartedEvent):
            raise ValueError("Session history must start with its creation fact")
        first = envelopes[0]
        started = first.event
        assert isinstance(started, SessionStartedEvent)
        return cls(
            record=AgentSessionRecord(
                session_id=started.session_id,
                created_at=first.recorded_at,
                updated_at=envelopes[-1].recorded_at,
                config=started.config,
                binding=started.binding,
                metadata=started.metadata,
            ),
            history=envelopes,
        )
