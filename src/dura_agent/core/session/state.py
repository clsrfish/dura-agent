from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace

from pydantic import JsonValue

from dura_agent.core.events import (
    Event,
    ExtensionArtifactRecordedEvent,
    InputExpiredEvent,
    InputReceivedEvent,
    InputRequestedEvent,
    InterceptionFailedEvent,
    InterceptionPassedEvent,
    InterceptionRejectedEvent,
    OperationCompletedEvent,
    OperationRequestedEvent,
    OperationResolvedEvent,
    OperationStartedEvent,
    ReasoningEvent,
    SessionId,
    ToolCallFinishedEvent,
    UserMessageEvent,
)
from dura_agent.core.operations import Operation
from dura_agent.core.session.models import AgentSessionRecord
from dura_agent.core.storage import EventEnvelope
from dura_agent.core.tools.contracts import ToolCall

OPERATION_FACTS = (
    ExtensionArtifactRecordedEvent,
    InterceptionFailedEvent,
    InterceptionPassedEvent,
    InterceptionRejectedEvent,
    InputRequestedEvent,
    InputReceivedEvent,
    InputExpiredEvent,
    OperationStartedEvent,
    OperationCompletedEvent,
    OperationResolvedEvent,
)


@dataclass
class OperationState:
    """Project one operation; waiting awaits a reply, blocked requires explicit resolution."""

    requested: OperationRequestedEvent
    requested_event_index: int
    passed: dict[str, InterceptionPassedEvent] = field(default_factory=dict)
    requests: dict[str, InputRequestedEvent] = field(default_factory=dict)
    responses: dict[str, InputReceivedEvent] = field(default_factory=dict)
    started: OperationStartedEvent | None = None
    completed: OperationCompletedEvent | None = None
    resolved: bool = False
    rejected: InterceptionRejectedEvent | None = None
    interception_failed: InterceptionFailedEvent | None = None
    expired: InputExpiredEvent | None = None

    @property
    def operation(self) -> Operation:
        return self.requested.operation

    @property
    def waiting(self) -> InputRequestedEvent | None:
        if (
            self.rejected is not None
            or self.expired is not None
            or self.blocked
            or self.resolved
            or self.completed is not None
        ):
            return None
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
            or (
                self.completed is not None
                and (self.completed.outcome == "unknown" or self.completed.error is not None)
            )
        )


class AgentSession:
    """Rebuildable in-memory view of a persisted record and ordered events.

    It neither invokes models or tools nor writes to storage. Transient run state
    such as run_owner is not part of business history.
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
        self._model_pending = False
        self._active_operation_id: str | None = None
        self._request_ids: set[str] = set()
        self.operations: dict[str, OperationState] = {}
        self.artifacts: list[ExtensionArtifactRecordedEvent] = []
        self.run_owner: str | None = None
        for envelope in history:
            self.apply(envelope)
        self._run_start_event_index = self.next_event_index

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
        if not self._history:
            return 0
        return self._history[-1].event_index + 1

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
        active_id = self._active_operation_id
        for offset, event in enumerate(events):
            if event.session_id != self.session_id:
                raise ValueError("event belongs to a different agent session")
            available_index = self.next_event_index + offset - 1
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
                finished.add(event.tool_call_id)
            elif isinstance(event, OperationRequestedEvent):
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
            elif isinstance(event, OPERATION_FACTS):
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
                if isinstance(event, InputRequestedEvent):
                    request_id = event.request.request_id
                    if request_id in self._request_ids or request_id in new_requests:
                        raise ValueError("duplicate input request")
                    new_requests.add(request_id)
                self._apply_operation_fact(operation, event)
                if isinstance(event, OperationResolvedEvent) or (
                    isinstance(event, OperationCompletedEvent) and not operation.blocked
                ):
                    active_id = None

    def _project_event(self, event: Event) -> None:
        if isinstance(event, UserMessageEvent):
            self._model_pending = True
        elif isinstance(event, ReasoningEvent):
            self._model_pending = False
            for call in event.tool_calls:
                self._tool_calls[call.tool_call_id] = call
                self._pending_tool_calls[call.tool_call_id] = call
        elif isinstance(event, ToolCallFinishedEvent):
            self._finished_tool_call_ids.add(event.tool_call_id)
            self._pending_tool_calls.pop(event.tool_call_id)
            self._model_pending = True
        elif isinstance(event, OperationRequestedEvent):
            self.operations[event.operation.operation_id] = OperationState(
                requested=event, requested_event_index=self.next_event_index
            )
            self._active_operation_id = event.operation.operation_id
        elif isinstance(event, OPERATION_FACTS):
            assert event.operation_id is not None
            operation = self.operations[event.operation_id]
            self._apply_operation_fact(operation, event)
            if isinstance(event, ExtensionArtifactRecordedEvent):
                self.artifacts.append(event)
            if isinstance(event, InputRequestedEvent):
                self._request_ids.add(event.request.request_id)
            if isinstance(event, OperationResolvedEvent) or (
                isinstance(event, OperationCompletedEvent) and not operation.blocked
            ):
                self._active_operation_id = None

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
                event, InterceptionPassedEvent | InterceptionRejectedEvent | InputRequestedEvent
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
        elif isinstance(event, InputRequestedEvent):
            if operation.waiting is not None or operation.expired is not None:
                raise ValueError("operation already waiting or expired")
            if event.source == "tool" and (
                operation.operation.kind != "tool"
                or event.source_id != operation.operation.name
                or operation.started is None
                or any(item.source == "tool" for item in operation.requests.values())
            ):
                raise ValueError("input request does not match the tool operation")
            if event.request.request_id in operation.requests:
                raise ValueError("duplicate input request")
            operation.requests[event.request.request_id] = event
        elif isinstance(event, InputReceivedEvent):
            request_id = event.response.request_id
            if request_id not in operation.requests:
                raise ValueError("response references unknown request")
            if operation.rejected is not None or operation.expired is not None:
                raise ValueError("operation already rejected or expired")
            if request_id in operation.responses:
                raise ValueError("duplicate input response")
            operation.responses[request_id] = event
        elif isinstance(event, InputExpiredEvent):
            if (
                operation.waiting is None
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
        if self._active_operation_id is None:
            return None
        return self.operations[self._active_operation_id]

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
        if self._model_pending:
            return Operation(kind="model", name="model")
        return None

    @property
    def max_operations_per_run(self) -> int:
        return self.record.config.max_operations_per_run

    @property
    def run_start_event_index(self) -> int:
        return self._run_start_event_index
