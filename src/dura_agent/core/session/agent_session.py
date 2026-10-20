from __future__ import annotations

from collections.abc import Iterable
from copy import copy
from dataclasses import dataclass, field, replace

from pydantic import JsonValue

from dura_agent.core.session.events import (
    CallAwaitingEvent,
    CallRequestedEvent,
    DurableEvent,
    Event,
    ExtensionEvent,
    ModelCallFinishedEvent,
    ModelCallRequestedEvent,
    SessionStartedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    ToolCallRequestedEvent,
    validate_call_origin,
    validate_dependencies,
)
from dura_agent.core.session.models import AgentSessionConfig, SessionBinding, SessionId
from dura_agent.core.session.scheduler import SessionScheduler
from dura_agent.core.tools.contracts import ToolCall, ToolOutcome

OPERATION_FACTS = (
    ExtensionEvent,
    ModelCallFinishedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    CallAwaitingEvent,
)


@dataclass
class OperationState:
    """Project one operation; a blocked call stays blocked until its final result."""

    requested: CallRequestedEvent
    requested_event_index: int
    children: list[CallRequestedEvent] = field(default_factory=list)
    waits: list[CallAwaitingEvent] = field(default_factory=list)
    waiting_on: CallRequestedEvent | CallAwaitingEvent | None = None
    dispatch: ToolCallDispatchedEvent | None = None
    tool_result: ToolCallFinishedEvent | None = None
    model_result: ModelCallFinishedEvent | None = None

    @property
    def waiting(self) -> ToolCallDispatchedEvent | None:
        if self.waiting_on is not None or self.blocked or self.finished:
            return None
        if self.dispatch is not None and self.tool_result is None:
            return self.dispatch
        return None

    @property
    def result(self) -> ModelCallFinishedEvent | ToolCallFinishedEvent | None:
        return self.tool_result if self.requested.kind == "tool" else self.model_result

    @property
    def outcome(self) -> ToolOutcome | None:
        if self.result is not None:
            return self.result.outcome
        return None

    @property
    def finished(self) -> bool:
        return self.result is not None

    @property
    def failure(self) -> CallAwaitingEvent | None:
        return next(
            (event for event in reversed(self.waits) if event.error is not None),
            None,
        )

    @property
    def blocked(self) -> bool:
        return self.failure is not None and not self.finished


class AgentSession:
    """Domain state rebuilt from its creation fact and subsequent ordered events.

    It neither invokes models or tools nor owns a run lease.
    """

    def __init__(
        self,
        *,
        history: Iterable[Event],
    ) -> None:
        events = tuple(event.model_copy(deep=True) for event in history)
        creation = events[0] if events else None
        if not isinstance(creation, SessionStartedEvent):
            raise ValueError("Session history must start with its creation fact")
        self._creation = creation
        self._history: list[Event] = []
        self._events_by_id: dict[str, Event] = {}
        self._tool_calls: dict[str, ToolCall] = {}
        self._pending_tool_calls: dict[str, ToolCall] = {}
        self._finished_tool_call_ids: set[str] = set()
        self.scheduler = SessionScheduler()
        self._request_ids: set[str] = set()
        self.operations: dict[str, OperationState] = {}
        self.extension_events: list[ExtensionEvent] = []
        self._extension_events_by_id: dict[str, ExtensionEvent] = {}
        for event in events:
            self._apply_event(event)

    @property
    def session_id(self) -> SessionId:
        return self._creation.session_id

    @property
    def config(self) -> AgentSessionConfig:
        return self._creation.config

    @property
    def binding(self) -> SessionBinding:
        return self._creation.binding

    @property
    def metadata(self) -> dict[str, JsonValue]:
        return dict(self._creation.metadata)

    @property
    def history(self) -> tuple[Event, ...]:
        return tuple(self._history)

    @property
    def next_event_index(self) -> int:
        return self.scheduler.next_event_index

    @property
    def last_event(self) -> Event | None:
        if not self._history:
            return None
        return self._history[-1]

    def apply(self, *events: Event) -> AgentSession:
        """Return the checked next Session without changing this one.

        A batch uses the same transition rules as replay. Runtime may adopt the result
        after committing the events; a failed transition or write leaves this Session intact.
        """
        updated = copy(self)
        updated._history = list(self._history)
        updated._events_by_id = dict(self._events_by_id)
        updated._tool_calls = dict(self._tool_calls)
        updated._pending_tool_calls = dict(self._pending_tool_calls)
        updated._finished_tool_call_ids = set(self._finished_tool_call_ids)
        updated._request_ids = set(self._request_ids)
        updated.scheduler = self.scheduler.model_copy(deep=True)
        updated.operations = {
            operation_id: replace(state, children=list(state.children), waits=list(state.waits))
            for operation_id, state in self.operations.items()
        }
        updated.extension_events = list(self.extension_events)
        updated._extension_events_by_id = dict(self._extension_events_by_id)
        for event in events:
            updated._apply_event(event.model_copy(deep=True))
        return updated

    def pending_tool_calls(self) -> tuple[ToolCall, ...]:
        return tuple(self._pending_tool_calls.values())

    def parent_request(self, operation: CallRequestedEvent) -> CallRequestedEvent | None:
        if operation.session_id != self.session_id:
            raise ValueError("parent lookup belongs to a different Session")
        validate_call_origin(operation)
        if operation.parent_event_id is None:
            return None
        parent = self._events_by_id.get(operation.parent_event_id)
        if not isinstance(parent, CallRequestedEvent):
            raise ValueError("child references an unknown or non-request parent event")
        return parent

    def _apply_event(self, event: Event) -> None:
        def state_for(operation_id: str) -> OperationState:
            state = self.operations.get(operation_id)
            if state is None:
                raise ValueError("event references unknown operation")
            return state

        if not isinstance(event, DurableEvent):
            raise TypeError("Session transitions require domain events")
        if event.session_id != self.session_id:
            raise ValueError("event belongs to a different agent session")
        if event.event_id in self._events_by_id:
            raise ValueError("duplicate event_id")
        validate_dependencies(event.dependencies)
        for dependency in event.dependencies:
            if dependency not in self._events_by_id:
                raise ValueError("event dependency references an unknown or future event")
        if not isinstance(event, CallRequestedEvent | CallAwaitingEvent) and (
            self.scheduler.pending_dependencies(event)
        ):
            raise ValueError("event dependencies must finish before committing this fact")
        if isinstance(event, SessionStartedEvent) and self.next_event_index != 0:
            raise ValueError("Session creation must be the first event")
        if isinstance(event, ExtensionEvent):
            covered = event.covers_through_event_index
            if covered is not None and covered >= self.next_event_index:
                raise ValueError("extension event references future history")
            if event.in_reply_to is not None:
                request = self._extension_events_by_id.get(event.in_reply_to)
                if request is None:
                    raise ValueError("extension input references an unknown request")
                request.validate_reply(event)
                self.scheduler.validate_reply(event)
        child_output = (
            isinstance(event, ModelCallFinishedEvent | ToolCallFinishedEvent)
            and state_for(event.operation_id).requested.parent_event_id is not None
        )
        if isinstance(event, ModelCallFinishedEvent) and not child_output:
            known: set[str] = set()
            for call in event.tool_calls:
                if (
                    call.tool_call_id in known
                    or call.tool_call_id in self._tool_calls
                    or call.tool_call_id in self.operations
                ):
                    raise ValueError(f"duplicate tool_call_id: {call.tool_call_id}")
                known.add(call.tool_call_id)
        elif isinstance(event, ToolCallFinishedEvent):
            if not child_output and event.tool_call_id not in self._tool_calls:
                raise ValueError(f"tool result references unknown call: {event.tool_call_id}")
            if event.tool_call_id in self._finished_tool_call_ids:
                raise ValueError(f"tool call already finished: {event.tool_call_id}")
        if isinstance(event, CallRequestedEvent):
            requested_id = event.operation_id
            if requested_id in self.operations:
                raise ValueError("duplicate operation_id")
            parent = self.parent_request(event)
            source_version = None
            if parent is not None:
                caller = state_for(parent.operation_id)
                if (
                    self.scheduler.active_operation_id != parent.operation_id
                    or caller.blocked
                    or caller.finished
                    or caller.waiting_on is not None
                ):
                    raise ValueError("child does not match a runnable parent operation")
                if event.source_id is not None:
                    source_version = self.binding.interceptor_version(
                        hook="model_call" if parent.kind == "model" else "tool_call",
                        source_id=event.source_id,
                        phase="before",
                    )
                    if caller.dispatch is not None:
                        raise ValueError(
                            "before-interceptors cannot create children after dispatch"
                        )
                if any(
                    child.child_key == event.child_key and child.source_id == event.source_id
                    for child in caller.children
                ):
                    raise ValueError("child call site already exists")
                if requested_id in self._tool_calls:
                    raise ValueError("child operation reuses a tool call identity")
                caller.children.append(event)
            for dependency in self.scheduler.pending_dependencies(event):
                prerequisite = self.scheduler.requests[dependency]
                if parent is None:
                    raise ValueError("a root call cannot depend on an unfinished call")
                if isinstance(prerequisite, CallRequestedEvent):
                    if prerequisite.parent_event_id != parent.event_id:
                        raise ValueError("child requests may depend only on earlier siblings")
                elif (
                    prerequisite.operation_id != parent.operation_id
                    or event.source_id is None
                    or prerequisite.source_id != event.source_id
                    or prerequisite.source_version != source_version
                ):
                    raise ValueError("child request requires its creator's extension request")
            self.operations[requested_id] = OperationState(
                requested=event,
                requested_event_index=self.next_event_index,
                waiting_on=event if self.scheduler.pending_dependencies(event) else None,
            )
        elif isinstance(event, CallAwaitingEvent):
            caller = state_for(event.operation_id)
            if self.scheduler.active_operation_id != event.operation_id or caller.waiting_on:
                raise ValueError("only a runnable active operation can wait")
            if event.error is not None:
                if event.source_id is not None or event.dependencies != (
                    caller.requested.event_id,
                ):
                    raise ValueError("final-result wait must refer to its own call request")
            else:
                source_version = (
                    self.binding.interceptor_version(
                        hook="model_call" if caller.requested.kind == "model" else "tool_call",
                        source_id=event.source_id,
                        phase="before",
                    )
                    if event.source_id is not None
                    else None
                )
                pending = self.scheduler.pending_dependencies(event)
                if not pending:
                    raise ValueError("a wait requires at least one unfinished dependency")
                for dependency in pending:
                    prerequisite = self.scheduler.requests[dependency]
                    if isinstance(prerequisite, CallRequestedEvent):
                        child = state_for(prerequisite.operation_id)
                        if child.requested not in caller.children or child.finished:
                            raise ValueError("operation must wait for an unfinished direct child")
                    elif (
                        event.source_id is None
                        or prerequisite.operation_id != event.operation_id
                        or prerequisite.source_id != event.source_id
                        or prerequisite.source_version != source_version
                    ):
                        raise ValueError("event wait requires its own unanswered request event")
            self._apply_operation_fact(caller, event)
        elif (
            isinstance(event, ModelCallFinishedEvent | ToolCallFinishedEvent)
            and self.scheduler.active_operation_id != event.operation_id
        ):
            child = state_for(event.operation_id)
            parent = self.parent_request(child.requested)
            if (
                parent is None
                or child.dispatch is not None
                or child.children
                or event.outcome != "failed"
            ):
                raise ValueError("only a queued child can fail outside the active call")
            caller = state_for(parent.operation_id)
            parent_result = caller.result
            if parent_result is None or parent_result.outcome != "failed":
                raise ValueError("queued child failure requires a failed parent result")
            if event.causation_id != parent_result.event_id:
                raise ValueError("queued child failure must be caused by its failed parent")
            child.waiting_on = None
            self._apply_operation_fact(child, event)
        elif isinstance(event, OPERATION_FACTS):
            operation_id = event.operation_id
            operation = state_for(operation_id)
            if self.scheduler.active_operation_id not in (operation_id, None) and not (
                isinstance(event, ExtensionEvent) and event.phase == "input"
            ):
                raise ValueError("event does not belong to the active operation")
            if (
                isinstance(event, ToolCallDispatchedEvent)
                or (
                    isinstance(event, ModelCallFinishedEvent | ToolCallFinishedEvent)
                    and event.outcome != "failed"
                )
            ) and any(not state_for(child.operation_id).finished for child in operation.children):
                raise ValueError("execution must wait for pending child operations")
            if isinstance(event, ToolCallDispatchedEvent):
                request_id = event.request.request_id
                if request_id in self._request_ids:
                    raise ValueError("duplicate request")
                self._request_ids.add(request_id)
            self._apply_operation_fact(operation, event)

        if isinstance(event, ModelCallFinishedEvent) and not child_output:
            for call in event.tool_calls:
                self._tool_calls[call.tool_call_id] = call
                self._pending_tool_calls[call.tool_call_id] = call
        elif isinstance(event, ToolCallFinishedEvent):
            self._finished_tool_call_ids.add(event.tool_call_id)
            if not child_output:
                self._pending_tool_calls.pop(event.tool_call_id)
        elif isinstance(event, ExtensionEvent):
            self.extension_events.append(event)
            self._extension_events_by_id[event.event_id] = event
        for operation_id in self.scheduler.apply(event):
            caller = state_for(operation_id)
            if caller.waiting_on is not None and self.scheduler.pending_dependencies(
                caller.waiting_on
            ):
                raise ValueError("resumption requires all event dependencies to finish")
            caller.waiting_on = None
        self._history.append(event)
        self._events_by_id[event.event_id] = event

    @staticmethod
    def _apply_operation_fact(operation: OperationState, event: Event) -> None:
        if not isinstance(event, ExtensionEvent) and not event.event_type.startswith(
            f"{operation.requested.kind}_call_"
        ):
            raise ValueError("event does not match the call kind")
        if operation.result is not None:
            raise ValueError("operation already completed")
        if operation.blocked and not isinstance(
            event, ToolCallFinishedEvent | ModelCallFinishedEvent
        ):
            raise ValueError("a blocked operation requires a final result")
        if operation.waiting_on is not None and not (
            (isinstance(event, ExtensionEvent) and event.phase == "input")
            or (
                isinstance(operation.waiting_on, CallAwaitingEvent)
                and operation.waiting_on.error is not None
                and isinstance(event, ModelCallFinishedEvent | ToolCallFinishedEvent)
            )
        ):
            raise ValueError("operation must receive its dependency before continuing")
        if (
            isinstance(event, ToolCallDispatchedEvent | CallAwaitingEvent)
            and event.operation_fingerprint != operation.requested.fingerprint
        ):
            raise ValueError("event refers to different operation input")
        if isinstance(event, ModelCallFinishedEvent | ToolCallFinishedEvent):
            if event.outcome == "unknown":
                raise ValueError("an uncertain receipt cannot finish a call")
            if (
                isinstance(event, ToolCallFinishedEvent)
                and operation.dispatch is None
                and event.outcome != "failed"
            ):
                raise ValueError("an undispatched tool call can only finish as failed")
        if isinstance(event, ExtensionEvent):
            expected_hook = f"{operation.requested.kind}_call"
            if event.hook != expected_hook:
                raise ValueError("extension event hook does not match operation")
            if (
                event.phase == "completion"
                and operation.requested.kind == "tool"
                and operation.dispatch is None
            ):
                raise ValueError("tool completion facts require a dispatched call")
        elif isinstance(event, CallAwaitingEvent):
            operation.waiting_on = event
            operation.waits.append(event)
        elif isinstance(event, ToolCallDispatchedEvent):
            if (
                operation.requested.kind != "tool"
                or event.tool_call_id != operation.requested.operation_id
                or event.tool_name != operation.requested.name
                or operation.waiting is not None
                or operation.dispatch is not None
            ):
                raise ValueError("request does not match the tool operation")
            operation.dispatch = event
        elif isinstance(event, ToolCallFinishedEvent):
            request = operation.dispatch
            if (
                operation.requested.kind != "tool"
                or event.tool_call_id != operation.requested.operation_id
                or (operation.tool_result is not None)
            ):
                raise ValueError("tool result does not match the pending dispatch")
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
            elif request is not None and not operation.blocked:
                raise ValueError("a dispatched tool result requires its receipt")
            operation.tool_result = event
            operation.waiting_on = None
        elif isinstance(event, ModelCallFinishedEvent):
            if operation.requested.kind != "model" or operation.model_result is not None:
                raise ValueError("model result does not match the operation")
            operation.model_result = event
            operation.waiting_on = None

    @property
    def active_operation(self) -> OperationState | None:
        if self.scheduler.active_operation_id is None:
            return None
        return self.operations[self.scheduler.active_operation_id]

    def next_operation(self) -> CallRequestedEvent | None:
        """Derive a candidate without executing it, prioritizing existing operations.

        A new operation's identity becomes durable when its Requested event is committed.
        """
        if self.active_operation is not None:
            return self.active_operation.requested.model_copy(deep=True)
        pending = self.pending_tool_calls()
        if pending:
            call = pending[0]
            return ToolCallRequestedEvent(
                session_id=self.session_id,
                operation_id=call.tool_call_id,
                name=call.name,
                arguments=call.arguments,
            ).model_copy(deep=True)
        if self.scheduler.model_pending:
            return ModelCallRequestedEvent(session_id=self.session_id)
        return None

    @property
    def max_operations_per_run(self) -> int:
        return self.config.max_operations_per_run

    @classmethod
    def from_history(cls, history: Iterable[Event]) -> AgentSession:
        """Restore business state solely from its creation fact and subsequent events."""
        return cls(history=history)
