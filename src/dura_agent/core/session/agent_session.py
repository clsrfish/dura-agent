from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from copy import copy, deepcopy

from pydantic import JsonValue

from dura_agent.core.session.call import Call, pending_requests
from dura_agent.core.session.events import (
    CallAwaitingEvent,
    CallRequestedEvent,
    CallResultEvent,
    DurableEvent,
    Event,
    ExtensionEvent,
    ModelCallFinishedEvent,
    ModelCallRequestedEvent,
    SessionStartedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    ToolCallRequestedEvent,
    UserMessageEvent,
    validate_call_origin,
    validate_dependencies,
)
from dura_agent.core.session.models import AgentSessionConfig, SessionBinding, SessionId
from dura_agent.core.tools.contracts import ToolCall


class AgentSession:
    """Event-backed aggregate for call ownership and cross-call dependencies.

    Calls own their lifecycle rules. Session owns event ordering, identities and
    which call may progress. Only event history is retained between queries.
    """

    def __init__(self, *, history: Iterable[Event]) -> None:
        events = tuple(event.model_copy(deep=True) for event in history)
        if not events or not isinstance(events[0], SessionStartedEvent):
            raise ValueError("Session history must start with its creation fact")
        self._history: list[Event] = []
        for event in events:
            self._apply_event(event)

    @property
    def _start(self) -> SessionStartedEvent:
        event = self._history[0]
        assert isinstance(event, SessionStartedEvent)
        return event

    @property
    def session_id(self) -> SessionId:
        return self._start.session_id

    @property
    def config(self) -> AgentSessionConfig:
        return self._start.config.model_copy(deep=True)

    @property
    def binding(self) -> SessionBinding:
        return self._start.binding.model_copy(deep=True)

    @property
    def metadata(self) -> dict[str, JsonValue]:
        return deepcopy(self._start.metadata)

    @property
    def history(self) -> tuple[Event, ...]:
        return tuple(event.model_copy(deep=True) for event in self._history)

    @property
    def next_event_index(self) -> int:
        return len(self._history)

    @property
    def calls(self) -> dict[str, Call]:
        history = tuple(event.model_copy(deep=True) for event in self._history)
        return {
            event.operation_id: Call(event, history)
            for event in history
            if isinstance(event, CallRequestedEvent)
        }

    @staticmethod
    def _current_call(calls: dict[str, Call]) -> Call | None:
        current = next(
            (
                call
                for call in reversed(calls.values())
                if call.requested.parent_event_id is None and not call.finished
            ),
            None,
        )
        visited: set[str] = set()
        while current is not None:
            identity = current.requested.operation_id
            if identity in visited:
                raise ValueError("cyclic call dependencies")
            visited.add(identity)
            if current.blocked:
                return current
            prerequisite = next(
                (event for event in current.dependencies if isinstance(event, CallRequestedEvent)),
                None,
            )
            if prerequisite is None:
                return current
            current = calls[prerequisite.operation_id]
        return None

    @property
    def active_call(self) -> Call | None:
        return self._current_call(self.calls)

    @property
    def extension_events(self) -> list[ExtensionEvent]:
        return [
            event.model_copy(deep=True)
            for event in self._history
            if isinstance(event, ExtensionEvent)
        ]

    @property
    def pending_requests(self) -> tuple[CallRequestedEvent | ExtensionEvent, ...]:
        return tuple(event.model_copy(deep=True) for event in pending_requests(self._history))

    @property
    def pending_event_requests(self) -> tuple[ExtensionEvent, ...]:
        dependencies = {
            event.event_id
            for call in self.calls.values()
            if not call.finished
            for event in call.dependencies
        }
        return tuple(
            event
            for event in self.pending_requests
            if isinstance(event, ExtensionEvent) and event.event_id in dependencies
        )

    @property
    def waiting_calls(self) -> tuple[Call, ...]:
        return tuple(call for call in self.calls.values() if call.dependency_wait is not None)

    @property
    def model_pending(self) -> bool:
        root_calls = {
            event.operation_id
            for event in self._history
            if isinstance(event, CallRequestedEvent) and event.parent_event_id is None
        }
        for event in reversed(self._history):
            if isinstance(event, UserMessageEvent):
                return True
            if isinstance(event, CallResultEvent) and event.operation_id in root_calls:
                return isinstance(event, ToolCallFinishedEvent)
        return False

    @property
    def last_event(self) -> Event | None:
        return self._history[-1].model_copy(deep=True) if self._history else None

    def apply(self, *events: Event) -> AgentSession:
        """Prepare a checked next Session; the original remains unchanged."""
        updated = copy(self)
        updated._history = list(self._history)
        for event in events:
            updated._apply_event(event.model_copy(deep=True))
        return updated

    def pending_tool_calls(self) -> tuple[ToolCall, ...]:
        finished = {
            event.tool_call_id
            for event in self._history
            if isinstance(event, ToolCallFinishedEvent)
        }
        return tuple(
            call.model_copy(deep=True)
            for call in self._model_tool_calls()
            if call.tool_call_id not in finished
        )

    def _model_tool_calls(self) -> Iterator[ToolCall]:
        root_models = {
            event.operation_id
            for event in self._history
            if isinstance(event, ModelCallRequestedEvent) and event.parent_event_id is None
        }
        for event in self._history:
            if isinstance(event, ModelCallFinishedEvent) and event.operation_id in root_models:
                yield from event.tool_calls

    def parent_request(self, operation: CallRequestedEvent) -> CallRequestedEvent | None:
        if operation.session_id != self.session_id:
            raise ValueError("parent lookup belongs to a different Session")
        validate_call_origin(operation)
        if operation.parent_event_id is None:
            return None
        parent = next(
            (event for event in self._history if event.event_id == operation.parent_event_id),
            None,
        )
        if not isinstance(parent, CallRequestedEvent):
            raise ValueError("child references an unknown or non-request parent event")
        return parent.model_copy(deep=True)

    def validate_input(
        self, event: UserMessageEvent | ToolCallFinishedEvent | ExtensionEvent
    ) -> None:
        """Check a submitted message or answer without committing it to history."""
        if event.session_id != self.session_id:
            raise ValueError("input belongs to a different Session")
        self._pending_dependencies(event)
        if isinstance(event, UserMessageEvent):
            return
        if isinstance(event, ExtensionEvent):
            request = next(
                (
                    request
                    for request in self.pending_event_requests
                    if request.event_id == event.in_reply_to
                ),
                None,
            )
            if request is None:
                raise ValueError("extension event does not match a pending wait")
            request.validate_reply(event)
            return
        active = self.active_call
        waiting = active.pending_dispatch if active is not None else None
        if (
            waiting is None
            or waiting.request.request_id != event.request_id
            or waiting.operation_id != event.operation_id
        ):
            raise ValueError("request is no longer pending")

    def _pending_dependencies(self, event: DurableEvent) -> tuple[str, ...]:
        """Check prerequisite references and return the unfinished request IDs."""
        validate_dependencies(event.dependencies)
        if event.event_id in event.dependencies:
            raise ValueError("an event cannot depend on itself")
        event_ids = {fact.event_id for fact in self._history}
        if any(dependency not in event_ids for dependency in event.dependencies):
            raise ValueError("event dependency references an unknown or future event")
        pending = {request.event_id for request in pending_requests(self._history)}
        dependencies = tuple(key for key in event.dependencies if key in pending)
        if dependencies and not isinstance(event, CallRequestedEvent | CallAwaitingEvent):
            raise ValueError("event dependencies must finish before committing this fact")
        return dependencies

    def validate_result(self, event: CallResultEvent) -> CallResultEvent:
        """Validate execution output before staging, without adding a final fact."""
        if event.session_id != self.session_id:
            raise ValueError("event belongs to a different agent session")
        call = self.active_call
        if call is None or call.blocked or event.operation_id != call.requested.operation_id:
            raise ValueError("result does not belong to a runnable operation")
        result = call.validate_result(event)
        self._pending_dependencies(result)
        if any(fact.event_id == result.event_id for fact in self._history):
            raise ValueError("result event_id is already committed")
        if result.outcome != "unknown":
            self.apply(result)
        return result

    def _apply_event(self, event: Event) -> None:
        if not isinstance(event, DurableEvent):
            raise TypeError("Session transitions require domain events")
        dependencies = self._pending_dependencies(event)
        if not self._history:
            if not isinstance(event, SessionStartedEvent):
                raise ValueError("Session history must start with its creation fact")
            self._history.append(event)
            return
        calls = self.calls
        current = self._current_call(calls)
        active = current.requested.operation_id if current is not None else None
        requests = {request.event_id: request for request in pending_requests(self._history)}

        def call_for(operation_id: str) -> Call:
            call = calls.get(operation_id)
            if call is None:
                raise ValueError("event references unknown operation")
            return call

        if event.session_id != self.session_id:
            raise ValueError("event belongs to a different agent session")
        event_ids = {fact.event_id for fact in self._history}
        if event.event_id in event_ids:
            raise ValueError("duplicate event_id")
        if isinstance(event, SessionStartedEvent):
            raise ValueError("Session creation must be the first event")
        if isinstance(event, ExtensionEvent):
            covered = event.covers_through_event_index
            if covered is not None and covered >= self.next_event_index:
                raise ValueError("extension event references future history")
            if event.in_reply_to is not None:
                request = next(
                    (fact for fact in self._history if fact.event_id == event.in_reply_to), None
                )
                if not isinstance(request, ExtensionEvent):
                    raise ValueError("extension input references an unknown request")
                self.validate_input(event)
        child_output = (
            isinstance(event, CallResultEvent)
            and call_for(event.operation_id).requested.parent_event_id is not None
        )
        if isinstance(event, ModelCallFinishedEvent) and not child_output:
            known = {call.tool_call_id for call in self._model_tool_calls()}
            for proposed in event.tool_calls:
                if proposed.tool_call_id in known or proposed.tool_call_id in calls:
                    raise ValueError(f"duplicate tool_call_id: {proposed.tool_call_id}")
                known.add(proposed.tool_call_id)
        elif isinstance(event, ToolCallFinishedEvent):
            if not child_output and not any(
                call.tool_call_id == event.tool_call_id for call in self._model_tool_calls()
            ):
                raise ValueError(f"tool result references unknown call: {event.tool_call_id}")
            if call_for(event.operation_id).finished:
                raise ValueError(f"tool call already finished: {event.tool_call_id}")
        if isinstance(event, CallRequestedEvent):
            if event.operation_id in calls:
                raise ValueError("duplicate operation_id")
            suggested_tool = next(
                (
                    call
                    for call in self._model_tool_calls()
                    if call.tool_call_id == event.operation_id
                ),
                None,
            )
            if (
                suggested_tool is not None
                and event.parent_event_id is None
                and (
                    not isinstance(event, ToolCallRequestedEvent)
                    or event.name != suggested_tool.name
                    or json.dumps(event.arguments, sort_keys=True, allow_nan=False)
                    != json.dumps(suggested_tool.arguments, sort_keys=True, allow_nan=False)
                )
            ):
                raise ValueError("call request refers to different operation input")
            parent = self.parent_request(event)
            source_version = None
            if parent is not None:
                caller = call_for(parent.operation_id)
                if active != parent.operation_id:
                    raise ValueError("child does not match a runnable parent operation")
                caller.validate_child_request(event)
                if event.source_id is not None:
                    source_version = self.binding.interceptor_version(
                        hook="model_call" if parent.kind == "model" else "tool_call",
                        source_id=event.source_id,
                        phase="before",
                    )
                if any(
                    call.tool_call_id == event.operation_id for call in self._model_tool_calls()
                ):
                    raise ValueError("child operation reuses a tool call identity")
            elif active is not None:
                raise ValueError("cannot request an operation while another is active")
            for dependency in dependencies:
                prerequisite = requests[dependency]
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
        elif isinstance(event, CallAwaitingEvent):
            caller = call_for(event.operation_id)
            if active != event.operation_id or caller.dependency_wait:
                raise ValueError("only a runnable active operation can wait")
            if event.error is None:
                source_version = (
                    self.binding.interceptor_version(
                        hook="model_call" if caller.requested.kind == "model" else "tool_call",
                        source_id=event.source_id,
                        phase="before",
                    )
                    if event.source_id is not None
                    else None
                )
                if not dependencies:
                    raise ValueError("a wait requires at least one unfinished dependency")
                for dependency in dependencies:
                    prerequisite = requests[dependency]
                    if isinstance(prerequisite, CallRequestedEvent):
                        child = call_for(prerequisite.operation_id)
                        if child.requested not in caller.children or child.finished:
                            raise ValueError("operation must wait for an unfinished direct child")
                    elif (
                        event.source_id is None
                        or prerequisite.operation_id != event.operation_id
                        or prerequisite.source_id != event.source_id
                        or prerequisite.source_version != source_version
                    ):
                        raise ValueError("event wait requires its own unanswered request event")
            caller.validate_fact(event)
        elif isinstance(event, CallResultEvent) and active != event.operation_id:
            call = call_for(event.operation_id)
            call.validate_parent_failure(event)
            call.validate_fact(event)
        elif isinstance(event, ExtensionEvent | ToolCallDispatchedEvent | CallResultEvent):
            call = call_for(event.operation_id)
            if active not in (event.operation_id, None) and not (
                isinstance(event, ExtensionEvent) and event.phase == "input"
            ):
                raise ValueError("event does not belong to the active operation")
            if isinstance(event, ToolCallDispatchedEvent) and any(
                isinstance(fact, ToolCallDispatchedEvent)
                and fact.request.request_id == event.request.request_id
                for fact in self._history
            ):
                raise ValueError("duplicate request")
            call.validate_fact(event)
        self._history.append(event)

    def next_call(self) -> CallRequestedEvent | None:
        """Propose the current or next call; its request must commit before execution."""
        active = self.active_call
        if active is not None:
            return active.requested.model_copy(deep=True)
        pending = self.pending_tool_calls()
        if pending:
            call = pending[0]
            return ToolCallRequestedEvent(
                session_id=self.session_id,
                operation_id=call.tool_call_id,
                name=call.name,
                arguments=call.arguments,
            ).model_copy(deep=True)
        if self.model_pending:
            return ModelCallRequestedEvent(session_id=self.session_id)
        return None

    @property
    def max_operations_per_run(self) -> int:
        return self.config.max_operations_per_run

    @classmethod
    def from_history(cls, history: Iterable[Event]) -> AgentSession:
        return cls(history=history)
