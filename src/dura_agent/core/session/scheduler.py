from __future__ import annotations

from datetime import UTC
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from dura_agent.core.session.events import (
    CallAwaitingEvent,
    CallRequestedEvent,
    DurableEvent,
    Event,
    ExtensionEvent,
    ModelCallFinishedEvent,
    SessionStartedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    UserMessageEvent,
    validate_call_origin,
)


class SuspendedOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation_id: str
    waiting: ToolCallDispatchedEvent | None = None
    event_wait: CallRequestedEvent | CallAwaitingEvent


class SessionScheduler(BaseModel):
    """Event-derived scheduling decisions, shared by Session replay and ready-work indexes.

    It neither executes calls nor accesses storage. Its state can be rebuilt from events.
    """

    model_config = ConfigDict(extra="forbid")

    next_event_index: int = 0
    model_pending: bool = False
    pending_tools: int = 0
    active_operation_id: str | None = None
    blocked: bool = False
    waiting: ToolCallDispatchedEvent | None = None
    parents: list[SuspendedOperation] = Field(default_factory=list)
    event_wait: CallRequestedEvent | CallAwaitingEvent | None = None
    requests: dict[
        str, Annotated[CallRequestedEvent | ExtensionEvent, Field(discriminator="event_type")]
    ] = Field(default_factory=dict)

    def pending_dependencies(self, event: DurableEvent) -> tuple[str, ...]:
        return tuple(dependency for dependency in event.dependencies if dependency in self.requests)

    @property
    def reply_dependencies(self) -> tuple[str, ...]:
        waits = [parent.event_wait for parent in self.parents]
        waits.extend(
            request for request in self.requests.values() if isinstance(request, CallRequestedEvent)
        )
        if self.event_wait is not None:
            waits.append(self.event_wait)
        return tuple(
            dict.fromkeys(
                dependency
                for waiting in waits
                for dependency in waiting.dependencies
                if isinstance(self.requests.get(dependency), ExtensionEvent)
            )
        )

    def apply(self, event: Event) -> tuple[str, ...]:
        """Project a fact and activate calls only when all their dependencies finish."""
        if isinstance(event, SessionStartedEvent):
            if self.next_event_index != 0:
                raise ValueError("Session creation must be the first event")
        elif isinstance(event, UserMessageEvent):
            self.model_pending = True
        elif isinstance(event, ModelCallFinishedEvent):
            if event.operation_id == self.active_operation_id and not self.parents:
                self.model_pending = False
                self.pending_tools += len(event.tool_calls)
        elif isinstance(event, ToolCallFinishedEvent):
            if event.outcome == "unknown":
                raise ValueError("an uncertain receipt cannot finish a call")
            if event.operation_id == self.active_operation_id and not self.parents:
                self.pending_tools -= 1
                self.model_pending = True
            if event.operation_id == self.active_operation_id and self.waiting is not None:
                self.waiting = None
        elif isinstance(event, CallRequestedEvent):
            validate_call_origin(event)
            if event.parent_event_id is not None:
                parent_request = self.requests.get(event.parent_event_id)
                if (
                    not isinstance(parent_request, CallRequestedEvent)
                    or parent_request.operation_id != self.active_operation_id
                    or self.blocked
                    or self.event_wait is not None
                ):
                    raise ValueError("child does not match a runnable parent request event")
            self.requests[event.event_id] = event
            if event.parent_event_id is None:
                if self.active_operation_id is not None:
                    raise ValueError("cannot request an operation while another is active")
                self.active_operation_id = event.operation_id
                self.blocked = False
                self.waiting = None
                self.event_wait = event if self.pending_dependencies(event) else None
        elif isinstance(event, CallAwaitingEvent):
            if self.active_operation_id != event.operation_id:
                raise ValueError("only the active operation can wait")
            self.event_wait = event
            if event.error is not None:
                self.blocked = True
                self.waiting = None
        elif isinstance(event, ExtensionEvent):
            if event.in_reply_to is not None:
                self.validate_reply(event)
                del self.requests[event.in_reply_to]
            elif event.reply_name is not None:
                self.requests[event.event_id] = event
        elif isinstance(event, ToolCallDispatchedEvent):
            self.waiting = event
        self.next_event_index += 1
        if isinstance(event, ModelCallFinishedEvent | ToolCallFinishedEvent):
            self.requests = {
                key: request
                for key, request in self.requests.items()
                if request.operation_id != event.operation_id
            }
            if event.operation_id == self.active_operation_id:
                self.blocked = False
                self.waiting = None
                self.event_wait = None
                if self.parents:
                    parent = self.parents.pop()
                    self.active_operation_id = parent.operation_id
                    self.waiting = parent.waiting
                    self.event_wait = parent.event_wait
                else:
                    self.active_operation_id = None
        return self._advance()

    def _advance(self) -> tuple[str, ...]:
        while self.event_wait is not None and not self.blocked:
            dependencies = self.pending_dependencies(self.event_wait)
            if not dependencies:
                operation_id = self.active_operation_id
                assert operation_id is not None
                self.event_wait = None
                return (operation_id,)
            child = next(
                (
                    request
                    for dependency in dependencies
                    for request in (self.requests[dependency],)
                    if isinstance(request, CallRequestedEvent)
                ),
                None,
            )
            if child is None:
                break
            if child.operation_id == self.active_operation_id or any(
                parent.operation_id == child.operation_id for parent in self.parents
            ):
                raise ValueError("cyclic call dependencies")
            assert self.active_operation_id is not None
            self.parents.append(
                SuspendedOperation(
                    operation_id=self.active_operation_id,
                    waiting=self.waiting,
                    event_wait=self.event_wait,
                )
            )
            self.active_operation_id = child.operation_id
            self.waiting = None
            self.event_wait = child
        return ()

    def ready_at(
        self,
        *,
        updated_at: str,
        pending_message: bool,
        pending_response: bool,
        pending_event: bool = False,
    ) -> str | None:
        if self.blocked:
            return None
        if pending_event:
            return updated_at
        if self.event_wait is not None:
            return None
        if self.waiting is not None:
            if pending_response:
                return updated_at
            expires_at = self.waiting.request.expires_at
            return expires_at.astimezone(UTC).isoformat() if expires_at is not None else None
        if self.active_operation_id or self.pending_tools or self.model_pending or pending_message:
            return updated_at
        return None

    def validate_reply(self, event: ToolCallFinishedEvent | ExtensionEvent) -> None:
        if isinstance(event, ExtensionEvent):
            request = self.requests.get(event.in_reply_to or "")
            if (
                not isinstance(request, ExtensionEvent)
                or event.in_reply_to not in self.reply_dependencies
                or self.pending_dependencies(event)
            ):
                raise ValueError("extension event does not match a pending wait")
            request.validate_reply(event)
            return
        if (
            self.blocked
            or self.event_wait is not None
            or self.waiting is None
            or self.waiting.request.request_id != event.request_id
            or self.active_operation_id != event.operation_id
            or self.waiting.tool_call_id != event.tool_call_id
        ):
            raise ValueError("request is no longer pending")
