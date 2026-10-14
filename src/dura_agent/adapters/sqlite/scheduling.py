"""Disposable scheduling state, never an execution ledger or a session snapshot."""

from datetime import UTC

from pydantic import BaseModel, ConfigDict

from dura_agent.core.events import (
    Event,
    InputExpiredEvent,
    InputReceivedEvent,
    InputRequestedEvent,
    InterceptionFailedEvent,
    InterceptionRejectedEvent,
    OperationCompletedEvent,
    OperationRequestedEvent,
    OperationResolvedEvent,
    ReasoningEvent,
    ToolCallFinishedEvent,
    UserMessageEvent,
)


class SchedulingState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    next_event_index: int = 0
    model_pending: bool = False
    pending_tools: int = 0
    active_operation_id: str | None = None
    blocked: bool = False
    waiting: InputRequestedEvent | None = None

    def apply(self, event: Event) -> None:
        if isinstance(event, UserMessageEvent):
            self.model_pending = True
        elif isinstance(event, ReasoningEvent):
            self.model_pending = False
            self.pending_tools += len(event.tool_calls)
        elif isinstance(event, ToolCallFinishedEvent):
            self.pending_tools -= 1
            self.model_pending = True
        elif isinstance(event, OperationRequestedEvent):
            self.active_operation_id = event.operation.operation_id
            self.blocked = False
            self.waiting = None
        elif isinstance(event, InputRequestedEvent):
            self.waiting = event
        elif isinstance(event, InputReceivedEvent | InputExpiredEvent | InterceptionRejectedEvent):
            self.waiting = None
        elif isinstance(event, InterceptionFailedEvent):
            self.blocked = True
            self.waiting = None
        elif isinstance(event, OperationCompletedEvent):
            self.blocked = event.outcome == "unknown" or event.error is not None
            self.waiting = None
            if not self.blocked:
                self.active_operation_id = None
        elif isinstance(event, OperationResolvedEvent):
            self.active_operation_id = None
            self.blocked = False
            self.waiting = None
        # All other facts are intentionally scheduling-neutral.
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

    def validate_reply(self, event: InputReceivedEvent) -> None:
        waiting = self.waiting
        if (
            self.blocked
            or waiting is None
            or waiting.request.request_id != event.response.request_id
            or self.active_operation_id != event.operation_id
        ):
            raise ValueError("input request is no longer pending")
