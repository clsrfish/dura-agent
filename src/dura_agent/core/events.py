from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter

from dura_agent.core.interaction import InputRequest, InputResponse
from dura_agent.core.operations import Operation

type SessionId = str
type AgentId = str
type EventId = str
type ToolCallId = str
type ToolOutcome = Literal["succeeded", "failed", "unknown"]


def new_event_id() -> EventId:
    return str(uuid4())


class DurableEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: EventId = Field(default_factory=new_event_id)
    schema_version: Literal[1] = 1
    causation_id: EventId | None = None
    correlation_id: str | None = None
    operation_id: str | None = None


class SessionStartedEvent(DurableEvent):
    event_type: Literal["session_started"] = "session_started"
    configuration_fingerprint: str | None = None


class UserMessageEvent(DurableEvent):
    event_type: Literal["user_message"] = "user_message"
    content: str


class ToolCall(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_call_id: ToolCallId
    name: str
    arguments: dict[str, JsonValue]


class ReasoningEvent(DurableEvent):
    event_type: Literal["reasoning"] = "reasoning"
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    stop_reason: str | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    response_model: str | None = None
    response_id: str | None = None


class ToolCallFinishedEvent(DurableEvent):
    event_type: Literal["tool_call_finished"] = "tool_call_finished"
    tool_call_id: ToolCallId
    outcome: ToolOutcome
    result: JsonValue


class OperationRequestedEvent(DurableEvent):
    event_type: Literal["operation_requested"] = "operation_requested"
    operation: Operation


class InterceptionPassedEvent(DurableEvent):
    event_type: Literal["interception_passed"] = "interception_passed"
    interceptor_id: str
    interceptor_version: str
    operation_fingerprint: str


class InputRequestedEvent(DurableEvent):
    event_type: Literal["input_requested"] = "input_requested"
    request: InputRequest
    source: Literal["interceptor", "tool"]
    source_id: str
    source_version: str
    operation_fingerprint: str


class InputReceivedEvent(DurableEvent):
    event_type: Literal["input_received"] = "input_received"
    response: InputResponse
    received_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class InputExpiredEvent(DurableEvent):
    event_type: Literal["input_expired"] = "input_expired"
    request_id: str


class InterceptionRejectedEvent(DurableEvent):
    event_type: Literal["interception_rejected"] = "interception_rejected"
    interceptor_id: str
    interceptor_version: str
    operation_fingerprint: str
    reason: str


class InterceptionFailedEvent(DurableEvent):
    event_type: Literal["interception_failed"] = "interception_failed"
    error: str


class OperationStartedEvent(DurableEvent):
    event_type: Literal["operation_started"] = "operation_started"
    attempt_id: str


class OperationCompletedEvent(DurableEvent):
    event_type: Literal["operation_completed"] = "operation_completed"
    attempt_id: str
    outcome: ToolOutcome
    error: str | None = None
    details: JsonValue = None


class OperationResolvedEvent(DurableEvent):
    event_type: Literal["operation_resolved"] = "operation_resolved"
    actor_id: str
    reason: str


Event = Annotated[
    SessionStartedEvent
    | UserMessageEvent
    | ReasoningEvent
    | ToolCallFinishedEvent
    | OperationRequestedEvent
    | InterceptionPassedEvent
    | InterceptionRejectedEvent
    | InterceptionFailedEvent
    | InputRequestedEvent
    | InputReceivedEvent
    | InputExpiredEvent
    | OperationStartedEvent
    | OperationCompletedEvent
    | OperationResolvedEvent,
    Field(discriminator="event_type"),
]

EVENT_ADAPTER: TypeAdapter[Event] = TypeAdapter(Event)
