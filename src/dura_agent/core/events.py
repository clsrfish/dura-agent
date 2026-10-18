"""Business facts with Session ownership; log metadata belongs to core.storage."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Annotated, Literal, Self
from uuid import uuid4

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    model_validator,
)

from dura_agent.core.approval import ApprovalRequest, ApprovalResponse
from dura_agent.core.operations import Operation
from dura_agent.core.session.models import AgentSessionConfig, SessionBinding, SessionId
from dura_agent.core.tools.contracts import ToolCall, ToolDispatch, ToolOutcome


class ExtensionArtifact(BaseModel):
    """Durable extension output committed by Runtime with a decision or execution result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    schema_version: int = Field(default=1, ge=1)
    value: JsonValue
    covers_through_event_index: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_value(self) -> Self:
        if not self.name.strip():
            raise ValueError("artifact name must not be blank")
        json.dumps(self.value, allow_nan=False)
        return self


type EventId = str


type ToolCallId = str


def new_event_id() -> EventId:
    return str(uuid4())


class DurableEvent(BaseModel):
    """Business fact with Session ownership and causal identifiers, not storage position.

    causation_id points to the immediate cause; correlation_id connects an interaction;
    operation_id links a model or tool operation. EventEnvelope determines history order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: SessionId
    event_id: EventId = Field(default_factory=new_event_id)
    schema_version: Literal[1] = 1
    causation_id: EventId | None = None
    correlation_id: str | None = None
    operation_id: str | None = None


class SessionStartedEvent(DurableEvent):
    event_type: Literal["session_started"] = "session_started"
    config: AgentSessionConfig
    binding: SessionBinding = Field(default_factory=SessionBinding)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_bound_config(self) -> Self:
        if self.binding.config is not None and self.config != self.binding.config:
            raise ValueError("Session configuration must match its execution binding")
        return self


class UserMessageEvent(DurableEvent):
    event_type: Literal["user_message"] = "user_message"
    content: str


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
    """A tool result; consumers identify the dispatched request and their receipt."""

    event_type: Literal["tool_call_finished"] = "tool_call_finished"
    tool_call_id: ToolCallId
    outcome: ToolOutcome
    result: JsonValue
    request_id: str | None = None
    actor_id: str | None = None
    received_at: AwareDatetime | None = None


class OperationRequestedEvent(DurableEvent):
    """Pin an operation and its history boundary, excluding later inputs during request recovery."""

    event_type: Literal["operation_requested"] = "operation_requested"
    operation: Operation


class ExtensionArtifactRecordedEvent(DurableEvent):
    event_type: Literal["extension_artifact_recorded"] = "extension_artifact_recorded"
    source_id: str = Field(min_length=1)
    source_version: str = Field(min_length=1)
    hook: Literal["model_call", "tool_call"]
    phase: Literal["interception", "completion"]
    artifact: ExtensionArtifact


class InterceptionPassedEvent(DurableEvent):
    event_type: Literal["interception_passed"] = "interception_passed"
    interceptor_id: str
    interceptor_version: str
    operation_fingerprint: str
    model_request_fingerprint: str | None = None


class ApprovalRequestedEvent(DurableEvent):
    event_type: Literal["approval_requested"] = "approval_requested"
    request: ApprovalRequest
    interceptor_id: str
    interceptor_version: str
    operation_fingerprint: str


class ApprovalResolvedEvent(DurableEvent):
    event_type: Literal["approval_resolved"] = "approval_resolved"
    response: ApprovalResponse
    # Store sets receipt time; replay checks expiry against it, not the time after a restart.
    received_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def request_id(self) -> str:
        return self.response.request_id


class ApprovalExpiredEvent(DurableEvent):
    event_type: Literal["approval_expired"] = "approval_expired"
    request_id: str


class ToolCallDispatchedEvent(DurableEvent):
    """A committed tool call ready for a consumer to return ToolCallFinishedEvent.

    Core does not interpret the dispatch arguments; the named tool's executor does.
    """

    event_type: Literal["tool_call_dispatched"] = "tool_call_dispatched"
    request: ToolDispatch
    tool_call_id: str
    tool_name: str
    tool_version: str
    operation_fingerprint: str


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
    """Close an attempt; ReasoningEvent or ToolCallFinishedEvent carries its business output."""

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
    | ExtensionArtifactRecordedEvent
    | InterceptionPassedEvent
    | InterceptionRejectedEvent
    | InterceptionFailedEvent
    | ApprovalRequestedEvent
    | ApprovalResolvedEvent
    | ApprovalExpiredEvent
    | ToolCallDispatchedEvent
    | OperationStartedEvent
    | OperationCompletedEvent
    | OperationResolvedEvent,
    Field(discriminator="event_type"),
]


EVENT_ADAPTER: TypeAdapter[Event] = TypeAdapter(Event)
