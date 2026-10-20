"""Business facts with Session ownership; log metadata belongs to core.storage."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal, Self
from uuid import uuid4

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    field_validator,
    model_validator,
)

from dura_agent.core.session.models import AgentSessionConfig, SessionBinding, SessionId
from dura_agent.core.tools.contracts import ToolCall, ToolDispatch, ToolOutcome

type EventId = str


type ToolCallId = str


def new_event_id() -> EventId:
    return str(uuid4())


def validate_dependencies(dependencies: tuple[EventId, ...]) -> tuple[EventId, ...]:
    if any(not dependency.strip() for dependency in dependencies):
        raise ValueError("dependency event IDs must not be blank")
    if len(set(dependencies)) != len(dependencies):
        raise ValueError("dependency event IDs must be unique")
    return dependencies


class DurableEvent(BaseModel):
    """Business fact with Session ownership and causal identifiers, not storage position.

    causation_id points to the immediate cause; correlation_id connects an interaction;
    neither identifies an operation. dependencies references prerequisite event IDs:
    calls require a final result, extension requests require their declared reply,
    and other facts are satisfied when committed. Session consumes facts in stream order;
    log positions and recording times remain outside the event protocol.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: SessionId = Field(min_length=1)
    event_id: EventId = Field(default_factory=new_event_id, min_length=1)
    causation_id: EventId | None = Field(default=None, min_length=1)
    correlation_id: EventId | None = Field(default=None, min_length=1)
    dependencies: tuple[EventId, ...] = ()

    @field_validator("dependencies")
    @classmethod
    def validate_dependency_ids(cls, value: tuple[EventId, ...]) -> tuple[EventId, ...]:
        return validate_dependencies(value)

    @model_validator(mode="after")
    def validate_no_self_dependency(self) -> Self:
        if self.event_id in self.dependencies:
            raise ValueError("an event cannot depend on itself")
        return self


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


class ModelCallRequestedEvent(DurableEvent):
    """Pin a call and its history boundary; requesting a child does not execute it."""

    event_type: Literal["model_call_requested"] = "model_call_requested"
    operation_id: str = Field(default_factory=new_event_id, min_length=1)
    prompt: str | None = Field(default=None, min_length=1)
    parent_event_id: EventId | None = Field(default=None, min_length=1)
    child_key: str | None = Field(default=None, min_length=1)
    source_id: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_origin(self) -> Self:
        validate_call_origin(self)
        return self

    @property
    def kind(self) -> Literal["model"]:
        return "model"

    @property
    def fingerprint(self) -> str:
        return _call_fingerprint(self)

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("model prompt must not be blank")
        return value


class ToolCallRequestedEvent(DurableEvent):
    event_type: Literal["tool_call_requested"] = "tool_call_requested"
    operation_id: str = Field(default_factory=new_event_id, min_length=1)
    name: str
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    parent_event_id: EventId | None = Field(default=None, min_length=1)
    child_key: str | None = Field(default=None, min_length=1)
    source_id: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_origin(self) -> Self:
        validate_call_origin(self)
        return self

    @property
    def kind(self) -> Literal["tool"]:
        return "tool"

    @property
    def fingerprint(self) -> str:
        return _call_fingerprint(self)


class ModelCallAwaitingEvent(DurableEvent):
    """Stop a chain on an explicit dependency, independently of extension event meaning."""

    event_type: Literal["model_call_awaiting"] = "model_call_awaiting"
    operation_id: str = Field(min_length=1)
    dependencies: tuple[EventId, ...] = Field(min_length=1)
    source_id: str | None = Field(default=None, min_length=1)
    operation_fingerprint: str
    input_fingerprint: str | None = None
    error: str | None = Field(default=None, min_length=1)
    details: JsonValue = None

    @model_validator(mode="after")
    def validate_confirmation(self) -> Self:
        if self.error is not None:
            if self.source_id is not None or len(self.dependencies) != 1:
                raise ValueError("result confirmation requires one call request and no interceptor")
        elif self.details is not None:
            raise ValueError("error details belong to a final-result wait")
        return self


class ToolCallAwaitingEvent(DurableEvent):
    event_type: Literal["tool_call_awaiting"] = "tool_call_awaiting"
    operation_id: str = Field(min_length=1)
    dependencies: tuple[EventId, ...] = Field(min_length=1)
    source_id: str | None = Field(default=None, min_length=1)
    operation_fingerprint: str
    input_fingerprint: str | None = None
    error: str | None = Field(default=None, min_length=1)
    details: JsonValue = None

    @model_validator(mode="after")
    def validate_confirmation(self) -> Self:
        if self.error is not None:
            if self.source_id is not None or len(self.dependencies) != 1:
                raise ValueError("result confirmation requires one call request and no interceptor")
        elif self.details is not None:
            raise ValueError("error details belong to a final-result wait")
        return self


class ToolCallDispatchedEvent(DurableEvent):
    """A committed tool call ready for a consumer to return ToolCallFinishedEvent.

    Core does not interpret the dispatch arguments; the named tool's executor does.
    """

    event_type: Literal["tool_call_dispatched"] = "tool_call_dispatched"
    request: ToolDispatch
    tool_call_id: ToolCallId = Field(min_length=1)
    tool_name: str
    tool_version: str
    operation_fingerprint: str

    @property
    def operation_id(self) -> str:
        return self.tool_call_id


class ModelCallFinishedEvent(DurableEvent):
    """Model output or failure; Provider candidates become facts only after Runtime commits."""

    event_type: Literal["model_call_finished"] = "model_call_finished"
    operation_id: str = Field(min_length=1)
    outcome: Literal["succeeded", "failed"] = "succeeded"
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    stop_reason: str | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    response_model: str | None = None
    response_id: str | None = None
    error: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_outcome(self) -> Self:
        if self.outcome == "succeeded":
            if self.content is None or self.error is not None:
                raise ValueError("a successful model call requires content without an error")
        elif (
            self.error is None
            or self.content is not None
            or self.tool_calls
            or self.stop_reason is not None
            or self.input_tokens is not None
            or self.output_tokens is not None
            or self.response_model is not None
            or self.response_id is not None
        ):
            raise ValueError("a failed model call requires an error without model output")
        return self


class ToolCallFinishedEvent(DurableEvent):
    """A call's result, including rejection before dispatch.

    Consumers identify the dispatched request and their receipt; undispatched
    calls have no request or receipt. An unknown receipt may be staged in the inbox,
    but cannot be committed as Finished; it blocks the call for reconciliation.
    """

    event_type: Literal["tool_call_finished"] = "tool_call_finished"
    tool_call_id: ToolCallId = Field(min_length=1)
    outcome: ToolOutcome
    result: JsonValue
    request_id: str | None = None
    received_at: AwareDatetime | None = None

    @property
    def operation_id(self) -> str:
        return self.tool_call_id


class ExtensionEvent(DurableEvent):
    """An open, namespaced fact. Only its extension interprets name, version and value."""

    event_type: Literal["extension_event"] = "extension_event"
    operation_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    source_version: str = Field(min_length=1)
    hook: Literal["model_call", "tool_call"]
    phase: Literal["interception", "completion", "input"]
    name: str = Field(min_length=1)
    data_version: int = Field(default=1, ge=1)
    value: JsonValue
    covers_through_event_index: int | None = Field(default=None, ge=0)
    in_reply_to: str | None = None
    reply_name: str | None = Field(default=None, min_length=1)
    reply_version: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_value(self) -> Self:
        if not self.name.strip():
            raise ValueError("extension event name must not be blank")
        if self.reply_name is not None:
            if not self.reply_name.strip():
                raise ValueError("extension reply name must not be blank")
            if self.phase != "interception" or self.reply_version is None:
                raise ValueError("only extension requests may declare a reply name and version")
        elif self.reply_version is not None:
            raise ValueError("reply version requires a reply name")
        if (self.phase == "input") != (self.in_reply_to is not None):
            raise ValueError("extension input must identify its request event")
        if self.phase == "input" and self.covers_through_event_index is not None:
            raise ValueError("extension input cannot declare history coverage")
        json.dumps(self.value, allow_nan=False)
        return self

    def reply(self, name: str, value: JsonValue, *, data_version: int = 1) -> ExtensionEvent:
        """Build a reply owned by the original Session and extension, regardless of UI location."""
        return ExtensionEvent(
            session_id=self.session_id,
            operation_id=self.operation_id,
            source_id=self.source_id,
            source_version=self.source_version,
            hook=self.hook,
            phase="input",
            name=name,
            value=value,
            data_version=data_version,
            in_reply_to=self.event_id,
            causation_id=self.event_id,
            correlation_id=self.correlation_id,
        )

    def validate_reply(self, event: ExtensionEvent) -> None:
        if (
            self.phase != "interception"
            or self.reply_name is None
            or event.phase != "input"
            or event.name != self.reply_name
            or event.data_version != self.reply_version
            or event.session_id != self.session_id
            or event.source_id != self.source_id
            or event.source_version != self.source_version
            or event.operation_id != self.operation_id
            or event.hook != self.hook
            or event.in_reply_to != self.event_id
            or event.causation_id != self.event_id
            or event.correlation_id != self.correlation_id
        ):
            raise ValueError("extension reply does not match its original request")


CallRequestedEvent = ModelCallRequestedEvent | ToolCallRequestedEvent
CallAwaitingEvent = ModelCallAwaitingEvent | ToolCallAwaitingEvent
CallResultEvent = ModelCallFinishedEvent | ToolCallFinishedEvent


def validate_call_origin(event: CallRequestedEvent) -> None:
    """A child names its parent request and creator-local key; roots have neither."""
    for value in (event.parent_event_id, event.child_key, event.source_id):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError("call origin fields must be nonblank event IDs, keys or source IDs")
    if (event.parent_event_id is None) != (event.child_key is None):
        raise ValueError("child calls require both a parent request event and a child key")
    if event.source_id is not None and event.parent_event_id is None:
        raise ValueError("a call creator requires a parent request event")
    if event.parent_event_id == event.event_id:
        raise ValueError("a call cannot be its own parent")


def _call_fingerprint(event: CallRequestedEvent) -> str:
    """Bind the call input independently of its publication and parent assignment."""
    encoded = json.dumps(
        event.model_dump(
            mode="json",
            exclude={
                "session_id",
                "event_id",
                "causation_id",
                "correlation_id",
                "parent_event_id",
                "child_key",
                "source_id",
            },
        ),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


Event = Annotated[
    SessionStartedEvent
    | UserMessageEvent
    | CallRequestedEvent
    | CallAwaitingEvent
    | ToolCallDispatchedEvent
    | ModelCallFinishedEvent
    | ToolCallFinishedEvent
    | ExtensionEvent,
    Field(discriminator="event_type"),
]


EVENT_ADAPTER: TypeAdapter[Event] = TypeAdapter(Event)
