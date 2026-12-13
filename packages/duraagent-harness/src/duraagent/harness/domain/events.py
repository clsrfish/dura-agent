"""Immutable domain events; acceptance adds them to Session history."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from typing import ClassVar
from uuid import uuid4

from ._validation import Json, aware_time, finite_json, nonblank, revalidated, valid_session_mode
from .value_objects import (
    CallOrigin,
    ContentBlock,
    ModelResponse,
    ModelResponseMetadata,
    ModelSettings,
    ModelToolCall,
    SessionBinding,
    SessionChoices,
    ToolResponse,
    ToolResultSpec,
)


def new_id() -> str:
    return uuid4().hex


@dataclass(frozen=True, kw_only=True)
class Event:
    session_id: str
    event_id: str = field(default_factory=new_id)
    causation_id: str | None = None
    correlation_id: str | None = None
    dependencies: tuple[str, ...] = ()

    def __post_init__(self):
        nonblank(self.session_id, "Session identity")
        nonblank(self.event_id, "Event identity")
        for name in ("causation_id", "correlation_id"):
            if getattr(self, name) is not None:
                nonblank(getattr(self, name), name)
        if not isinstance(self.dependencies, tuple | list):
            raise ValueError("Prerequisites must be a sequence of identities")
        for dependency in self.dependencies:
            nonblank(dependency, "prerequisite")
        if len(set(self.dependencies)) != len(self.dependencies):
            raise ValueError("Duplicate prerequisites")
        if self.event_id in self.dependencies:
            raise ValueError("An Event cannot depend on itself")
        object.__setattr__(self, "dependencies", tuple(self.dependencies))


@dataclass(frozen=True, kw_only=True)
class SessionCreatedEvent(Event):
    config: SessionChoices = field(default_factory=SessionChoices)
    binding: SessionBinding = field(default_factory=SessionBinding)
    metadata: dict[str, Json] = field(default_factory=dict)

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.config, SessionChoices) or not isinstance(
            self.binding, SessionBinding
        ):
            raise ValueError("Invalid Session creation choices")
        if not isinstance(self.metadata, dict):
            raise ValueError("Session metadata must be a JSON object")
        finite_json(self.metadata)
        if "mode" in self.metadata:
            valid_session_mode(self.metadata["mode"])
        object.__setattr__(self, "metadata", deepcopy(self.metadata))


@dataclass(frozen=True, kw_only=True)
class SessionMetadataUpdatedEvent(Event):
    metadata: dict[str, Json]

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.metadata, dict):
            raise ValueError("Session metadata update must be a JSON object")
        finite_json(self.metadata)
        if "mode" in self.metadata:
            valid_session_mode(self.metadata["mode"])
        object.__setattr__(self, "metadata", deepcopy(self.metadata))


@dataclass(frozen=True, kw_only=True)
class SessionConfigUpdatedEvent(Event):
    model: ModelSettings | None = None
    max_operations_per_run: int | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.model is None and self.max_operations_per_run is None:
            raise ValueError("Session configuration update must specify at least one setting")
        if self.model is not None:
            if not isinstance(self.model, ModelSettings):
                raise ValueError("Session model update must be ModelSettings")
            object.__setattr__(self, "model", deepcopy(revalidated(self.model)))
        if self.max_operations_per_run is not None and (
            type(self.max_operations_per_run) is not int or self.max_operations_per_run <= 0
        ):
            raise ValueError("max_operations_per_run must be a positive integer")


@dataclass(frozen=True, kw_only=True)
class SessionBindingUpdatedEvent(Event):
    binding: SessionBinding

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.binding, SessionBinding):
            raise ValueError("Session binding update must be a SessionBinding")
        object.__setattr__(self, "binding", deepcopy(revalidated(self.binding)))


@dataclass(frozen=True, kw_only=True)
class UserInputEvent(Event):
    content: str
    content_blocks: tuple[ContentBlock, ...] = ()

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.content, str):
            raise ValueError("User input must be text")
        if not isinstance(self.content_blocks, tuple | list):
            raise ValueError("User content_blocks must be a sequence of ContentBlock")
        blocks: list[ContentBlock] = []
        for block in self.content_blocks:
            if not isinstance(block, ContentBlock):
                raise ValueError("User content_blocks items must be ContentBlock instances")
            blocks.append(revalidated(block))
        object.__setattr__(self, "content_blocks", tuple(blocks))


@dataclass(frozen=True, kw_only=True)
class CallEvent(Event):
    call_id: str

    def __post_init__(self):
        super().__post_init__()
        nonblank(self.call_id, "Call identity")


@dataclass(frozen=True, kw_only=True)
class CallRequestEvent(CallEvent):
    call_id: str = field(default_factory=new_id)
    origin: CallOrigin | None = None
    kind: ClassVar[str]

    def __post_init__(self):
        super().__post_init__()
        if self.origin is not None and (
            not isinstance(self.origin, CallOrigin) or self.origin.call_id == self.call_id
        ):
            raise ValueError("Derivation requires a distinct source Call")


@dataclass(frozen=True, kw_only=True)
class ModelCallRequestEvent(CallRequestEvent):
    kind: ClassVar[str] = "model"
    prompt: str | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.prompt is not None and not isinstance(self.prompt, str):
            raise ValueError("Model prompt must be text")


@dataclass(frozen=True, kw_only=True)
class ToolCallRequestEvent(CallRequestEvent):
    kind: ClassVar[str] = "tool"
    name: str
    arguments: dict[str, Json]

    def __post_init__(self):
        super().__post_init__()
        nonblank(self.name, "tool name")
        if not isinstance(self.arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")
        finite_json(self.arguments)
        object.__setattr__(self, "arguments", deepcopy(self.arguments))


@dataclass(frozen=True, kw_only=True)
class CallStartedEvent(CallEvent):
    result_spec: ToolResultSpec | None = None
    model: ModelSettings | None = None
    arguments: dict[str, Json] | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.result_spec is not None and not isinstance(self.result_spec, ToolResultSpec):
            raise ValueError("Tool execution requires a result specification")
        if self.model is not None and not isinstance(self.model, ModelSettings):
            raise ValueError("Model execution override requires ModelSettings")
        if self.arguments is not None:
            if not isinstance(self.arguments, dict):
                raise ValueError("Tool argument overrides must be a JSON object")
            finite_json(self.arguments)
        object.__setattr__(self, "result_spec", deepcopy(self.result_spec))
        object.__setattr__(self, "model", deepcopy(self.model))
        object.__setattr__(self, "arguments", deepcopy(self.arguments))


@dataclass(frozen=True, kw_only=True)
class CallAttemptFailedEvent(CallEvent):
    reason: str

    def __post_init__(self):
        super().__post_init__()
        nonblank(self.reason, "attempt failure reason")


@dataclass(frozen=True, kw_only=True)
class CallRetryScheduledEvent(CallEvent):
    retry_at: datetime

    def __post_init__(self):
        super().__post_init__()
        nonblank(self.causation_id, "failed attempt identity")
        if not isinstance(self.retry_at, datetime):
            raise ValueError("Retry requires an aware timestamp")
        aware_time(self.retry_at)


@dataclass(frozen=True, kw_only=True)
class FinalResultEvent(CallEvent):
    outcome: str = "succeeded"

    def __post_init__(self):
        super().__post_init__()
        if self.outcome not in {"succeeded", "failed"}:
            raise ValueError("A Final result must be definitive")


@dataclass(frozen=True, kw_only=True)
class ModelResultEvent(FinalResultEvent):
    content: str | None = None
    error: str | None = None
    tool_calls: tuple[ModelToolCall, ...] = ()
    stop_reason: str | None = None
    metadata: ModelResponseMetadata = field(default_factory=ModelResponseMetadata)

    def __post_init__(self):
        super().__post_init__()
        if self.outcome == "succeeded":
            if not isinstance(self.content, str) or self.error is not None:
                raise ValueError("Successful model output requires content and no error")
        elif (
            not isinstance(self.error, str)
            or not self.error.strip()
            or (self.content is not None or self.tool_calls)
        ):
            raise ValueError("Failed model output requires an error and no output")
        if any(not isinstance(tool, ModelToolCall) for tool in self.tool_calls):
            raise ValueError("Invalid model tool call")
        if len({tool.tool_call_id for tool in self.tool_calls}) != len(self.tool_calls):
            raise ValueError("Duplicate tool call identities within a model response")
        if self.stop_reason is not None:
            nonblank(self.stop_reason, "model stop reason")
        if not isinstance(self.metadata, ModelResponseMetadata):
            raise ValueError("Model output metadata must be ModelResponseMetadata")
        self.metadata.__post_init__()
        object.__setattr__(self, "tool_calls", deepcopy(tuple(self.tool_calls)))
        object.__setattr__(self, "metadata", deepcopy(self.metadata))


@dataclass(frozen=True, kw_only=True)
class ToolResultEvent(FinalResultEvent):
    result: Json
    received_at: datetime | None = None

    def __post_init__(self):
        super().__post_init__()
        finite_json(self.result)
        aware_time(self.received_at)
        object.__setattr__(self, "result", deepcopy(self.result))


@dataclass(frozen=True, kw_only=True)
class ContextCompactedEvent(CallEvent):
    origin_id: str
    origin_version: str
    through_event_id: str
    summary: str
    summary_call_id: str | None = None
    compacted_event_count: int | None = None
    estimated_tokens_before: int | None = None
    context_window_tokens: int | None = None

    def __post_init__(self):
        super().__post_init__()
        for name in ("origin_id", "origin_version", "through_event_id", "summary"):
            nonblank(getattr(self, name), name)
        if self.summary_call_id is not None:
            nonblank(self.summary_call_id, "summary_call_id")
        if self.compacted_event_count is not None and (
            type(self.compacted_event_count) is not int or self.compacted_event_count <= 0
        ):
            raise ValueError("Invalid compacted_event_count")
        if self.estimated_tokens_before is not None and (
            type(self.estimated_tokens_before) is not int or self.estimated_tokens_before < 0
        ):
            raise ValueError("Invalid estimated_tokens_before")
        if self.context_window_tokens is not None and (
            type(self.context_window_tokens) is not int or self.context_window_tokens <= 0
        ):
            raise ValueError("Invalid context_window_tokens")


@dataclass(frozen=True, kw_only=True)
class CallReportTransformedEvent(CallEvent):
    origin_id: str
    origin_version: str
    hook: str
    phase: str = "after"
    report: ModelResponse | ToolResponse

    def __post_init__(self):
        super().__post_init__()
        for name in ("origin_id", "origin_version"):
            nonblank(getattr(self, name), name)
        if self.hook not in {"model_call", "tool_call"} or self.phase != "after":
            raise ValueError("Invalid report transformation point")
        if not isinstance(self.report, ModelResponse | ToolResponse):
            raise ValueError("Transformed report must be a ModelResponse or ToolResponse")
        if (self.hook == "model_call") != isinstance(self.report, ModelResponse):
            raise ValueError("Transformed report family must match its hook")
        if (self.report.session_id, self.report.call_id) != (self.session_id, self.call_id):
            raise ValueError("Transformed report belongs to another Call")
        object.__setattr__(self, "report", deepcopy(self.report))


@dataclass(frozen=True, kw_only=True)
class ResumeRequestedEvent(Event):
    pass


@dataclass(frozen=True, kw_only=True)
class TurnLimitReachedEvent(Event):
    turn_id: str
    limit: int
    operations: int

    def __post_init__(self):
        super().__post_init__()
        nonblank(self.turn_id, "turn identity")
        if type(self.limit) is not int or self.limit <= 0:
            raise ValueError("Turn limit must be positive")
        if type(self.operations) is not int or self.operations < self.limit:
            raise ValueError("A turn limit notification requires reaching its charged bound")


@dataclass(frozen=True, kw_only=True)
class TurnCancelledEvent(Event):
    reason: str = "Cancelled by user"
    cancelled_call_ids: tuple[str, ...] = ()

    def __post_init__(self):
        super().__post_init__()
        nonblank(self.reason, "cancellation reason")
        ids = tuple(self.cancelled_call_ids)
        for call_id in ids:
            nonblank(call_id, "cancelled call identity")
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate cancelled call identity")
        object.__setattr__(self, "cancelled_call_ids", ids)


@dataclass(frozen=True, kw_only=True)
class ExternalInputEvent(Event):
    source: str
    name: str
    value: Json

    def __post_init__(self):
        super().__post_init__()
        nonblank(self.source, "external source")
        nonblank(self.name, "external event name")
        finite_json(self.value)
        object.__setattr__(self, "value", deepcopy(self.value))


type InputEvent = UserInputEvent | ResumeRequestedEvent | ExternalInputEvent
