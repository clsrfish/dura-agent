"""Call inputs, child-call proposals and interceptor policy contracts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Annotated, Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator

from dura_agent.core.session.call import Call
from dura_agent.core.session.events import (
    CallRequestedEvent,
    EventId,
    ExtensionEvent,
    ModelCallFinishedEvent,
    ToolCallFinishedEvent,
    UserMessageEvent,
    validate_dependencies,
)
from dura_agent.core.session.models import ModelSettings
from dura_agent.core.tools.contracts import ToolDefinition

ModelInputEvent = Annotated[
    UserMessageEvent | ModelCallFinishedEvent | ToolCallFinishedEvent,
    Field(discriminator="event_type"),
]


class ModelRequest(BaseModel):
    """Detached, bounded facts and instructions; the Provider owns its message format.

    The fingerprint binds interception and recovery to the same facts, prompts,
    settings and tools without persisting a second copy of the request.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    events: tuple[ModelInputEvent, ...] = ()
    system_prompt: str | None = None
    prompt: str | None = Field(default=None, min_length=1)
    tools: tuple[ToolDefinition, ...] = ()
    model: ModelSettings | None = None

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(encoded.encode()).hexdigest()

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("model prompt must not be blank")
        return value

    @model_validator(mode="after")
    def validate_context(self) -> Self:
        if len({tool.name for tool in self.tools}) != len(self.tools):
            raise ValueError("model request has duplicate tool definitions")
        if len({event.session_id for event in self.events}) > 1:
            raise ValueError("model request contains events from different sessions")
        if len({event.event_id for event in self.events}) != len(self.events):
            raise ValueError("model request contains duplicate events")
        known: set[str] = set()
        pending: set[str] = set()
        for event in self.events:
            if isinstance(event, ToolCallFinishedEvent):
                if event.outcome == "unknown":
                    raise ValueError("model request contains an uncertain tool result")
                if event.tool_call_id not in pending:
                    raise ValueError("model request contains an unmatched tool result")
                pending.remove(event.tool_call_id)
            elif isinstance(event, ModelCallFinishedEvent):
                for call in event.tool_calls:
                    if call.tool_call_id in known:
                        raise ValueError("model request contains duplicate tool calls")
                    known.add(call.tool_call_id)
                    pending.add(call.tool_call_id)
        if pending:
            raise ValueError("model request has missing tool results")
        return self


class ChildCallRequest(BaseModel):
    """Propose a concrete child request without deciding whether its parent must wait."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str = Field(min_length=1)
    request: CallRequestedEvent = Field(discriminator="event_type")


class _Decision(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    events: tuple[ExtensionEvent, ...] = ()
    children: tuple[ChildCallRequest, ...] = ()


class Continue(_Decision):
    """Call the next step; only the proposed events and children become durable facts."""

    kind: Literal["continue"] = "continue"


class Reject(_Decision):
    kind: Literal["reject"] = "reject"
    reason: str


class Wait(_Decision):
    """Stop this pass until every prerequisite request has its committed result or reply."""

    kind: Literal["wait"] = "wait"
    dependencies: tuple[EventId, ...] = Field(min_length=1)

    @field_validator("dependencies")
    @classmethod
    def validate_dependency_ids(cls, value: tuple[EventId, ...]) -> tuple[EventId, ...]:
        return validate_dependencies(value)


InterceptorDecision = Annotated[Continue | Reject | Wait, Field(discriminator="kind")]


type InterceptionPhase = Literal["before", "after"]


@dataclass(frozen=True, kw_only=True)
class _InterceptionContext:
    """Read-only policy view; nested operations, requests and results must not be mutated.

    result is available only after execution. events contains committed history,
    excluding other interceptors' uncommitted output. parent is the original parent
    request. source_id/source_version identify the current interceptor; a child
    request's source_id identifies its creator in the parent's hook.
    """

    session_id: str
    operation: CallRequestedEvent
    parent: CallRequestedEvent | None = None
    source_event_index: int | None = None
    tool_calls_completed: int = 0
    model_request: ModelRequest | None = None
    events: tuple[ExtensionEvent, ...] = ()
    source_id: str | None = None
    source_version: str | None = None
    source_event_id: str | None = None
    correlation_id: str | None = None

    def event(
        self,
        name: str,
        value: JsonValue,
        *,
        data_version: int = 1,
        covers_through_event_index: int | None = None,
        dependencies: tuple[EventId, ...] = (),
        reply_name: str | None = None,
        reply_version: int | None = None,
    ) -> ExtensionEvent:
        if self.source_id is None or self.source_version is None:
            raise ValueError("creating an extension event requires its interceptor identity")
        return ExtensionEvent(
            session_id=self.session_id,
            operation_id=self.operation.operation_id,
            source_id=self.source_id,
            source_version=self.source_version,
            hook="model_call" if self.operation.kind == "model" else "tool_call",
            phase="completion" if isinstance(self, AfterInterception) else "interception",
            name=name,
            value=value,
            data_version=data_version,
            covers_through_event_index=covers_through_event_index,
            causation_id=self.source_event_id,
            correlation_id=self.correlation_id,
            dependencies=dependencies,
            reply_name=reply_name,
            reply_version=reply_version,
        )


@dataclass(frozen=True, kw_only=True)
class BeforeInterception(_InterceptionContext):
    phase: Literal["before"] = "before"
    children: tuple[Call, ...] = ()

    def __post_init__(self) -> None:
        if self.phase != "before":
            raise ValueError("before context requires the before phase")

    def child(self, key: str) -> Call | None:
        return next(
            (
                child
                for child in self.children
                if child.requested.child_key == key and child.requested.source_id == self.source_id
            ),
            None,
        )


@dataclass(frozen=True, kw_only=True)
class AfterInterception(_InterceptionContext):
    result: ModelCallFinishedEvent | ToolCallFinishedEvent
    phase: Literal["after"] = "after"

    def __post_init__(self) -> None:
        if self.phase != "after" or not isinstance(
            self.result, ModelCallFinishedEvent | ToolCallFinishedEvent
        ):
            raise ValueError("after context requires an executed result")


type InterceptorContext = BeforeInterception | AfterInterception


class Interceptor(Protocol):
    """Handle reentrant before checks and staged execution results through one interface.

    Before checks read committed events on every pass until execution starts.
    Continue itself is not persisted; extensions own any durable business state.
    Only before may Reject or Wait. After may only Continue with events;
    it cannot undo an executed call or alter its result.
    """

    @property
    def phases(self) -> tuple[InterceptionPhase, ...]: ...

    @property
    def id(self) -> str: ...

    @property
    def version(self) -> str: ...

    @property
    def binding(self) -> dict[str, JsonValue]:
        """Return a detached JSON configuration snapshot, without runtime state or callables."""
        ...

    async def intercept(self, context: InterceptorContext) -> InterceptorDecision: ...
