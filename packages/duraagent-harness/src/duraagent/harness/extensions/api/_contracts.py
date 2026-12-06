from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

from duraagent.harness.domain._validation import Json, finite_json, nonblank, revalidated
from duraagent.harness.domain.value_objects import SessionChoices, ToolDefinition, ToolResultSpec

if TYPE_CHECKING:
    from datetime import datetime

    from duraagent.harness.domain import ModelCallRequestEvent, Session
    from duraagent.harness.domain.events import Event
    from duraagent.harness.runtime._contracts import (
        Activation,
        Admission,
        Decision,
        EphemeralUpdate,
        ExecutionPoint,
        InvocationContext,
        InvocationResult,
        Provider,
        Report,
        RetryDecision,
        RuntimeSubscriber,
        SessionSummary,
    )
    from duraagent.harness.runtime._model_input import ModelInput


class Interceptor(Protocol):
    id: str
    version: str
    phases: tuple[str, ...]
    binding: dict[str, Json]

    async def intercept(
        self, session: Session, call_id: str, point: ExecutionPoint, *, report: Report | None = None
    ) -> Decision: ...


type Wrapper = Callable[..., Awaitable[object]]
type InvocationObserver = Callable[[InvocationContext], Callable[[InvocationResult], None]]
type ModelInputProjector = Callable[[Session, ModelCallRequestEvent, ModelInput], ModelInput]
type RetryPolicy = Callable[[Session, str, Exception, datetime], RetryDecision | None]
type LifecycleHook = Callable[[], Awaitable[None]]
type ToolProvider = Callable[[], Sequence[BoundTool]]
type TitleGenerator = Callable[[Session, Event], Awaitable[str | None] | str | None]
type ExtensionActionHandler = Callable[[dict[str, Json]], Awaitable[Json]]


@dataclass(frozen=True, kw_only=True)
class ExtensionAction:
    name: str
    handler: ExtensionActionHandler
    description: str = ""
    input_schema: dict[str, Json] = field(
        default_factory=lambda: {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }
    )

    def __post_init__(self):
        nonblank(self.name, "extension action name")
        if not callable(self.handler):
            raise TypeError("Extension action handler must be callable")
        if not isinstance(self.description, str):
            raise TypeError("Extension action description must be a string")
        if not isinstance(self.input_schema, dict):
            raise ValueError("Extension action input_schema must be a JSON object")
        finite_json(self.input_schema)
        object.__setattr__(self, "input_schema", deepcopy(self.input_schema))


def _freeze_json(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list | tuple):
        return tuple(_freeze_json(item) for item in value)
    return value


def _thaw_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_thaw_json(item) for item in value]
    return value


class ToolRuntimeHandle(Protocol):
    async def create_session(
        self,
        *,
        session_id: str,
        metadata: dict[str, Json] | None = None,
        config: SessionChoices | None = None,
        extension_config: dict[str, dict[str, Json]] | None = None,
        exist_ok: bool = True,
    ) -> Session: ...

    async def submit_message(
        self,
        *,
        session_id: str,
        content: str,
        event_id: str | None = None,
    ) -> Admission: ...

    async def submit_event(self, event: Event) -> Admission: ...

    async def wait_idle(self, *, session_id: str) -> None: ...

    async def inspect(self, *, session_id: str) -> Session: ...

    async def inspect_state(self, *, session_id: str) -> tuple[Session, tuple[Event, ...]]: ...

    async def inspect_activation(self, *, session_id: str) -> Activation: ...

    async def list_sessions(self) -> tuple[str, ...]: ...

    async def update_session_metadata(
        self,
        session_id: str,
        metadata: dict[str, Json],
        *,
        event_id: str | None = None,
    ) -> Session: ...

    async def summarize_session(self, *, session_id: str) -> SessionSummary: ...

    async def list_session_summaries(
        self,
        *,
        include_archived: bool = True,
        query: str | None = None,
    ) -> tuple[SessionSummary, ...]: ...

    def subscribe_runtime(self, callback: RuntimeSubscriber) -> Callable[[], None]: ...

    async def activate(self, *, session_id: str) -> None: ...


@dataclass(frozen=True, kw_only=True)
class ToolContext:
    session_id: str
    call_id: str
    session_metadata: Mapping[str, Json] = field(default_factory=lambda: MappingProxyType({}))
    session_config: SessionChoices = field(default_factory=SessionChoices)
    cancelled: asyncio.Event = field(default_factory=asyncio.Event)
    runtime: ToolRuntimeHandle | None = None
    _emit: Callable[[EphemeralUpdate], None] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        nonblank(self.session_id, "session identity")
        nonblank(self.call_id, "call identity")
        if not isinstance(self.session_metadata, Mapping):
            raise ValueError("Session metadata must be a JSON object")
        raw_metadata = _thaw_json(self.session_metadata)
        if not isinstance(raw_metadata, dict):
            raise ValueError("Session metadata must be a JSON object")
        finite_json(raw_metadata)
        object.__setattr__(self, "session_metadata", _freeze_json(raw_metadata))
        if not isinstance(self.session_config, SessionChoices):
            raise TypeError("Session configuration must be SessionChoices")
        object.__setattr__(self, "session_config", revalidated(self.session_config))
        if not isinstance(self.cancelled, asyncio.Event):
            raise TypeError("Cancellation signal must be an asyncio.Event")
        if self._emit is not None and not callable(self._emit):
            raise TypeError("Ephemeral emitter must be callable")

    @property
    def is_cancelled(self) -> bool:
        return self.cancelled.is_set()

    def emit_progress(self, text: str | None = None, *, data: Json = None) -> None:
        from duraagent.harness.runtime._contracts import EphemeralUpdate
        from duraagent.harness.runtime._ephemeral import emit_ephemeral

        update = EphemeralUpdate(
            session_id=self.session_id,
            call_id=self.call_id,
            kind="tool_progress",
            text=text,
            data=data,
        )
        if self._emit is not None:
            self._emit(update)
            return
        emit_ephemeral(update)


class ToolHandler[T](Protocol):
    async def __call__(self, arguments: T, context: ToolContext) -> Json: ...


@dataclass(frozen=True, kw_only=True)
class ExtensionSpec:
    id: str
    version: str
    config: dict[str, Json] = field(default_factory=dict)

    def __post_init__(self):
        nonblank(self.id, "extension identity")
        nonblank(self.version, "extension version")
        if not isinstance(self.config, dict):
            raise ValueError("Extension configuration must be a JSON object")
        finite_json(self.config)
        object.__setattr__(self, "config", deepcopy(self.config))


@dataclass(frozen=True, kw_only=True)
class BoundTool[T]:
    definition: ToolDefinition
    arguments_type: type[T]
    handler: ToolHandler[T] | None = None
    prepare: Callable[[T], Awaitable[ToolResultSpec]] | None = None

    def __post_init__(self):
        if not isinstance(self.definition, ToolDefinition) or not isinstance(
            self.arguments_type, type
        ):
            raise TypeError("Tool requires a definition and a typed argument value")
        if self.handler is not None and not callable(self.handler):
            raise TypeError("Tool handler must be callable")
        if self.prepare is not None and not callable(self.prepare):
            raise TypeError("Call start preparation must be callable")


@dataclass(frozen=True, kw_only=True)
class BoundProvider:
    provider_id: str
    provider_type: str
    provider: Provider

    def __post_init__(self):
        nonblank(self.provider_id, "provider identity")
        nonblank(self.provider_type, "provider type")
        if not callable(getattr(self.provider, "models", None)) or not callable(
            getattr(self.provider, "complete", None)
        ):
            raise TypeError("Provider requires callable models and complete operations")


@dataclass(frozen=True, kw_only=True)
class CallContributions:
    interceptors: tuple[Interceptor, ...] = ()
    wrappers: tuple[Wrapper, ...] = ()
    invocation: tuple[InvocationObserver, ...] = ()
    retry_policies: tuple[RetryPolicy, ...] = ()

    def __post_init__(self):
        if any(not callable(wrapper) for wrapper in self.wrappers):
            raise TypeError("Invocation wrappers must be callable")
        if any(not callable(observer) for observer in self.invocation):
            raise TypeError("Invocation observers must be callable")
        if any(not callable(policy) for policy in self.retry_policies):
            raise TypeError("Retry policies must be callable")
        object.__setattr__(self, "retry_policies", tuple(self.retry_policies))


@dataclass(frozen=True, kw_only=True)
class Extension:
    id: str
    version: str
    config: dict[str, Json] = field(default_factory=dict)
    tools: tuple[BoundTool, ...] = ()
    tools_provider: ToolProvider | None = None
    providers: tuple[BoundProvider, ...] = ()
    model_input: tuple[ModelInputProjector, ...] = ()
    model_call: CallContributions = field(default_factory=CallContributions)
    tool_call: CallContributions = field(default_factory=CallContributions)
    run: tuple[Wrapper, ...] = ()
    event_commit: tuple[Wrapper, ...] = ()
    title_generator: TitleGenerator | None = None
    actions: tuple[ExtensionAction, ...] = ()
    start: LifecycleHook | None = None
    stop: LifecycleHook | None = None
    bind_to_session: bool = True

    def __post_init__(self):
        nonblank(self.id, "extension identity")
        nonblank(self.version, "extension version")
        if not isinstance(self.config, dict):
            raise ValueError("Extension configuration must be a JSON object")
        finite_json(self.config)
        if not isinstance(self.model_call, CallContributions) or not isinstance(
            self.tool_call, CallContributions
        ):
            raise TypeError("Call contributions must be declared explicitly")
        if any(not isinstance(tool, BoundTool) for tool in self.tools):
            raise TypeError("Tool contributions must be BoundTool values")
        if self.tools_provider is not None and not callable(self.tools_provider):
            raise TypeError("Tool provider must be callable")
        if any(not callable(projector) for projector in self.model_input):
            raise TypeError("Model input projectors must be callable")
        if any(not callable(wrapper) for wrapper in (*self.run, *self.event_commit)):
            raise TypeError("Run and event wrappers must be callable")
        if self.title_generator is not None and not callable(self.title_generator):
            raise TypeError("Title generator hook must be callable")
        if any(not isinstance(action, ExtensionAction) for action in self.actions):
            raise TypeError("Action contributions must be ExtensionAction values")
        seen_actions: set[str] = set()
        for action in self.actions:
            if action.name in seen_actions:
                raise ValueError(f"Duplicate extension action name: {action.name!r}")
            seen_actions.add(action.name)
        if self.start is not None and not callable(self.start):
            raise TypeError("Extension lifecycle hooks must be callable")
        if self.stop is not None and not callable(self.stop):
            raise TypeError("Extension lifecycle hooks must be callable")
        if any(not isinstance(provider, BoundProvider) for provider in self.providers):
            raise TypeError("Provider contributions must be BoundProvider values")
        if not (
            self.tools
            or self.tools_provider is not None
            or self.providers
            or self.model_input
            or self.model_call.interceptors
            or self.tool_call.interceptors
            or self.model_call.wrappers
            or self.tool_call.wrappers
            or self.model_call.invocation
            or self.tool_call.invocation
            or self.model_call.retry_policies
            or self.tool_call.retry_policies
            or self.run
            or self.event_commit
            or self.title_generator is not None
            or self.actions
            or self.start is not None
            or self.stop is not None
        ):
            raise ValueError("An Extension must contribute a capability")
        if not self.bind_to_session and (
            self.tools
            or self.tools_provider is not None
            or self.providers
            or self.model_call.interceptors
            or self.tool_call.interceptors
        ):
            raise ValueError("Tools, providers and durable interceptors must bind to the Session")
        object.__setattr__(self, "tools", tuple(self.tools))
        object.__setattr__(self, "providers", tuple(self.providers))
        object.__setattr__(self, "model_input", tuple(self.model_input))
        object.__setattr__(self, "actions", tuple(self.actions))
        object.__setattr__(self, "config", deepcopy(self.config))
