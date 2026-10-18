"""Three extension mechanisms with distinct guarantees, not interchangeable hooks.

Runtime persists Interceptor decisions so waiting and recovery survive process restarts.
PipelineWrapper wraps a process-local call; Observer reports facts without deciding
whether business execution continues.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from dura_agent.core.approval import ApprovalRequest, ApprovalResponse
from dura_agent.core.events import (
    ExtensionArtifact,
    ExtensionArtifactRecordedEvent,
    ReasoningEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
)
from dura_agent.core.model import ModelRequest, ModelSettings
from dura_agent.core.operations import Operation
from dura_agent.core.session.models import InterceptorBinding, RunOutcome, SessionId
from dura_agent.core.storage import EventEnvelope

type PipelineHandler[ContextT, ResultT] = Callable[[ContextT], Awaitable[ResultT]]


type PipelineWrapper[ContextT, ResultT] = Callable[
    [ContextT, PipelineHandler[ContextT, ResultT]],
    Awaitable[ResultT],
]


type StartedObserver[ContextT] = Callable[[ContextT], Awaitable[None]]


type CompletedObserver[ContextT, ResultT] = Callable[
    [ContextT, ResultT],
    Awaitable[None],
]


type FailedObserver[ContextT] = Callable[
    [ContextT, Exception],
    Awaitable[None],
]


@dataclass(frozen=True, slots=True)
class LifecycleObserver[ContextT, ResultT]:
    started: StartedObserver[ContextT] | None = None
    completed: CompletedObserver[ContextT, ResultT] | None = None
    failed: FailedObserver[ContextT] | None = None
    cancelled: StartedObserver[ContextT] | None = None


def compose_pipeline[ContextT, ResultT](
    terminal: PipelineHandler[ContextT, ResultT],
    wrappers: Sequence[PipelineWrapper[ContextT, ResultT]],
) -> PipelineHandler[ContextT, ResultT]:
    """Wrap a local call with the first wrapper outermost; no durable suspension."""
    handler = terminal
    for wrapper in reversed(wrappers):
        handler = _bind_wrapper(wrapper, handler)
    return handler


def _bind_wrapper[ContextT, ResultT](
    wrapper: PipelineWrapper[ContextT, ResultT],
    call_next: PipelineHandler[ContextT, ResultT],
) -> PipelineHandler[ContextT, ResultT]:
    async def wrapped(context: ContextT) -> ResultT:
        return await wrapper(context, call_next)

    return wrapped


class _Decision(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    artifacts: tuple[ExtensionArtifact, ...] = ()


class Continue(_Decision):
    kind: Literal["continue"] = "continue"


class Reject(_Decision):
    kind: Literal["reject"] = "reject"
    reason: str


class Suspend(_Decision):
    """Ask Runtime to persist a wait and yield, not keep a coroutine awaiting a human."""

    kind: Literal["suspend"] = "suspend"
    request: ApprovalRequest


InterceptorDecision = Annotated[Continue | Reject | Suspend, Field(discriminator="kind")]


type InterceptionPhase = Literal["before", "after"]


@dataclass(frozen=True, kw_only=True)
class _InterceptionContext:
    """Read-only policy view; nested operations, requests and results must not be mutated.

    result is available only after execution. artifacts contains committed history,
    excluding other interceptors' uncommitted output. responded_at is the persisted
    receipt time, so recovery does not re-evaluate deadlines against the current time.
    """

    session_id: str
    operation: Operation
    source_event_index: int | None = None
    tool_calls_completed: int = 0
    model_request: ModelRequest | None = None
    artifacts: tuple[ExtensionArtifactRecordedEvent, ...] = ()


@dataclass(frozen=True, kw_only=True)
class BeforeInterception(_InterceptionContext):
    phase: Literal["before"] = "before"
    request: ApprovalRequest | None = None
    response: ApprovalResponse | None = None
    responded_at: datetime | None = None

    def __post_init__(self) -> None:
        if self.phase != "before":
            raise ValueError("before context requires the before phase")
        if self.response is None:
            if self.responded_at is not None:
                raise ValueError("receipt time requires a response")
        elif (
            self.request is None
            or self.responded_at is None
            or self.response.request_id != self.request.request_id
        ):
            raise ValueError("response requires its matching request and persisted receipt time")


@dataclass(frozen=True, kw_only=True)
class AfterInterception(_InterceptionContext):
    result: ReasoningEvent | ToolCallFinishedEvent
    phase: Literal["after"] = "after"

    def __post_init__(self) -> None:
        if self.phase != "after" or not isinstance(
            self.result, ReasoningEvent | ToolCallFinishedEvent
        ):
            raise ValueError("after context requires an executed result")


type InterceptorContext = BeforeInterception | AfterInterception


class Interceptor(Protocol):
    """Handle before checks and after settlement through one interface; Runtime persists them.

    Only before may Reject or Suspend. After may only Continue with artifacts;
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


def bind_interceptors(
    model_call: Sequence[Interceptor], tool_call: Sequence[Interceptor]
) -> tuple[InterceptorBinding, ...]:
    bindings: list[InterceptorBinding] = []
    for hook, interceptors in (("model_call", model_call), ("tool_call", tool_call)):
        if len({item.id for item in interceptors}) != len(interceptors):
            raise ValueError(f"interceptor ids must be unique within {hook}")
        for item in interceptors:
            if (
                not item.phases
                or len(set(item.phases)) != len(item.phases)
                or any(phase not in ("before", "after") for phase in item.phases)
            ):
                raise ValueError("interceptor phases must be unique before/after values")
            bindings.append(
                InterceptorBinding(
                    hook="model_call" if hook == "model_call" else "tool_call",
                    id=item.id,
                    version=item.version,
                    config=item.binding,
                    phases=item.phases,
                )
            )
    return tuple(bindings)


@dataclass(frozen=True, slots=True)
class CallContext:
    """Detached invocation data; wrappers never receive the Session or lease capability."""

    operation: Operation
    session_id: SessionId
    model_request: ModelRequest | None = None


@dataclass(frozen=True, slots=True)
class OperationContext:
    """Runtime-owned invocation input, rebuilt for each attempt without storing a snapshot."""

    call: CallContext
    run_id: str
    event_id: str
    attempt_id: str
    agent_name: str | None = None

    def __post_init__(self) -> None:
        operation = self.call.operation
        if (operation.kind == "model") != (self.call.model_request is not None):
            raise ValueError("only model operations require a prepared model request")


@dataclass(frozen=True, slots=True)
class CallObservationContext:
    """Detached call facts without a mutable Session, isolating logging and telemetry."""

    operation: Operation
    session_id: SessionId
    run_id: str | None = None
    agent_name: str | None = None
    event_id: str | None = None
    attempt_id: str | None = None
    model: ModelSettings | None = None


type ModelCallHandler = PipelineHandler[CallContext, ReasoningEvent]


type ModelCallWrapper = PipelineWrapper[CallContext, ReasoningEvent]


type ModelCallObserver = LifecycleObserver[CallObservationContext, ReasoningEvent]


type ToolCallHandler = PipelineHandler[CallContext, ToolCallFinishedEvent]


type ToolCallWrapper = PipelineWrapper[CallContext, ToolCallFinishedEvent]


type ToolCallObserver = LifecycleObserver[CallObservationContext, ToolCallFinishedEvent]


@dataclass(frozen=True, slots=True)
class RunContext:
    run_id: str
    session_id: SessionId
    agent_name: str | None = None
    start_event_index: int = 0


type RunObserver = LifecycleObserver[RunContext, RunOutcome]


class EventObserver(Protocol):
    async def __call__(self, envelope: EventEnvelope) -> None: ...


type OperationResult = ReasoningEvent | ToolCallFinishedEvent | ToolCallDispatchedEvent


type ToolCallConsumer = Callable[
    [ToolCallDispatchedEvent, OperationContext], Awaitable[ToolCallFinishedEvent | None]
]


@dataclass(frozen=True, slots=True)
class OperationHandler:
    """Execution-layer wiring; consumers receive only already-committed tool calls."""

    execute: Callable[[OperationContext], Awaitable[ReasoningEvent | ToolCallDispatchedEvent]]
    consume_tool_call: ToolCallConsumer | None = None
    unhandled_tools: tuple[str, ...] = ()

    async def __call__(
        self,
        context: OperationContext,
    ) -> ReasoningEvent | ToolCallDispatchedEvent:
        return await self.execute(context)
