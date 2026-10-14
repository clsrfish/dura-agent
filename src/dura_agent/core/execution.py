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

from dura_agent.core.events import (
    ExtensionArtifact,
    ExtensionArtifactRecordedEvent,
    InputRequestedEvent,
    ReasoningEvent,
    SessionId,
    ToolCallFinishedEvent,
)
from dura_agent.core.interaction import InputRequest, InputResponse
from dura_agent.core.model import ModelRequest, ModelSettings
from dura_agent.core.operations import Operation
from dura_agent.core.session import AgentSession
from dura_agent.core.session.models import RunOutcome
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
    request: InputRequest


InterceptorDecision = Annotated[Continue | Reject | Suspend, Field(discriminator="kind")]


type InterceptionPhase = Literal["before", "after"]


@dataclass(frozen=True)
class InterceptorContext:
    """Read-only policy view; nested operations, requests and results must not be mutated.

    result is available only after execution. artifacts contains committed history,
    excluding other interceptors' uncommitted output. responded_at is the persisted
    receipt time, so recovery does not re-evaluate deadlines against the current time.
    """

    session_id: str
    operation: Operation
    phase: InterceptionPhase = "before"
    result: ReasoningEvent | ToolCallFinishedEvent | None = None
    source_event_index: int | None = None
    response: InputResponse | None = None
    request: InputRequest | None = None
    responded_at: datetime | None = None
    tool_calls_completed: int = 0
    model_request: ModelRequest | None = None
    artifacts: tuple[ExtensionArtifactRecordedEvent, ...] = ()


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


@dataclass(frozen=True, slots=True)
class CallContext:
    """Local wrapper context; observers do not receive this mutable Session reference."""

    operation: Operation
    session: AgentSession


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


type ToolCallResult = ToolCallFinishedEvent | InputRequestedEvent


type ToolCallHandler = PipelineHandler[CallContext, ToolCallResult]


type ToolCallWrapper = PipelineWrapper[CallContext, ToolCallResult]


type ToolCallObserver = LifecycleObserver[CallObservationContext, ToolCallResult]


@dataclass(frozen=True, slots=True)
class RunContext:
    run_id: str
    session_id: SessionId
    agent_name: str | None = None


type RunObserver = LifecycleObserver[RunContext, RunOutcome]


class EventObserver(Protocol):
    async def __call__(self, envelope: EventEnvelope) -> None: ...


type OperationResult = ReasoningEvent | ToolCallFinishedEvent | InputRequestedEvent


type OperationHandler = Callable[[Operation, AgentSession], Awaitable[OperationResult]]
