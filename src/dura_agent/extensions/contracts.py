from dataclasses import dataclass, field

from pydantic import JsonValue

from dura_agent.core.events import ReasoningEvent, ToolCallFinishedEvent
from dura_agent.core.execution import (
    CallContext,
    CallObservationContext,
    EventObserver,
    Interceptor,
    LifecycleObserver,
    PipelineWrapper,
    RunObserver,
)
from dura_agent.core.tools import BoundTool


@dataclass(frozen=True, slots=True)
class CallContributions[ResultT]:
    interceptors: tuple[Interceptor, ...] = ()
    observers: tuple[LifecycleObserver[CallObservationContext, ResultT], ...] = ()
    control_wrappers: tuple[PipelineWrapper[CallContext, ResultT], ...] = ()


@dataclass(frozen=True, slots=True)
class Extension:
    """Assembly-time contributions; the runtime only knows the individual contracts."""

    id: str
    version: str
    config: dict[str, JsonValue] = field(default_factory=dict)
    tools: tuple[BoundTool, ...] = ()
    model_call: CallContributions[ReasoningEvent] = field(default_factory=CallContributions)
    tool_call: CallContributions[ToolCallFinishedEvent] = field(default_factory=CallContributions)
    run: tuple[RunObserver, ...] = ()
    event_commit: tuple[EventObserver, ...] = ()

    def __post_init__(self) -> None:
        if not self.id or not self.version:
            raise ValueError("extension id and version must not be empty")
        if any(not callable(observer) for observer in self.event_commit):
            raise TypeError("event observers must be callable")
        if not any(
            (
                self.tools,
                self.event_commit,
                self.model_call.interceptors,
                self.model_call.observers,
                self.model_call.control_wrappers,
                self.tool_call.observers,
                self.tool_call.interceptors,
                self.tool_call.control_wrappers,
                self.run,
            )
        ):
            raise ValueError("extension must provide at least one contribution")
