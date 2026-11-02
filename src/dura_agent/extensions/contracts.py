from dataclasses import dataclass, field

from pydantic import JsonValue

from dura_agent.core.execution import Interceptor
from dura_agent.core.session.events import ModelCallFinishedEvent, ToolCallFinishedEvent
from dura_agent.runtime.contracts import CallContext, RunContext
from dura_agent.runtime.pipeline import PipelineWrapper
from dura_agent.runtime.storage import EventEnvelope
from dura_agent.runtime.tools import BoundTool


@dataclass(frozen=True, slots=True)
class CallContributions[ResultT]:
    interceptors: tuple[Interceptor, ...] = ()
    wrappers: tuple[PipelineWrapper[CallContext, ResultT], ...] = ()

    def __post_init__(self) -> None:
        if any(not callable(wrapper) for wrapper in self.wrappers):
            raise TypeError("call wrappers must be callable")


@dataclass(frozen=True, slots=True)
class Extension:
    """Assembly-time contributions; the runtime only knows the individual contracts."""

    id: str
    version: str
    config: dict[str, JsonValue] = field(default_factory=dict)
    bind_to_session: bool = True
    tools: tuple[BoundTool, ...] = ()
    model_call: CallContributions[ModelCallFinishedEvent] = field(default_factory=CallContributions)
    tool_call: CallContributions[ToolCallFinishedEvent] = field(default_factory=CallContributions)
    run: tuple[PipelineWrapper[RunContext, None], ...] = ()
    event_commit: tuple[PipelineWrapper[EventEnvelope, None], ...] = ()

    def __post_init__(self) -> None:
        if not self.id or not self.version:
            raise ValueError("extension id and version must not be empty")
        if any(not callable(wrapper) for wrapper in (*self.run, *self.event_commit)):
            raise TypeError("run and event wrappers must be callable")
        if not self.bind_to_session and (
            self.tools or self.model_call.interceptors or self.tool_call.interceptors
        ):
            raise ValueError("tools and durable interceptors must bind to the Session")
        if not any(
            (
                self.tools,
                self.event_commit,
                self.model_call.interceptors,
                self.model_call.wrappers,
                self.tool_call.interceptors,
                self.tool_call.wrappers,
                self.run,
            )
        ):
            raise ValueError("extension must provide at least one contribution")
