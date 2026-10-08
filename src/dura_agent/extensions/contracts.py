from dataclasses import dataclass, field

from dura_agent.core.hooks.event_commit import EventCommitExtensionPoint
from dura_agent.core.hooks.model_call import ModelCallExtensionPoint
from dura_agent.core.hooks.run import RunExtensionPoint
from dura_agent.core.hooks.tool_call import ToolCallExtensionPoint
from dura_agent.core.tools import Tool


@dataclass(frozen=True, slots=True)
class Extension:
    """Assembly-time contributions; the runtime only knows the individual contracts."""

    id: str
    version: str
    tools: tuple[Tool, ...] = ()
    model_call: ModelCallExtensionPoint = field(default_factory=ModelCallExtensionPoint)
    tool_call: ToolCallExtensionPoint = field(default_factory=ToolCallExtensionPoint)
    run: RunExtensionPoint = field(default_factory=RunExtensionPoint)
    event_commit: EventCommitExtensionPoint = field(default_factory=EventCommitExtensionPoint)

    def __post_init__(self) -> None:
        if not self.id or not self.version:
            raise ValueError("extension id and version must not be empty")
        if not any(
            (
                self.tools,
                self.event_commit.observers,
                self.model_call.interceptors,
                self.model_call.observers,
                self.model_call.control_wrappers,
                self.tool_call.observers,
                self.tool_call.interceptors,
                self.tool_call.control_wrappers,
                self.run.observers,
            )
        ):
            raise ValueError("extension must contribute to at least one extension point")
