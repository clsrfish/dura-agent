from collections.abc import Awaitable, Callable

from dura_agent.core.events import InputRequestedEvent, ReasoningEvent, ToolCallFinishedEvent
from dura_agent.core.operations import Operation
from dura_agent.core.session import AgentSession

type OperationResult = ReasoningEvent | ToolCallFinishedEvent | InputRequestedEvent
type OperationHandler = Callable[[Operation, AgentSession], Awaitable[OperationResult]]
