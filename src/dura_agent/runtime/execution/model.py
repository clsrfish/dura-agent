from __future__ import annotations

from dura_agent.core.events import ReasoningEvent
from dura_agent.core.ports.model import ModelProvider
from dura_agent.core.session import AgentSession
from dura_agent.core.tools import ToolCatalog
from dura_agent.runtime.model_context import project_model_messages


async def perform_model_reasoning(
    session: AgentSession,
    *,
    provider: ModelProvider,
    tools: ToolCatalog,
) -> ReasoningEvent:
    response = await provider.complete(
        project_model_messages(session),
        tools.definitions(),
    )
    return ReasoningEvent(
        content=response.content,
        tool_calls=response.tool_calls,
        stop_reason=response.stop_reason,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        response_model=response.response_model,
        response_id=response.response_id,
    )
