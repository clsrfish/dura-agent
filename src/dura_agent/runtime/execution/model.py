from __future__ import annotations

from dura_agent.core.events import ReasoningEvent
from dura_agent.core.model import ModelProvider, ModelRequest
from dura_agent.core.session.models import SessionId


async def perform_model_reasoning(
    request: ModelRequest,
    *,
    provider: ModelProvider,
    session_id: SessionId,
) -> ReasoningEvent:
    request = request.model_copy(deep=True)
    response = await provider.complete(request)
    return ReasoningEvent(
        session_id=session_id,
        content=response.content,
        tool_calls=response.tool_calls,
        stop_reason=response.stop_reason,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        response_model=response.response_model,
        response_id=response.response_id,
    )
