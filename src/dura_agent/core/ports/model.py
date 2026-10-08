from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from dura_agent.core.events import ToolCall
from dura_agent.core.messages import ModelMessage
from dura_agent.core.tools import ToolDefinition


class ModelResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    stop_reason: str | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    response_model: str | None = None
    response_id: str | None = None


class ModelProvider(Protocol):
    async def complete(
        self,
        messages: Sequence[ModelMessage],
        tools: Sequence[ToolDefinition],
    ) -> ModelResponse: ...
