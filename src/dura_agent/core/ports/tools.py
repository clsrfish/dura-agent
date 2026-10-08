from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, JsonValue

from dura_agent.core.events import AgentId, SessionId, ToolOutcome
from dura_agent.core.operations import Operation


class ToolExecutionClaim(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    state: Literal["claimed", "completed", "uncertain"]
    outcome: ToolOutcome | None = None
    result: JsonValue = None


class ToolExecutionStore(Protocol):
    async def claim_tool_call(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        operation: Operation,
        owner: str,
    ) -> ToolExecutionClaim: ...

    async def complete_tool_call(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        tool_call_id: str,
        outcome: ToolOutcome,
        result: JsonValue,
        owner: str,
    ) -> ToolExecutionClaim: ...
