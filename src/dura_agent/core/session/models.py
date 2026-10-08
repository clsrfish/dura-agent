from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from dura_agent.core.events import AgentId, Event, SessionId


class EventEnvelope(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: SessionId
    agent_id: AgentId
    event_index: int
    recorded_at: datetime
    event: Event


class AgentSessionConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_operations_per_run: int = Field(gt=0)
    system_prompt: str | None = None


class AgentSessionRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: SessionId
    agent_id: AgentId
    created_at: datetime
    updated_at: datetime
    config: AgentSessionConfig
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
