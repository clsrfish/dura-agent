"""Persisted Session configuration and identity, plus results of running a Session."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from dura_agent.core.events import SessionId
from dura_agent.core.model import ModelSettings


class AgentSessionConfig(BaseModel):
    """Configuration fixed at Session creation, not replaced by new defaults on restore."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_operations_per_run: int = Field(gt=0)
    system_prompt: str | None = None
    model: ModelSettings | None = None


class AgentSessionRecord(BaseModel):
    """Identify an ongoing interaction by session_id; Profile is configuration, not identity.

    Stores configuration and metadata, not the next action; execution state is
    projected from events.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: SessionId
    created_at: datetime
    updated_at: datetime
    config: AgentSessionConfig
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class RunState(StrEnum):
    BUSY = "busy"
    IDLE = "idle"
    COMPLETED = "completed"
    OPERATION_LIMIT = "operation_limit"
    WAITING = "waiting"
    BLOCKED = "blocked"


class RunOutcome(BaseModel):
    """Result of one run; completion does not prevent a Session from receiving new messages."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    state: RunState
    operations_completed: int
    next_event_index: int


class SessionRunSuccess(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["success"] = "success"
    session_id: str
    outcome: RunOutcome


class SessionRunFailure(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["failure"] = "failure"
    session_id: str
    error_type: str
    error: str


SessionRunResult = Annotated[SessionRunSuccess | SessionRunFailure, Field(discriminator="kind")]
