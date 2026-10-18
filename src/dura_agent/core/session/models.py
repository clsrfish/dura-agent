"""Persisted Session configuration and identity, plus results of running a Session."""

from __future__ import annotations

import json
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from dura_agent.core.model import ModelSettings
from dura_agent.core.tools.contracts import ToolDefinition

type SessionId = str


class AgentSessionConfig(BaseModel):
    """Configuration fixed at Session creation, not replaced by new defaults on restore."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_operations_per_run: int = Field(gt=0)
    system_prompt: str | None = None
    model: ModelSettings | None = None


class InterceptorBinding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    hook: Literal["model_call", "tool_call"]
    id: str
    version: str
    config: dict[str, JsonValue] = Field(default_factory=dict)
    phases: tuple[Literal["before", "after"], ...]


class ExtensionBinding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    version: str
    config: dict[str, JsonValue] = Field(default_factory=dict)
    points: tuple[Literal["tools", "model_call", "tool_call"], ...]


class SessionBinding(BaseModel):
    """Execution requirements, separate from application metadata.

    Equality is the single rule for both worker selection and restoration.
    Observation-only extensions do not constrain durable execution.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    profile_name: str | None = None
    config: AgentSessionConfig | None = None
    tools: tuple[ToolDefinition, ...] = ()
    interceptors: tuple[InterceptorBinding, ...] = ()
    extensions: tuple[ExtensionBinding, ...] = ()

    def canonical_json(self) -> str:
        """Use exact JSON equality for both in-memory checks and indexed storage queries."""
        return json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False
        )

    def matches(self, other: SessionBinding) -> bool:
        return self.canonical_json() == other.canonical_json()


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
    binding: SessionBinding = Field(default_factory=SessionBinding)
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
