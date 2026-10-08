from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class RunState(StrEnum):
    BUSY = "busy"
    IDLE = "idle"
    COMPLETED = "completed"
    OPERATION_LIMIT = "operation_limit"
    WAITING = "waiting"
    BLOCKED = "blocked"


class RunOutcome(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    state: RunState
    operations_completed: int
    next_event_index: int


class SessionRunSuccess(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["success"] = "success"
    session_id: str
    agent_id: str
    outcome: RunOutcome


class SessionRunFailure(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["failure"] = "failure"
    session_id: str
    agent_id: str
    error_type: str
    error: str


SessionRunResult = Annotated[SessionRunSuccess | SessionRunFailure, Field(discriminator="kind")]
