"""Persistence contracts for session history, inbox, leases and tool execution records."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel, ConfigDict, JsonValue

from dura_agent.core.events import (
    Event,
    InputReceivedEvent,
    SessionId,
    UserMessageEvent,
)
from dura_agent.core.operations import Operation
from dura_agent.core.tools.contracts import ToolOutcome

if TYPE_CHECKING:
    from dura_agent.core.session.models import AgentSessionConfig, AgentSessionRecord


class EventEnvelope(BaseModel):
    """Technical log metadata without duplicating event identity.

    event_index is contiguous within the event's session_id. recorded_at is the
    storage timestamp, not a replacement for business timestamps such as reply receipt.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_index: int
    recorded_at: datetime
    event: Event


class EnqueueResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    event: UserMessageEvent | InputReceivedEvent
    created: bool


class RunLeaseLostError(RuntimeError):
    pass


class RuntimeStore(Protocol):
    """Atomic storage boundary for Sessions, history, inbox and leases, not per-table repositories.

    Runtime decides when to acquire, renew and release leases. Store validates them
    in the same transaction as writes and inbox promotion. Separate checks and writes
    would let expired workers commit between them, so leases belong to this contract.
    Store neither schedules work nor executes models or tools.
    """

    async def initialize(self) -> None: ...

    async def acquire_run(
        self,
        *,
        session_id: SessionId,
        owner: str,
        lease_seconds: int,
    ) -> bool: ...

    async def release_run(
        self,
        *,
        session_id: SessionId,
        owner: str,
    ) -> None: ...

    async def renew_run(
        self,
        *,
        session_id: SessionId,
        owner: str,
        lease_seconds: int,
    ) -> bool: ...

    async def create_session(
        self,
        *,
        session_id: SessionId,
        config: AgentSessionConfig,
        metadata: dict[str, JsonValue],
    ) -> AgentSessionRecord: ...

    async def read_session(
        self,
        *,
        session_id: SessionId,
    ) -> AgentSessionRecord | None: ...

    async def enqueue(
        self,
        *,
        session_id: SessionId,
        event: UserMessageEvent | InputReceivedEvent,
    ) -> EnqueueResult:
        """Accept replies atomically against live input state.

        Reject events whose identity differs from the target stream; never assign it here.
        Resolve operation/causal IDs from the stored request and stamp receipt at acceptance.
        Identical previously accepted replies remain idempotent after expiration/consumption.
        """
        ...

    async def promote_next(
        self,
        *,
        session_id: SessionId,
        owner: str,
        lease_seconds: int,
        request_id: str | None = None,
    ) -> EventEnvelope | None:
        """Promote input, or atomically expire an unanswered request when request_id is set.

        An already accepted reply wins over expiry. With no request_id, promote a user message.
        """
        ...

    async def ready_sessions(
        self, *, limit: int = 100, bindings: dict[str, JsonValue] | None = None
    ) -> list[SessionId]: ...

    async def read_response(
        self, *, session_id: SessionId, request_id: str
    ) -> InputReceivedEvent | None: ...

    async def append(
        self,
        *,
        session_id: SessionId,
        owner: str,
        lease_seconds: int,
        expected_next_index: int,
        events: Sequence[Event],
    ) -> list[EventEnvelope]:
        """Commit all facts atomically, checking ownership, lease and expected index.

        Event identity must not be rewritten, and partial batches must not be persisted.
        """
        ...

    async def read_history(
        self,
        *,
        session_id: SessionId,
        index: int = 0,
    ) -> list[EventEnvelope]: ...


class ToolExecutionClaim(BaseModel):
    """claimed permits execution, completed reuses a result, uncertain means effects may exist."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    state: Literal["claimed", "completed", "uncertain"]
    outcome: ToolOutcome | None = None
    result: JsonValue = None


class ToolExecutionStore(Protocol):
    """Record side-effect tool claims and results to narrow crash ambiguity before event commit.

    Claims and result writes also validate leases. The ledger cannot guarantee
    exactly-once external execution; uncertain outcomes require reconciliation,
    not blind retries. Tools that only create human input requests bypass this ledger.
    """

    async def claim_tool_call(
        self,
        *,
        session_id: SessionId,
        operation: Operation,
        owner: str,
    ) -> ToolExecutionClaim: ...

    async def complete_tool_call(
        self,
        *,
        session_id: SessionId,
        tool_call_id: str,
        outcome: ToolOutcome,
        result: JsonValue,
        owner: str,
    ) -> ToolExecutionClaim: ...
