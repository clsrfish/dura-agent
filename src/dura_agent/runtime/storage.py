"""Application persistence ports for event logs, inboxes, leases and execution records."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from dura_agent.core.session.events import (
    CallResultEvent,
    Event,
    ExtensionEvent,
    SessionStartedEvent,
    ToolCallFinishedEvent,
    ToolCallRequestedEvent,
    UserMessageEvent,
)
from dura_agent.core.session.models import SessionBinding, SessionId
from dura_agent.core.tools.contracts import ToolOutcome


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

    event: UserMessageEvent | ToolCallFinishedEvent | ExtensionEvent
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
        event: SessionStartedEvent,
    ) -> EventEnvelope:
        """Atomically persist creation and its projections; return the stored creation fact.

        Repeated creation with identical configuration returns the original event.
        """
        ...

    async def read_session_start(
        self,
        *,
        session_id: SessionId,
    ) -> SessionStartedEvent | None:
        """Read the authoritative creation fact, checking any internal query projection."""
        ...

    async def enqueue(
        self,
        *,
        session_id: SessionId,
        event: UserMessageEvent | ToolCallFinishedEvent | ExtensionEvent,
    ) -> EnqueueResult:
        """Accept replies atomically against live input state.

        Reject events whose identity differs from the target stream; never assign it here.
        Validate the call identity, derive causal IDs from the stored request and stamp receipt.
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
        """Promote a message or extension reply. Call results finish through append()."""
        ...

    async def ready_sessions(
        self,
        *,
        limit: int = 100,
        binding: SessionBinding | None = None,
        unhandled_tools: tuple[str, ...] | None = None,
    ) -> list[SessionId]:
        """Find ready work; consumer exclusions are transient process wiring.

        None polls only messages, receipts and expirations. A tuple also discovers
        unconsumed calls, except tools this process delegates to another consumer.
        """
        ...

    async def read_response(
        self, *, session_id: SessionId, request_id: str
    ) -> ToolCallFinishedEvent | None: ...

    async def pending_result(
        self,
        *,
        session_id: SessionId,
        operation_id: str,
        owner: str,
        lease_seconds: int,
    ) -> CallResultEvent | None:
        """Read a staged result, atomically staging tool expiry if no reply arrived first."""
        ...

    async def stage_result(
        self,
        *,
        session_id: SessionId,
        owner: str,
        lease_seconds: int,
        event: CallResultEvent,
    ) -> CallResultEvent:
        """Validate and save a call's candidate under its lease, without committing Finished.

        Kind, identity, prerequisites and receipt constraints must match the active call.
        Unknown tool receipts and truncated model output may be staged for confirmation.
        """
        ...

    async def append(
        self,
        *,
        session_id: SessionId,
        owner: str,
        lease_seconds: int,
        expected_next_index: int,
        events: Sequence[Event],
        consume_result: str | None = None,
    ) -> list[EventEnvelope]:
        """Commit all facts atomically, checking ownership, lease and expected index.

        consume_result acknowledges a staged result in this same transaction. The batch
        must contain its final call result. No partial facts or acknowledgement may persist.
        """
        ...

    async def read_history(
        self,
        *,
        session_id: SessionId,
        index: int = 0,
    ) -> list[EventEnvelope]: ...


class ToolCallClaimed(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    state: Literal["claimed"] = "claimed"


class ToolCallUncertain(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    state: Literal["uncertain"] = "uncertain"


class ToolCallCompleted(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    state: Literal["completed"] = "completed"
    outcome: ToolOutcome
    result: JsonValue


ToolExecutionClaim = Annotated[
    ToolCallClaimed | ToolCallUncertain | ToolCallCompleted, Field(discriminator="state")
]


class ToolExecutionStore(Protocol):
    """Record side-effect tool claims and results to narrow crash ambiguity before event commit.

    Claims and result writes also validate leases. The ledger cannot guarantee
    exactly-once external execution; uncertain outcomes require reconciliation,
    not blind retries. A function handler claims this ledger when consuming a committed call;
    other consumers own their execution deduplication at the same event boundary.
    """

    async def claim_tool_call(
        self,
        *,
        session_id: SessionId,
        operation: ToolCallRequestedEvent,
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
    ) -> ToolCallCompleted: ...
