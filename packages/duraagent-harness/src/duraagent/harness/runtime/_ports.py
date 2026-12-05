from __future__ import annotations

from datetime import datetime
from typing import Protocol

from duraagent.harness.domain import SessionRepository
from duraagent.harness.domain._validation import Json
from duraagent.harness.domain.events import (
    CallRequestEvent,
    Event,
    SessionBindingUpdatedEvent,
    SessionConfigUpdatedEvent,
    SessionMetadataUpdatedEvent,
)
from duraagent.harness.domain.value_objects import ContentBlock

from ._contracts import (
    Admission,
    ForkResult,
    Report,
    ResponseAdmission,
    SessionSnapshot,
    StagedResult,
    ToolExecution,
    TurnState,
)


class RuntimeStore(SessionRepository, Protocol):
    def now(self) -> datetime: ...

    async def initialize(self) -> None: ...

    async def list_sessions(self) -> tuple[str, ...]:
        """Read all persisted IDs in ascending lexical order, without replay or activation."""
        ...

    async def read_snapshot(self, *, session_id: str) -> SessionSnapshot:
        """Read history and pending inputs from one consistent, read-only snapshot."""
        ...

    async def read_snapshots(self) -> dict[str, SessionSnapshot]:
        """Read all persisted Sessions' snapshots in ascending ID order from one transaction."""
        ...

    async def update_metadata(self, *, session_id: str, event: SessionMetadataUpdatedEvent) -> bool:
        """Append a SessionMetadataUpdatedEvent atomically; return False on idempotent replay."""
        ...

    async def update_config(self, *, session_id: str, event: SessionConfigUpdatedEvent) -> bool:
        """Append a SessionConfigUpdatedEvent atomically; return False on idempotent replay."""
        ...

    async def update_binding(self, *, session_id: str, event: SessionBindingUpdatedEvent) -> bool:
        """Append a SessionBindingUpdatedEvent atomically; return False on idempotent replay."""
        ...

    async def fork_session(
        self,
        *,
        source_session_id: str,
        target_session_id: str | None = None,
        up_to_sequence: int | None = None,
        metadata: dict[str, Json] | None = None,
        request_id: str | None = None,
    ) -> ForkResult:
        """Atomically fork prefix history into a new Session, idempotent by request_id."""
        ...

    async def enqueue(self, *, session_id: str, item: Event) -> Admission:
        """Admit to this Session's Agent Inbox, atomically with history and readiness."""
        ...

    async def update_pending_input(
        self,
        *,
        session_id: str,
        event_id: str,
        content: str,
        content_blocks: tuple[ContentBlock, ...] | None = None,
    ) -> Event:
        """Update an unconsumed UserInputEvent in this Session's Agent Inbox."""
        ...

    async def delete_pending_input(self, *, session_id: str, event_id: str) -> Event:
        """Delete an unconsumed UserInputEvent from this Session's Agent Inbox."""
        ...

    async def pending_sessions(self) -> tuple[str, ...]: ...

    async def read_turn(self, *, session_id: str) -> TurnState | None: ...

    async def begin_turn(self, *, session_id: str, owner: str) -> TurnState: ...

    async def begin_operation(
        self, *, session_id: str, owner: str, call_id: str, expected_next_index: int
    ) -> None:
        """Reserve or recheck an advancement against its decision's committed version."""
        ...

    async def finish_operation(self, *, session_id: str, owner: str, call_id: str) -> None: ...

    async def mark_idle(self, *, session_id: str, owner: str) -> None: ...

    async def pending_inputs(self, *, session_id: str) -> tuple[Event, ...]:
        """Read this Session's unacknowledged Agent Inbox inputs in admission order."""
        ...

    async def admit_response(
        self, *, session_id: str, response: Report, response_id: str | None = None
    ) -> ResponseAdmission: ...

    async def read_response(self, *, session_id: str, call_id: str) -> Report | None: ...

    async def acquire_run(self, *, session_id: str, owner: str, lease_seconds: float) -> bool: ...

    async def release_run(self, *, session_id: str, owner: str) -> None: ...

    async def stage_result(
        self, *, session_id: str, owner: str, lease_seconds: float, response: Report
    ) -> StagedResult: ...

    async def staged_result(
        self, *, session_id: str, call_id: str, owner: str, lease_seconds: float
    ) -> StagedResult | None: ...

    async def append(
        self,
        *,
        session_id: str,
        owner: str,
        lease_seconds: float,
        expected_next_index: int,
        events: tuple[Event, ...],
        consume_result: str | None = None,
        consume_inputs: tuple[str, ...] = (),
    ) -> None: ...


class ToolExecutions(Protocol):
    async def read_tool_call(self, *, session_id: str, call_id: str) -> ToolExecution | None: ...

    async def claim_tool_call(
        self, *, session_id: str, request: CallRequestEvent, owner: str
    ) -> ToolExecution: ...

    async def complete_tool_call(
        self,
        *,
        session_id: str,
        request: CallRequestEvent,
        owner: str,
        outcome: str,
        result: Json,
    ) -> ToolExecution: ...
