from __future__ import annotations

from datetime import datetime
from typing import Protocol

from duraagent.harness.domain import SessionCreated, ToolReceipt
from duraagent.harness.domain._records import CallRequest, Fact
from duraagent.harness.domain._validation import Json

from ._contracts import (
    Admission,
    HistoryEntry,
    Report,
    SessionSnapshot,
    StagedResult,
    ToolExecution,
)


class RuntimeStore(Protocol):
    def now(self) -> datetime: ...

    async def initialize(self) -> None: ...

    async def create_session(self, *, fact: SessionCreated) -> bool:
        """Atomically persist creation and return True, or return False without
        changing an existing Session.
        """
        ...

    async def read_history(self, *, session_id: str) -> tuple[HistoryEntry, ...]: ...

    async def read_snapshot(self, *, session_id: str) -> SessionSnapshot:
        """Read history and pending inputs from one consistent, read-only snapshot."""
        ...

    async def enqueue(self, *, session_id: str, item: Fact | ToolReceipt) -> Admission:
        """Admit input atomically against history and earlier queued inputs.

        State-incompatible Answers raise AnswerRejectedError without changing the inbox.
        Existing input identities return their original admission.
        """
        ...

    async def pending_inputs(self, *, session_id: str) -> tuple[Fact, ...]: ...

    async def read_response(self, *, session_id: str, assignment_id: str) -> ToolReceipt | None: ...

    async def acquire_run(self, *, session_id: str, owner: str, lease_seconds: float) -> bool: ...

    async def release_run(self, *, session_id: str, owner: str) -> None: ...

    async def stage_result(
        self, *, session_id: str, owner: str, lease_seconds: float, response: Report
    ) -> StagedResult: ...

    async def pending_result(
        self, *, session_id: str, call_id: str, owner: str, lease_seconds: float
    ) -> Report | None: ...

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
        facts: tuple[Fact, ...],
        consume_result: str | None = None,
    ) -> None: ...


class ToolExecutions(Protocol):
    async def read_tool_call(self, *, session_id: str, call_id: str) -> ToolExecution | None: ...

    async def claim_tool_call(
        self, *, session_id: str, request: CallRequest, owner: str
    ) -> ToolExecution: ...

    async def complete_tool_call(
        self,
        *,
        session_id: str,
        request: CallRequest,
        owner: str,
        outcome: str,
        result: Json,
    ) -> ToolExecution: ...
