from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from duraagent.harness.codec import _decode, _encode, decode_event, encode_event
from duraagent.harness.domain import (
    AnswerEvent,
    ModelResultEvent,
    OutcomeUnresolvedEvent,
    PrerequisitesRequiredEvent,
    Session,
    SessionCreatedEvent,
    ToolAssignmentEvent,
    ToolCallRequestEvent,
    ToolReceipt,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.domain._validation import (
    Json,
    aware_time,
    finite_json,
    json_equal,
    nonblank,
    revalidated,
)
from duraagent.harness.domain.events import CallRequestEvent, Event, FinalResultEvent, new_id
from duraagent.harness.domain.repositories import HistoryEntry
from duraagent.harness.runtime._contracts import (
    Admission,
    AnswerRejectedError,
    ModelResponse,
    ReceiptPendingError,
    Report,
    RunLeaseLostError,
    SessionSnapshot,
    StagedResult,
    ToolExecution,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    owner TEXT,
    lease_until REAL
);
CREATE TABLE IF NOT EXISTS history (
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    position INTEGER NOT NULL,
    event_id TEXT NOT NULL,
    data TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (session_id, event_id),
    UNIQUE (session_id, position)
);
CREATE TABLE IF NOT EXISTS inbox (
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    kind TEXT NOT NULL,
    identity TEXT NOT NULL,
    position INTEGER NOT NULL,
    data TEXT NOT NULL,
    consumed INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (session_id, kind, identity),
    UNIQUE (session_id, position)
);
CREATE TABLE IF NOT EXISTS results (
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    call_id TEXT NOT NULL,
    result_id TEXT NOT NULL UNIQUE,
    data TEXT NOT NULL,
    PRIMARY KEY (session_id, call_id)
);
CREATE TABLE IF NOT EXISTS executions (
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    call_id TEXT NOT NULL,
    owner TEXT NOT NULL,
    state TEXT NOT NULL,
    start_index INTEGER NOT NULL,
    outcome TEXT,
    result TEXT,
    received_at TEXT,
    PRIMARY KEY (session_id, call_id)
);
"""


def _dump(value: object) -> str:
    return json.dumps(_encode(value), allow_nan=False)


def _load(data: str) -> object:
    return _decode(json.loads(data))


class SqliteStore:
    def __init__(self, *, location: Path, now: Callable[[], datetime]):
        self.path = Path(location) / "sessions.sqlite3"
        self._now = now

    def now(self) -> datetime:
        value = self._now()
        aware_time(value)
        if value is None:
            raise ValueError("The storage clock must return a timestamp")
        return value

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, isolation_level=None, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    async def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(_SCHEMA)

    @staticmethod
    def _history(connection: sqlite3.Connection, session_id: str) -> tuple[HistoryEntry, ...]:
        rows = connection.execute(
            "SELECT position, data, recorded_at FROM history WHERE session_id=? ORDER BY position",
            (session_id,),
        )
        return tuple(
            HistoryEntry(
                index=row["position"],
                event=decode_event(row["data"]),
                recorded_at=datetime.fromisoformat(row["recorded_at"]),
            )
            for row in rows
        )

    def _session(self, connection: sqlite3.Connection, session_id: str) -> Session:
        history = self._history(connection, session_id)
        if not history:
            raise LookupError(f"Unknown Session: {session_id}")
        return Session.replay(entry.event for entry in history)

    def _fence(
        self,
        connection: sqlite3.Connection,
        session_id: str,
        owner: str,
        lease_seconds: float | None = None,
    ) -> None:
        row = connection.execute(
            "SELECT owner, lease_until FROM sessions WHERE session_id=?", (session_id,)
        ).fetchone()
        instant = self.now().timestamp()
        if (
            row is None
            or row["owner"] != owner
            or row["lease_until"] is None
            or row["lease_until"] <= instant
        ):
            raise RunLeaseLostError("Execution lease is absent, expired, or owned by another run")
        if lease_seconds is not None:
            if lease_seconds <= 0:
                raise ValueError("Lease duration must be positive")
            connection.execute(
                "UPDATE sessions SET lease_until=? WHERE session_id=?",
                (instant + lease_seconds, session_id),
            )

    async def create_session(self, *, event: SessionCreatedEvent) -> bool:
        session = Session.replay((event,))
        with self._transaction() as connection:
            if connection.execute(
                "SELECT 1 FROM sessions WHERE session_id=?", (session.session_id,)
            ).fetchone():
                return False
            connection.execute("INSERT INTO sessions(session_id) VALUES (?)", (session.session_id,))
            connection.execute(
                "INSERT INTO history VALUES (?, 0, ?, ?, ?)",
                (session.session_id, event.event_id, encode_event(event), self.now().isoformat()),
            )
        return True

    async def read_history(self, *, session_id: str) -> tuple[HistoryEntry, ...]:
        with closing(self._connect()) as connection:
            return self._history(connection, session_id)

    async def read_snapshot(self, *, session_id: str) -> SessionSnapshot:
        with closing(self._connect()) as connection:
            connection.execute("BEGIN")
            return SessionSnapshot(
                history=self._history(connection, session_id),
                pending_inputs=self._pending_inputs(connection, session_id),
            )

    async def acquire_run(self, *, session_id: str, owner: str, lease_seconds: float) -> bool:
        nonblank(owner, "lease owner")
        if lease_seconds <= 0:
            raise ValueError("Lease duration must be positive")
        with self._transaction() as connection:
            self._session(connection, session_id)
            now = self.now().timestamp()
            cursor = connection.execute(
                "UPDATE sessions SET owner=?, lease_until=? WHERE session_id=? "
                "AND (owner IS NULL OR lease_until<=? OR owner=?)",
                (owner, now + lease_seconds, session_id, now, owner),
            )
            return cursor.rowcount == 1

    async def release_run(self, *, session_id: str, owner: str) -> None:
        with self._transaction() as connection:
            connection.execute(
                "UPDATE sessions SET owner=NULL, lease_until=NULL WHERE session_id=? AND owner=?",
                (session_id, owner),
            )

    @staticmethod
    def _pending_inputs(connection: sqlite3.Connection, session_id: str) -> tuple[Event, ...]:
        rows = connection.execute(
            "SELECT data FROM inbox WHERE session_id=? AND kind='event' AND consumed=0 "
            "ORDER BY position",
            (session_id,),
        )
        return tuple(decode_event(row["data"]) for row in rows)

    async def pending_inputs(self, *, session_id: str) -> tuple[Event, ...]:
        with closing(self._connect()) as connection:
            return self._pending_inputs(connection, session_id)

    @staticmethod
    def _insert_input(
        connection: sqlite3.Connection, session_id: str, kind: str, identity: str, data: str
    ) -> None:
        position = connection.execute(
            "SELECT COALESCE(MAX(position), -1)+1 FROM inbox WHERE session_id=?", (session_id,)
        ).fetchone()[0]
        connection.execute(
            "INSERT INTO inbox(session_id, kind, identity, position, data) VALUES (?, ?, ?, ?, ?)",
            (session_id, kind, identity, position, data),
        )

    async def enqueue(self, *, session_id: str, item: Event | ToolReceipt) -> Admission:
        item = revalidated(item)
        if item.session_id != session_id:
            raise ValueError("Input belongs to another Session")
        with self._transaction() as connection:
            if isinstance(item, ToolReceipt):
                return self._admit_receipt(connection, session_id, item, self.now())
            if not isinstance(item, UserInputEvent | AnswerEvent):
                raise ValueError("Only user input and Answers can enter the input inbox")
            existing = connection.execute(
                "SELECT data FROM inbox WHERE session_id=? AND kind='event' AND identity=?",
                (session_id, item.event_id),
            ).fetchone()
            if existing is not None:
                return Admission(created=False, item=decode_event(existing["data"]))
            session = self._session(connection, session_id)
            session = session.accept(*self._pending_inputs(connection, session_id))
            try:
                session.accept(item)
            except ValueError as error:
                if isinstance(item, AnswerEvent):
                    raise AnswerRejectedError(str(error)) from error
                raise
            self._insert_input(connection, session_id, "event", item.event_id, encode_event(item))
            return Admission(created=True, item=item)

    def _admit_receipt(
        self,
        connection: sqlite3.Connection,
        session_id: str,
        receipt: ToolReceipt,
        received_at: datetime,
    ) -> Admission:
        existing = connection.execute(
            "SELECT data FROM inbox WHERE session_id=? AND kind='receipt' AND identity=?",
            (session_id, receipt.assignment_id),
        ).fetchone()
        if existing is not None:
            accepted = _load(existing["data"])
            if not isinstance(accepted, ToolReceipt):
                raise ValueError("Stored receipt has invalid type")
            if not json_equal(replace(receipt, received_at=accepted.received_at), accepted):
                raise ValueError("Conflicting receipt for an existing assignment")
            return Admission(created=False, item=accepted)
        session = self._session(connection, session_id)
        assignment = next(
            (
                event
                for event in session.history
                if isinstance(event, ToolAssignmentEvent)
                and event.event_id == receipt.assignment_id
            ),
            None,
        )
        if assignment is None:
            raise LookupError("Unknown Tool assignment")
        if (receipt.session_id, receipt.call_id) != (session_id, assignment.call_id):
            raise ValueError("Receipt does not match the assigned Call")
        call = session.calls[receipt.call_id]
        if call.pending_assignment is None:
            raise ValueError("Assignment is not accepting an ordinary receipt")
        if assignment.terms.expires_at is not None and received_at >= assignment.terms.expires_at:
            raise ValueError("Receipt arrived at or after the assignment deadline")
        accepted = replace(receipt, received_at=received_at)
        if accepted.outcome != "unknown":
            session.accept_receipt(accepted)
        self._insert_input(
            connection, session_id, "receipt", receipt.assignment_id, _dump(accepted)
        )
        return Admission(created=True, item=accepted)

    async def read_response(self, *, session_id: str, assignment_id: str) -> ToolReceipt | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT data FROM inbox WHERE session_id=? AND kind='receipt' AND identity=?",
                (session_id, assignment_id),
            ).fetchone()
            if row is None:
                return None
            report = _load(row["data"])
            if not isinstance(report, ToolReceipt):
                raise ValueError("Stored response is not a Tool receipt")
            return report

    @staticmethod
    def _has_pending_receipt(
        connection: sqlite3.Connection, session_id: str, assignment_id: str
    ) -> bool:
        return (
            connection.execute(
                "SELECT 1 FROM inbox WHERE session_id=? AND kind='receipt' "
                "AND identity=? AND consumed=0",
                (session_id, assignment_id),
            ).fetchone()
            is not None
        )

    async def stage_result(
        self, *, session_id: str, owner: str, lease_seconds: float, response: Report
    ) -> StagedResult:
        response = revalidated(response)
        if (
            not isinstance(response, ModelResponse | ToolReceipt)
            or response.session_id != session_id
        ):
            raise ValueError("Report belongs to another Session")
        with self._transaction() as connection:
            self._fence(connection, session_id, owner, lease_seconds)
            session = self._session(connection, session_id)
            call = session.calls.get(response.call_id)
            if call is None or call.finished or call.blocked:
                raise ValueError("Report has no unfinished, unblocked owning Call")
            if isinstance(response, ModelResponse):
                if call.request.kind != "model" or call.dependency_wait is not None:
                    raise ValueError("Report does not belong to runnable model work")
            else:
                time = self.now()
                execution = self._read_execution(connection, session_id, response.call_id)
                if execution is not None and execution.state == "completed":
                    if (
                        not json_equal(execution.result, response.result)
                        or execution.outcome != response.outcome
                    ):
                        raise ValueError("Receipt contradicts the recorded tool effect")
                    if execution.received_at is None:
                        raise ValueError("Completed tool effect lacks its durable report time")
                    time = execution.received_at
                admission = self._admit_receipt(connection, session_id, response, time)
                if not isinstance(admission.item, ToolReceipt):
                    raise ValueError("Tool admission returned a non-receipt")
                response = admission.item
            existing = self._staged(connection, session_id, response.call_id)
            if existing is not None:
                if not json_equal(existing.response, response):
                    raise ValueError("Conflicting execution report")
                return existing
            staged = StagedResult(result_id=new_id(), response=response)
            connection.execute(
                "INSERT INTO results VALUES (?, ?, ?, ?)",
                (session_id, response.call_id, staged.result_id, _dump(response)),
            )
            return staged

    @staticmethod
    def _staged(
        connection: sqlite3.Connection, session_id: str, call_id: str
    ) -> StagedResult | None:
        row = connection.execute(
            "SELECT result_id, data FROM results WHERE session_id=? AND call_id=?",
            (session_id, call_id),
        ).fetchone()
        if row is None:
            return None
        response = _load(row["data"])
        if not isinstance(response, ModelResponse | ToolReceipt):
            raise ValueError("Stored result is not an execution report")
        return StagedResult(result_id=row["result_id"], response=response)

    async def staged_result(
        self, *, session_id: str, call_id: str, owner: str, lease_seconds: float
    ) -> StagedResult | None:
        with self._transaction() as connection:
            self._fence(connection, session_id, owner, lease_seconds)
            return self._staged(connection, session_id, call_id)

    async def pending_result(
        self, *, session_id: str, call_id: str, owner: str, lease_seconds: float
    ) -> Report | None:
        staged = await self.staged_result(
            session_id=session_id, call_id=call_id, owner=owner, lease_seconds=lease_seconds
        )
        return staged.response if staged is not None else None

    @staticmethod
    def _matches_report(result: FinalResultEvent, report: Report) -> bool:
        if isinstance(report, ModelResponse):
            if not isinstance(result, ModelResultEvent):
                return False
            if not report.definitive:
                return result.confirmation is not None
            return all(
                json_equal(getattr(result, name), getattr(report, name))
                for name in ("session_id", "call_id", "outcome", "content", "error", "tool_calls")
            )
        if not isinstance(result, ToolResultEvent):
            return False
        if report.outcome == "unknown":
            return result.confirmation is not None
        return all(
            json_equal(getattr(result, name), getattr(report, name))
            for name in (
                "session_id",
                "call_id",
                "outcome",
                "result",
                "assignment_id",
                "received_at",
            )
        )

    async def append(
        self,
        *,
        session_id: str,
        owner: str,
        lease_seconds: float,
        expected_next_index: int,
        events: tuple[Event, ...],
        consume_result: str | None = None,
    ) -> None:
        events = tuple(revalidated(event) for event in events)
        with self._transaction() as connection:
            self._fence(connection, session_id, owner, lease_seconds)
            session = self._session(connection, session_id)
            if len(session.history) != expected_next_index:
                raise ValueError("Session history changed before commitment")
            accepted = session.accept(*events)
            consumed = None
            if consume_result is not None:
                row = connection.execute(
                    "SELECT call_id FROM results WHERE session_id=? AND result_id=?",
                    (session_id, consume_result),
                ).fetchone()
                if row is None:
                    raise ValueError("Unknown or already acknowledged report")
                consumed = self._staged(connection, session_id, row["call_id"])
                finals = [
                    event
                    for event in events
                    if isinstance(event, FinalResultEvent) and event.call_id == row["call_id"]
                ]
                if (
                    consumed is None
                    or len(finals) != 1
                    or not self._matches_report(finals[0], consumed.response)
                ):
                    raise ValueError("Final commitment disagrees with the staged report")
            for offset, event in enumerate(events):
                if isinstance(event, ToolResultEvent | OutcomeUnresolvedEvent):
                    assignment = accepted.calls[event.call_id].assignment
                    if (
                        assignment is not None
                        and self._has_pending_receipt(connection, session_id, assignment.event_id)
                        and self._staged(connection, session_id, event.call_id) is None
                    ):
                        raise ReceiptPendingError("An admitted receipt must be staged first")
                if isinstance(event, FinalResultEvent):
                    staged = self._staged(connection, session_id, event.call_id)
                    if staged is not None and staged.result_id != consume_result:
                        raise ValueError(
                            "Final result must acknowledge its staged report atomically"
                        )
                admitted = connection.execute(
                    "SELECT data FROM inbox WHERE session_id=? AND kind='event' AND identity=?",
                    (session_id, event.event_id),
                ).fetchone()
                if admitted is not None and not json_equal(decode_event(admitted["data"]), event):
                    raise ValueError("Commit changed admitted input")
                connection.execute(
                    "INSERT INTO history VALUES (?, ?, ?, ?, ?)",
                    (
                        session_id,
                        expected_next_index + offset,
                        event.event_id,
                        encode_event(event),
                        self.now().isoformat(),
                    ),
                )
                connection.execute(
                    "UPDATE inbox SET consumed=1 "
                    "WHERE session_id=? AND kind='event' AND identity=?",
                    (session_id, event.event_id),
                )
            if consumed is not None:
                connection.execute("DELETE FROM results WHERE result_id=?", (consumed.result_id,))
                if isinstance(consumed.response, ToolReceipt):
                    connection.execute(
                        "UPDATE inbox SET consumed=1 "
                        "WHERE session_id=? AND kind='receipt' AND identity=?",
                        (session_id, consumed.response.assignment_id),
                    )

    @staticmethod
    def _read_execution(
        connection: sqlite3.Connection, session_id: str, call_id: str
    ) -> ToolExecution | None:
        row = connection.execute(
            "SELECT state, outcome, result, received_at FROM executions "
            "WHERE session_id=? AND call_id=?",
            (session_id, call_id),
        ).fetchone()
        if row is None:
            return None
        return ToolExecution(
            state=row["state"],
            outcome=row["outcome"],
            result=json.loads(row["result"]) if row["result"] is not None else None,
            received_at=datetime.fromisoformat(row["received_at"]) if row["received_at"] else None,
        )

    async def read_tool_call(self, *, session_id: str, call_id: str) -> ToolExecution | None:
        with closing(self._connect()) as connection:
            return self._read_execution(connection, session_id, call_id)

    async def claim_tool_call(
        self, *, session_id: str, request: CallRequestEvent, owner: str
    ) -> ToolExecution:
        with self._transaction() as connection:
            self._fence(connection, session_id, owner)
            session = self._session(connection, session_id)
            call = session.calls.get(request.call_id)
            if (
                not isinstance(request, ToolCallRequestEvent)
                or call is None
                or not json_equal(call.request, request)
                or call.pending_assignment is None
            ):
                raise ValueError("Claim requires the exact runnable, assigned Tool Call")
            assignment = call.pending_assignment
            if assignment is not None and self._has_pending_receipt(
                connection, session_id, assignment.event_id
            ):
                raise ReceiptPendingError("An admitted receipt supersedes tool execution")
            row = connection.execute(
                "SELECT state, start_index FROM executions WHERE session_id=? AND call_id=?",
                (session_id, request.call_id),
            ).fetchone()
            if row is not None and row["state"] == "completed":
                result = self._read_execution(connection, session_id, request.call_id)
                if result is None:
                    raise ValueError("Missing completed execution")
                return result
            if row is not None:
                continued = any(
                    isinstance(event, PrerequisitesRequiredEvent)
                    and event.call_id == request.call_id
                    for event in session.history[row["start_index"] :]
                )
                if not continued:
                    return ToolExecution(state="uncertain")
            connection.execute(
                "INSERT INTO executions(session_id, call_id, owner, state, start_index) "
                "VALUES (?, ?, ?, 'claimed', ?) ON CONFLICT(session_id, call_id) "
                "DO UPDATE SET owner=excluded.owner, start_index=excluded.start_index",
                (session_id, request.call_id, owner, len(session.history)),
            )
            return ToolExecution(state="claimed")

    async def complete_tool_call(
        self, *, session_id: str, request: CallRequestEvent, owner: str, outcome: str, result: Json
    ) -> ToolExecution:
        finite_json(result)
        if outcome not in {"succeeded", "failed", "unknown"}:
            raise ValueError("Invalid execution outcome")
        with self._transaction() as connection:
            self._fence(connection, session_id, owner)
            session = self._session(connection, session_id)
            call = session.calls.get(request.call_id)
            if call is None or not json_equal(call.request, request) or call.finished:
                raise ValueError("Completion requires the unfinished claimed Call")
            instant = self.now()
            cursor = connection.execute(
                "UPDATE executions SET state='completed', outcome=?, result=?, received_at=? "
                "WHERE session_id=? AND call_id=? AND owner=? AND state='claimed'",
                (
                    outcome,
                    json.dumps(result, allow_nan=False),
                    instant.isoformat(),
                    session_id,
                    request.call_id,
                    owner,
                ),
            )
            if cursor.rowcount != 1:
                raise RunLeaseLostError("Tool claim is missing, completed, or owned by another run")
            return ToolExecution(
                state="completed",
                outcome=outcome,
                result=result,
                received_at=instant,
            )
