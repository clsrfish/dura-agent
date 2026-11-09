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
    CallStartedEvent,
    ExternalInputEvent,
    ModelReportedEvent,
    ModelResultEvent,
    ResumeRequestedEvent,
    Session,
    SessionCreatedEvent,
    ToolCallRequestEvent,
    ToolReportedEvent,
    ToolResponse,
    ToolResultEvent,
    TurnLimitReachedEvent,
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
    ExecutionNotFoundError,
    InputRejectedError,
    ModelResponse,
    ReceiptPendingError,
    Report,
    RunLeaseLostError,
    SessionSnapshot,
    StagedResult,
    ToolExecution,
    TurnState,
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
CREATE TABLE IF NOT EXISTS readiness (
    session_id TEXT PRIMARY KEY REFERENCES sessions(session_id),
    ready INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS turns (
    session_id TEXT PRIMARY KEY REFERENCES sessions(session_id),
    turn_id TEXT NOT NULL,
    operations INTEGER NOT NULL DEFAULT 0,
    inflight_call_id TEXT,
    exhausted INTEGER NOT NULL DEFAULT 0,
    idle INTEGER NOT NULL DEFAULT 0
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
    def _turn(connection: sqlite3.Connection, session_id: str) -> TurnState | None:
        row = connection.execute(
            "SELECT turn_id, operations, inflight_call_id, exhausted FROM turns WHERE session_id=?",
            (session_id,),
        ).fetchone()
        return (
            TurnState(
                turn_id=row["turn_id"],
                operations=row["operations"],
                inflight_call_id=row["inflight_call_id"],
                exhausted=bool(row["exhausted"]),
            )
            if row is not None
            else None
        )

    async def read_turn(self, *, session_id: str) -> TurnState | None:
        with closing(self._connect()) as connection:
            return self._turn(connection, session_id)

    async def begin_turn(self, *, session_id: str, owner: str) -> TurnState:
        with self._transaction() as connection:
            self._fence(connection, session_id, owner)
            row = connection.execute(
                "SELECT idle FROM turns WHERE session_id=?", (session_id,)
            ).fetchone()
            turn = self._turn(connection, session_id)
            fresh = (
                turn is not None
                and turn.inflight_call_id is None
                and (turn.exhausted or (row is not None and row["idle"]))
                and bool(self._pending_inputs(connection, session_id))
            )
            if turn is None or fresh:
                turn = TurnState(turn_id=new_id())
                connection.execute(
                    "INSERT INTO turns(session_id, turn_id) VALUES (?, ?) "
                    "ON CONFLICT(session_id) DO UPDATE SET turn_id=excluded.turn_id, "
                    "operations=0, inflight_call_id=NULL, exhausted=0, idle=0",
                    (session_id, turn.turn_id),
                )
            connection.execute("UPDATE turns SET idle=0 WHERE session_id=?", (session_id,))
            return turn

    async def begin_operation(self, *, session_id: str, owner: str, call_id: str) -> None:
        with self._transaction() as connection:
            self._fence(connection, session_id, owner)
            session = self._session(connection, session_id)
            turn = self._turn(connection, session_id)
            if turn is None or turn.exhausted or call_id not in session.calls:
                raise ValueError("An advancement requires an eligible turn and accepted Call")
            if turn.inflight_call_id is not None:
                if turn.inflight_call_id != call_id:
                    raise ValueError("Recover the current advancement before starting another")
                return
            if turn.operations >= session.config.max_operations_per_run:
                raise ValueError("The turn budget is exhausted")
            connection.execute(
                "UPDATE turns SET operations=operations+1, inflight_call_id=?, idle=0 "
                "WHERE session_id=?",
                (call_id, session_id),
            )
            self._ready(connection, session_id, True)

    async def finish_operation(self, *, session_id: str, owner: str, call_id: str) -> None:
        with self._transaction() as connection:
            self._fence(connection, session_id, owner)
            turn = self._turn(connection, session_id)
            if turn is None or turn.inflight_call_id not in {None, call_id}:
                raise ValueError("Advancement does not match the durable turn")
            connection.execute(
                "UPDATE turns SET inflight_call_id=NULL WHERE session_id=?", (session_id,)
            )

    async def mark_idle(self, *, session_id: str, owner: str) -> None:
        with self._transaction() as connection:
            self._fence(connection, session_id, owner)
            self._ready(connection, session_id, bool(self._pending_inputs(connection, session_id)))
            connection.execute("UPDATE turns SET idle=1 WHERE session_id=?", (session_id,))

    async def pending_sessions(self) -> tuple[str, ...]:
        with closing(self._connect()) as connection:
            connection.execute("BEGIN")
            ready = []
            for row in connection.execute(
                "SELECT s.session_id, COALESCE(r.ready, 0) AS ready FROM sessions s "
                "LEFT JOIN readiness r USING (session_id)"
            ):
                session_id = row["session_id"]
                turn = self._turn(connection, session_id)
                pending = self._pending_inputs(connection, session_id)
                if pending or (row["ready"] and (turn is None or not turn.exhausted)):
                    ready.append(session_id)
                elif turn is None or not turn.exhausted:
                    session = self._session(connection, session_id)
                    if any(
                        not call.finished
                        and not call.waiting
                        and call.start is not None
                        and call.start.result_spec is not None
                        and call.start.result_spec.expires_at is not None
                        and call.start.result_spec.expires_at <= self.now()
                        for call in session.calls.values()
                    ):
                        ready.append(session_id)
            return tuple(ready)

    @staticmethod
    def _pending_inputs(connection: sqlite3.Connection, session_id: str) -> tuple[Event, ...]:
        rows = connection.execute(
            "SELECT data FROM inbox WHERE session_id=? AND consumed=0 ORDER BY position",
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
        SqliteStore._ready(connection, session_id, True)

    @staticmethod
    def _ready(connection: sqlite3.Connection, session_id: str, ready: bool) -> None:
        connection.execute(
            "INSERT INTO readiness VALUES (?, ?) ON CONFLICT(session_id) "
            "DO UPDATE SET ready=excluded.ready",
            (session_id, int(ready)),
        )

    async def enqueue(self, *, session_id: str, item: Event) -> Admission:
        try:
            item = revalidated(item)
        except ValueError as error:
            raise InputRejectedError(str(error)) from error
        if item.session_id != session_id:
            raise InputRejectedError("Input belongs to another Session")
        with self._transaction() as connection:
            if not isinstance(
                item,
                UserInputEvent
                | ResumeRequestedEvent
                | ExternalInputEvent
                | ModelReportedEvent
                | ToolReportedEvent,
            ):
                raise InputRejectedError("Only Input events can enter the input inbox")
            if isinstance(item, ModelReportedEvent | ToolReportedEvent):
                return self._admit_report(connection, session_id, item, self.now())
            existing = connection.execute(
                "SELECT data FROM inbox WHERE session_id=? AND identity=?",
                (session_id, item.event_id),
            ).fetchone()
            if existing is not None:
                return Admission(created=False, item=decode_event(existing["data"]))
            session = self._session(connection, session_id)
            session = session.accept(
                *(
                    event
                    for event in self._pending_inputs(connection, session_id)
                    if isinstance(event, UserInputEvent | ResumeRequestedEvent | ExternalInputEvent)
                )
            )
            try:
                session.accept(item)
            except ValueError as error:
                raise InputRejectedError(str(error)) from error
            self._insert_input(connection, session_id, "event", item.event_id, encode_event(item))
            return Admission(created=True, item=item)

    def _admit_report(
        self,
        connection: sqlite3.Connection,
        session_id: str,
        event: ModelReportedEvent | ToolReportedEvent,
        received_at: datetime,
    ) -> Admission:
        report = event.report
        if (isinstance(report, ModelResponse) and not report.definitive) or (
            isinstance(report, ToolResponse) and report.outcome == "unknown"
        ):
            raise InputRejectedError("Execution report is not definitive")
        rows = connection.execute(
            "SELECT data FROM inbox WHERE session_id=? "
            "AND (kind IN ('model','tool') OR identity=?)",
            (session_id, event.event_id),
        )
        for row in rows:
            accepted = decode_event(row["data"])
            if not isinstance(accepted, ModelReportedEvent | ToolReportedEvent):
                raise InputRejectedError("Report identity is already occupied by another input")
            if accepted.event_id != event.event_id and accepted.report.call_id != report.call_id:
                continue
            proposed = report
            if isinstance(report, ToolResponse) and isinstance(accepted.report, ToolResponse):
                proposed = replace(report, received_at=accepted.report.received_at)
            if type(event) is not type(accepted) or not json_equal(proposed, accepted.report):
                raise InputRejectedError("Conflicting report for an existing execution")
            return Admission(created=False, item=accepted)
        session = self._session(connection, session_id)
        call = session.calls.get(report.call_id)
        if call is None or call.finished or call.waiting:
            raise InputRejectedError("Report has no unfinished runnable Call")
        if isinstance(event, ToolReportedEvent):
            receipt = event.report
            start = call.start
            if not any(
                isinstance(item, CallStartedEvent) and item.execution_id == receipt.execution_id
                for item in session.history
            ):
                raise ExecutionNotFoundError("Unknown Call start")
            if (
                start is None
                or start.result_spec is None
                or start.execution_id != receipt.execution_id
            ):
                raise InputRejectedError("Receipt does not match its start")
            if (
                start.result_spec.expires_at is not None
                and received_at >= start.result_spec.expires_at
            ):
                raise InputRejectedError("Receipt arrived at or after the start deadline")
            accepted = replace(event, report=replace(receipt, received_at=received_at))
            try:
                session.accept_tool_response(accepted.report)
            except ValueError as error:
                raise InputRejectedError(str(error)) from error
            kind = "tool"
        else:
            if call.request.kind != "model":
                raise InputRejectedError("Model report belongs to a different Call family")
            accepted = event
            kind = "model"
        self._insert_input(connection, session_id, kind, accepted.event_id, encode_event(accepted))
        return Admission(created=True, item=accepted)

    async def read_response(self, *, session_id: str, execution_id: str) -> ToolResponse | None:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT data FROM inbox WHERE session_id=? AND kind='tool'",
                (session_id,),
            )
            for row in rows:
                event = decode_event(row["data"])
                if not isinstance(event, ToolReportedEvent):
                    raise ValueError("Stored response is not a tool-report event")
                if event.report.execution_id == execution_id:
                    return event.report
            return None

    @staticmethod
    def _has_pending_receipt(
        connection: sqlite3.Connection, session_id: str, execution_id: str
    ) -> bool:
        return any(
            isinstance(event, ToolReportedEvent) and event.report.execution_id == execution_id
            for event in SqliteStore._pending_inputs(connection, session_id)
        )

    async def stage_result(
        self, *, session_id: str, owner: str, lease_seconds: float, response: Report
    ) -> StagedResult:
        response = revalidated(response)
        if (
            not isinstance(response, ModelResponse | ToolResponse)
            or response.session_id != session_id
        ):
            raise ValueError("Report belongs to another Session")
        with self._transaction() as connection:
            self._fence(connection, session_id, owner, lease_seconds)
            session = self._session(connection, session_id)
            call = session.calls.get(response.call_id)
            if call is None or call.finished or call.waiting:
                raise ValueError("Report has no unfinished, unblocked owning Call")
            if isinstance(response, ModelResponse):
                if call.request.kind != "model":
                    raise ValueError("Report does not belong to runnable model work")
                admission = self._admit_report(
                    connection,
                    session_id,
                    ModelReportedEvent(session_id=session_id, report=response),
                    self.now(),
                )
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
                admission = self._admit_report(
                    connection,
                    session_id,
                    ToolReportedEvent(session_id=session_id, report=response),
                    time,
                )
            if not isinstance(admission.item, ModelReportedEvent | ToolReportedEvent):
                raise ValueError("Report admission returned a non-report")
            response = admission.item.report
            existing = self._staged(connection, session_id, response.call_id)
            if existing is not None:
                if not json_equal(existing.response, response):
                    raise ValueError("Conflicting execution report")
                return existing
            staged = StagedResult(result_id=admission.item.event_id, response=response)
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
        if not isinstance(response, ModelResponse | ToolResponse):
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
                return False
            return all(
                json_equal(getattr(result, name), getattr(report, name))
                for name in ("session_id", "call_id", "outcome", "content", "error", "tool_calls")
            )
        if not isinstance(result, ToolResultEvent):
            return False
        if report.outcome == "unknown":
            return False
        return all(
            json_equal(getattr(result, name), getattr(report, name))
            for name in (
                "session_id",
                "call_id",
                "outcome",
                "result",
                "execution_id",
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
                if isinstance(event, ToolResultEvent):
                    start = accepted.calls[event.call_id].start
                    if (
                        start is not None
                        and self._has_pending_receipt(connection, session_id, start.execution_id)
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
                connection.execute(
                    "UPDATE inbox SET consumed=1 WHERE session_id=? AND identity=?",
                    (session_id, consumed.result_id),
                )
            turn = self._turn(connection, session_id)
            if turn is not None:
                if any(
                    (isinstance(event, FinalResultEvent) and event.call_id == turn.inflight_call_id)
                    or (
                        isinstance(event, CallRequestEvent)
                        and event.origin is not None
                        and event.origin.status != "completed"
                        and event.origin.call_id == turn.inflight_call_id
                    )
                    for event in events
                ):
                    connection.execute(
                        "UPDATE turns SET inflight_call_id=NULL WHERE session_id=?", (session_id,)
                    )
                for event in events:
                    if isinstance(event, TurnLimitReachedEvent):
                        if (
                            event.turn_id != turn.turn_id
                            or event.operations != turn.operations
                            or event.limit != session.config.max_operations_per_run
                            or turn.inflight_call_id is not None
                            or turn.exhausted
                        ):
                            raise ValueError("Limit notification disagrees with durable turn")
                        connection.execute(
                            "UPDATE turns SET exhausted=1 WHERE session_id=?", (session_id,)
                        )
            exhausted = any(isinstance(event, TurnLimitReachedEvent) for event in events)
            self._ready(
                connection,
                session_id,
                not exhausted or bool(self._pending_inputs(connection, session_id)),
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
                or call.finished
                or call.waiting
                or call.start is None
            ):
                raise ValueError("Claim requires the exact runnable, started Tool Call")
            start = call.start
            if start is not None and self._has_pending_receipt(
                connection, session_id, start.execution_id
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
        if outcome not in {"succeeded", "failed"}:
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
