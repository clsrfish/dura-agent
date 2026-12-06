from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from duraagent.harness.codec import decode_event, decode_report, encode_event, encode_report
from duraagent.harness.domain import (
    CallAttemptFailedEvent,
    CallReportTransformedEvent,
    ContentBlock,
    ExternalInputEvent,
    ResumeRequestedEvent,
    Session,
    SessionBindingUpdatedEvent,
    SessionConfigUpdatedEvent,
    SessionCreatedEvent,
    SessionMetadataUpdatedEvent,
    ToolCall,
    ToolCallRequestEvent,
    ToolResponse,
    TurnCancelledEvent,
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
    ForkResult,
    InputAlreadyConsumedError,
    InputRejectedError,
    ModelResponse,
    PendingInputNotFoundError,
    ReceiptPendingError,
    Report,
    ResponseAdmission,
    RunLeaseLostError,
    SessionAlreadyExistsError,
    SessionNotFoundError,
    SessionSnapshot,
    SessionVersionConflictError,
    StagedResult,
    ToolExecution,
    TurnState,
)
from duraagent.harness.runtime._fork import prepare_fork_history


@dataclass(frozen=True)
class SchemaMigration:
    """One forward-only SQLite schema migration step."""

    version: int
    name: str
    apply: Callable[[sqlite3.Connection], None]


class IncompatibleSchemaVersionError(RuntimeError):
    """Raised when an existing SQLite store has a newer schema than this build supports."""

    def __init__(self, *, found_version: int, max_supported_version: int) -> None:
        self.found_version = found_version
        self.max_supported_version = max_supported_version
        super().__init__(
            f"Unsupported SQLite schema version {found_version}; "
            f"maximum supported version is {max_supported_version}"
        )


_SCHEMA_MIGRATIONS_TABLE = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL
)
"""

_BASELINE_TABLES: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS sessions (
        session_id TEXT PRIMARY KEY,
        owner TEXT,
        lease_until REAL,
        ready INTEGER NOT NULL DEFAULT 0,
        turn_id TEXT,
        operations INTEGER NOT NULL DEFAULT 0,
        inflight_call_id TEXT,
        exhausted INTEGER NOT NULL DEFAULT 0,
        idle INTEGER NOT NULL DEFAULT 0
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS history (
        session_id TEXT NOT NULL REFERENCES sessions(session_id),
        position INTEGER NOT NULL,
        event_id TEXT NOT NULL,
        data TEXT NOT NULL,
        recorded_at TEXT NOT NULL,
        PRIMARY KEY (session_id, event_id),
        UNIQUE (session_id, position)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS inbox (
        session_id TEXT NOT NULL REFERENCES sessions(session_id),
        identity TEXT NOT NULL,
        call_id TEXT,
        position INTEGER NOT NULL,
        data TEXT NOT NULL,
        state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending', 'staged', 'consumed')),
        PRIMARY KEY (session_id, identity),
        UNIQUE (session_id, position),
        UNIQUE (session_id, call_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS executions (
        session_id TEXT NOT NULL REFERENCES sessions(session_id),
        call_id TEXT NOT NULL,
        owner TEXT NOT NULL,
        state TEXT NOT NULL,
        outcome TEXT,
        result TEXT,
        received_at TEXT,
        PRIMARY KEY (session_id, call_id)
    )
    """,
)


def _migrate_v1_baseline(connection: sqlite3.Connection) -> None:
    for statement in _BASELINE_TABLES:
        connection.execute(statement)


def _migrate_v2_inflight_calls(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS inflight_calls (
            session_id TEXT NOT NULL REFERENCES sessions(session_id),
            call_id TEXT NOT NULL,
            position INTEGER NOT NULL,
            PRIMARY KEY (session_id, call_id),
            UNIQUE (session_id, position)
        )
        """
    )
    connection.execute(
        "INSERT OR IGNORE INTO inflight_calls(session_id, call_id, position) "
        "SELECT s.session_id, s.inflight_call_id, 0 "
        "FROM sessions s "
        "WHERE s.inflight_call_id IS NOT NULL "
        "AND NOT EXISTS ("
        "    SELECT 1 FROM inflight_calls ic WHERE ic.session_id = s.session_id"
        ")"
    )


def _migrate_v3_fork_requests(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS fork_requests (
            request_id TEXT PRIMARY KEY,
            source_session_id TEXT NOT NULL,
            target_session_id TEXT NOT NULL REFERENCES sessions(session_id),
            fork_sequence INTEGER NOT NULL,
            requested_sequence INTEGER,
            metadata TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )


MIGRATIONS: tuple[SchemaMigration, ...] = (
    SchemaMigration(version=1, name="baseline", apply=_migrate_v1_baseline),
    SchemaMigration(version=2, name="inflight_calls", apply=_migrate_v2_inflight_calls),
    SchemaMigration(version=3, name="fork_requests", apply=_migrate_v3_fork_requests),
)

CURRENT_SCHEMA_VERSION: int = MIGRATIONS[-1].version


def _validate_migrations(migrations: tuple[SchemaMigration, ...]) -> tuple[SchemaMigration, ...]:
    if not migrations:
        raise ValueError("At least one schema migration is required")
    for expected_version, migration in enumerate(migrations, start=1):
        if migration.version != expected_version:
            raise ValueError(
                f"Schema migrations must be sequential starting at 1; "
                f"expected {expected_version}, got {migration.version}"
            )
        nonblank(migration.name, "migration name")
    return migrations


class SqliteStore:
    def __init__(
        self,
        *,
        location: Path,
        now: Callable[[], datetime],
        migrations: tuple[SchemaMigration, ...] = MIGRATIONS,
    ):
        self.path = Path(location) / "sessions.sqlite3"
        self._now = now
        self._migrations = _validate_migrations(migrations)
        self._lock = threading.RLock()
        self._connection: sqlite3.Connection | None = None

    def now(self) -> datetime:
        value = self._now()
        aware_time(value)
        if value is None:
            raise ValueError("The storage clock must return a timestamp")
        return value

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.path, isolation_level=None, timeout=30, check_same_thread=False
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def _ensure_connection(self) -> sqlite3.Connection:
        if self._connection is None:
            self._connection = self._connect()
        return self._connection

    def close(self) -> None:
        with self._lock:
            connection = self._connection
            self._connection = None
            if connection is not None:
                connection.close()

    def __del__(self) -> None:
        with suppress(Exception):
            self.close()

    @contextmanager
    def _read(self, *, snapshot: bool = False) -> Iterator[sqlite3.Connection]:
        with self._lock:
            connection = self._ensure_connection()
            if snapshot:
                connection.execute("BEGIN")
            try:
                yield connection
            finally:
                if connection.in_transaction:
                    connection.rollback()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            connection = self._ensure_connection()
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
                connection.commit()
            except BaseException:
                if connection.in_transaction:
                    connection.rollback()
                raise

    @staticmethod
    def _table_exists(connection: sqlite3.Connection, table_name: str) -> bool:
        row = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        ).fetchone()
        return row is not None

    @classmethod
    def _read_schema_state(cls, connection: sqlite3.Connection) -> tuple[int, int, bool]:
        user_version = int(connection.execute("PRAGMA user_version").fetchone()[0])
        has_table = cls._table_exists(connection, "schema_migrations")
        recorded_version = 0
        if has_table:
            row = connection.execute(
                "SELECT COALESCE(MAX(version), 0) AS version FROM schema_migrations"
            ).fetchone()
            recorded_version = int(row["version"])
        return max(user_version, recorded_version), user_version, has_table

    @staticmethod
    def _record_migration(
        connection: sqlite3.Connection, migration: SchemaMigration, applied_at: str
    ) -> None:
        connection.execute(_SCHEMA_MIGRATIONS_TABLE)
        connection.execute(
            "INSERT OR IGNORE INTO schema_migrations(version, name, applied_at) VALUES (?, ?, ?)",
            (migration.version, migration.name, applied_at),
        )
        connection.execute(f"PRAGMA user_version = {migration.version}")

    async def schema_version(self) -> int:
        if not self.path.exists():
            return 0
        with self._read() as connection:
            detected, _, _ = self._read_schema_state(connection)
            return detected

    async def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        target_version = self._migrations[-1].version

        if self.path.exists():
            with self._read() as connection:
                detected, user_version, has_table = self._read_schema_state(connection)
                if detected > target_version:
                    raise IncompatibleSchemaVersionError(
                        found_version=detected,
                        max_supported_version=target_version,
                    )
                if detected == target_version and user_version == target_version and has_table:
                    return

        with self._read() as connection:
            connection.execute("PRAGMA journal_mode=WAL")

        with self._transaction() as connection:
            detected, user_version, has_table = self._read_schema_state(connection)
            if detected > target_version:
                raise IncompatibleSchemaVersionError(
                    found_version=detected,
                    max_supported_version=target_version,
                )
            if detected == 0 and not has_table and self._table_exists(connection, "sessions"):
                baseline = self._migrations[0]
                baseline.apply(connection)
                self._record_migration(connection, baseline, datetime.now(UTC).isoformat())
            elif detected == target_version and user_version != target_version:
                connection.execute(f"PRAGMA user_version = {target_version}")

        for migration in self._migrations:
            with self._transaction() as connection:
                detected, _, _ = self._read_schema_state(connection)
                if detected > target_version:
                    raise IncompatibleSchemaVersionError(
                        found_version=detected,
                        max_supported_version=target_version,
                    )
                if migration.version <= detected:
                    continue
                migration.apply(connection)
                self._record_migration(connection, migration, datetime.now(UTC).isoformat())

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
        self._check_pending(history, self._pending_inputs(connection, session_id))
        return Session.replay(entry.event for entry in history)

    @staticmethod
    def _check_pending(history: tuple[HistoryEntry, ...], pending: tuple[Event, ...]) -> None:
        facts = {entry.event.event_id: entry.event for entry in history}
        if any(not json_equal(facts.get(event.event_id), event) for event in pending):
            raise ValueError("Pending input does not match its committed Session fact")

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
        with self._read() as connection:
            return self._history(connection, session_id)

    async def list_sessions(self) -> tuple[str, ...]:
        with self._read() as connection:
            return tuple(
                row["session_id"]
                for row in connection.execute("SELECT session_id FROM sessions ORDER BY session_id")
            )

    async def read_snapshot(self, *, session_id: str) -> SessionSnapshot:
        with self._read(snapshot=True) as connection:
            snapshot = SessionSnapshot(
                history=self._history(connection, session_id),
                pending_inputs=self._pending_inputs(connection, session_id),
            )
            self._check_pending(snapshot.history, snapshot.pending_inputs)
            return snapshot

    async def read_snapshots(self) -> dict[str, SessionSnapshot]:
        with self._read(snapshot=True) as connection:
            session_ids = [
                row["session_id"]
                for row in connection.execute("SELECT session_id FROM sessions ORDER BY session_id")
            ]
            histories: dict[str, list[HistoryEntry]] = {sid: [] for sid in session_ids}
            for row in connection.execute(
                "SELECT session_id, position, data, recorded_at "
                "FROM history ORDER BY session_id, position"
            ):
                bucket = histories.get(row["session_id"])
                if bucket is not None:
                    bucket.append(
                        HistoryEntry(
                            index=row["position"],
                            event=decode_event(row["data"]),
                            recorded_at=datetime.fromisoformat(row["recorded_at"]),
                        )
                    )
            pendings: dict[str, list[Event]] = {sid: [] for sid in session_ids}
            for row in connection.execute(
                "SELECT session_id, data FROM inbox "
                "WHERE call_id IS NULL AND state!='consumed' ORDER BY session_id, position"
            ):
                bucket = pendings.get(row["session_id"])
                if bucket is not None:
                    bucket.append(decode_event(row["data"]))
            snapshots: dict[str, SessionSnapshot] = {}
            for sid in session_ids:
                history = tuple(histories[sid])
                pending = tuple(pendings[sid])
                self._check_pending(history, pending)
                snapshots[sid] = SessionSnapshot(history=history, pending_inputs=pending)
            return snapshots

    async def update_metadata(self, *, session_id: str, event: SessionMetadataUpdatedEvent) -> bool:
        event = revalidated(event)
        if not isinstance(event, SessionMetadataUpdatedEvent):
            raise ValueError("Metadata update requires a SessionMetadataUpdatedEvent")
        if event.session_id != session_id:
            raise ValueError("Metadata update belongs to another Session")
        with self._transaction() as connection:
            if not connection.execute(
                "SELECT 1 FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone():
                raise SessionNotFoundError(f"Unknown Session: {session_id}")
            existing = connection.execute(
                "SELECT data FROM history WHERE session_id=? AND event_id=?",
                (session_id, event.event_id),
            ).fetchone()
            if existing is not None:
                accepted = decode_event(existing["data"])
                if isinstance(accepted, SessionMetadataUpdatedEvent) and json_equal(
                    accepted.metadata, event.metadata
                ):
                    return False
                raise ValueError("Event identity is already used by a different Event")
            session = self._session(connection, session_id)
            session.accept(event)
            position = connection.execute(
                "SELECT COALESCE(MAX(position), -1)+1 FROM history WHERE session_id=?",
                (session_id,),
            ).fetchone()[0]
            connection.execute(
                "INSERT INTO history VALUES (?, ?, ?, ?, ?)",
                (
                    session_id,
                    position,
                    event.event_id,
                    encode_event(event),
                    self.now().isoformat(),
                ),
            )
            return True

    async def update_config(self, *, session_id: str, event: SessionConfigUpdatedEvent) -> bool:
        event = revalidated(event)
        if not isinstance(event, SessionConfigUpdatedEvent):
            raise ValueError("Config update requires a SessionConfigUpdatedEvent")
        if event.session_id != session_id:
            raise ValueError("Config update belongs to another Session")
        with self._transaction() as connection:
            if not connection.execute(
                "SELECT 1 FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone():
                raise SessionNotFoundError(f"Unknown Session: {session_id}")
            existing = connection.execute(
                "SELECT data FROM history WHERE session_id=? AND event_id=?",
                (session_id, event.event_id),
            ).fetchone()
            if existing is not None:
                accepted = decode_event(existing["data"])
                if (
                    isinstance(accepted, SessionConfigUpdatedEvent)
                    and accepted.model == event.model
                    and accepted.max_operations_per_run == event.max_operations_per_run
                ):
                    return False
                raise ValueError("Event identity is already used by a different Event")
            session = self._session(connection, session_id)
            session.accept(event)
            position = connection.execute(
                "SELECT COALESCE(MAX(position), -1)+1 FROM history WHERE session_id=?",
                (session_id,),
            ).fetchone()[0]
            connection.execute(
                "INSERT INTO history VALUES (?, ?, ?, ?, ?)",
                (
                    session_id,
                    position,
                    event.event_id,
                    encode_event(event),
                    self.now().isoformat(),
                ),
            )
            return True

    async def update_binding(self, *, session_id: str, event: SessionBindingUpdatedEvent) -> bool:
        event = revalidated(event)
        if not isinstance(event, SessionBindingUpdatedEvent):
            raise ValueError("Binding update requires a SessionBindingUpdatedEvent")
        if event.session_id != session_id:
            raise ValueError("Binding update belongs to another Session")
        with self._transaction() as connection:
            if not connection.execute(
                "SELECT 1 FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone():
                raise SessionNotFoundError(f"Unknown Session: {session_id}")
            existing = connection.execute(
                "SELECT data FROM history WHERE session_id=? AND event_id=?",
                (session_id, event.event_id),
            ).fetchone()
            if existing is not None:
                accepted = decode_event(existing["data"])
                if isinstance(accepted, SessionBindingUpdatedEvent) and encode_event(
                    accepted
                ) == encode_event(event):
                    return False
                raise ValueError("Event identity is already used by a different Event")
            session = self._session(connection, session_id)
            session.accept(event)
            position = connection.execute(
                "SELECT COALESCE(MAX(position), -1)+1 FROM history WHERE session_id=?",
                (session_id,),
            ).fetchone()[0]
            connection.execute(
                "INSERT INTO history VALUES (?, ?, ?, ?, ?)",
                (
                    session_id,
                    position,
                    event.event_id,
                    encode_event(event),
                    self.now().isoformat(),
                ),
            )
            return True

    async def fork_session(
        self,
        *,
        source_session_id: str,
        target_session_id: str | None = None,
        up_to_sequence: int | None = None,
        metadata: dict[str, Json] | None = None,
        request_id: str | None = None,
    ) -> ForkResult:
        nonblank(source_session_id, "source session identity")
        if target_session_id is not None:
            nonblank(target_session_id, "target session identity")
        if request_id is not None:
            nonblank(request_id, "request identity")
        requested_metadata: dict[str, Json] = {} if metadata is None else metadata
        if not isinstance(requested_metadata, dict):
            raise ValueError("Fork target metadata must be a JSON object")
        finite_json(requested_metadata)

        with self._transaction() as connection:
            if request_id is not None:
                existing = connection.execute(
                    "SELECT source_session_id, target_session_id, fork_sequence, "
                    "requested_sequence, metadata FROM fork_requests WHERE request_id=?",
                    (request_id,),
                ).fetchone()
                if existing is not None:
                    same_source = existing["source_session_id"] == source_session_id
                    same_target = (
                        target_session_id is None
                        or existing["target_session_id"] == target_session_id
                    )
                    same_seq = existing["requested_sequence"] == up_to_sequence
                    same_meta = json_equal(json.loads(existing["metadata"]), requested_metadata)
                    if same_source and same_target and same_seq and same_meta:
                        return ForkResult(
                            session_id=existing["target_session_id"],
                            created=False,
                            fork_sequence=int(existing["fork_sequence"]),
                        )
                    raise InputRejectedError(
                        f"Fork request_id {request_id!r} was already used with different parameters"
                    )

            source_history = self._history(connection, source_session_id)
            if not source_history:
                raise SessionNotFoundError(f"Unknown Session: {source_session_id}")

            resolved_target_id = new_id() if target_session_id is None else target_session_id
            if connection.execute(
                "SELECT 1 FROM sessions WHERE session_id=?", (resolved_target_id,)
            ).fetchone():
                raise SessionAlreadyExistsError(f"Session already exists: {resolved_target_id}")

            existing_event_ids = {entry.event.event_id for entry in source_history}
            fork_event_id = (
                f"fork:{request_id}"
                if request_id is not None and f"fork:{request_id}" not in existing_event_ids
                else new_id()
            )
            now = self.now()
            resolved_sequence, forked_entries = prepare_fork_history(
                source_history=source_history,
                source_session_id=source_session_id,
                target_session_id=resolved_target_id,
                up_to_sequence=up_to_sequence,
                metadata=metadata,
                recorded_at=now,
                fork_event_id=fork_event_id,
            )

            connection.execute("INSERT INTO sessions(session_id) VALUES (?)", (resolved_target_id,))
            connection.executemany(
                "INSERT INTO history VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        resolved_target_id,
                        entry.index,
                        entry.event.event_id,
                        encode_event(entry.event),
                        entry.recorded_at.isoformat(),
                    )
                    for entry in forked_entries
                ],
            )
            if request_id is not None:
                connection.execute(
                    "INSERT INTO fork_requests("
                    "request_id, source_session_id, target_session_id, "
                    "fork_sequence, requested_sequence, metadata, created_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        request_id,
                        source_session_id,
                        resolved_target_id,
                        resolved_sequence,
                        up_to_sequence,
                        json.dumps(requested_metadata, allow_nan=False, sort_keys=True),
                        now.isoformat(),
                    ),
                )
            return ForkResult(
                session_id=resolved_target_id,
                created=True,
                fork_sequence=resolved_sequence,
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

    def release_stale_leases(self) -> int:
        """Clear execution leases left behind by a previously crashed local daemon process."""
        if not self.path.exists():
            return 0
        with self._transaction() as connection:
            if not self._table_exists(connection, "sessions"):
                return 0
            cursor = connection.execute(
                "UPDATE sessions SET owner=NULL, lease_until=NULL WHERE owner IS NOT NULL"
            )
            return int(cursor.rowcount or 0)

    @staticmethod
    def _sibling_tool_source(session: Session, call_id: str) -> str | None:
        call = session.calls.get(call_id)
        if not isinstance(call, ToolCall):
            return None
        origin = call.request.origin
        if origin is None or (origin.status, origin.point) != ("completed", "result"):
            return None
        return origin.call_id

    @staticmethod
    def _sync_inflight_head(connection: sqlite3.Connection, session_id: str) -> str | None:
        head = connection.execute(
            "SELECT call_id FROM inflight_calls WHERE session_id=? ORDER BY position LIMIT 1",
            (session_id,),
        ).fetchone()
        call_id = head["call_id"] if head is not None else None
        connection.execute(
            "UPDATE sessions SET inflight_call_id=? WHERE session_id=?",
            (call_id, session_id),
        )
        return call_id

    @staticmethod
    def _turn(connection: sqlite3.Connection, session_id: str) -> TurnState | None:
        row = connection.execute(
            "SELECT turn_id, operations, inflight_call_id, exhausted "
            "FROM sessions WHERE session_id=?",
            (session_id,),
        ).fetchone()
        if row is None or row["turn_id"] is None:
            return None
        inflight_rows = connection.execute(
            "SELECT call_id FROM inflight_calls WHERE session_id=? ORDER BY position",
            (session_id,),
        ).fetchall()
        inflight_ids = tuple(item["call_id"] for item in inflight_rows)
        if not inflight_ids and row["inflight_call_id"] is not None:
            inflight_ids = (row["inflight_call_id"],)
        return TurnState(
            turn_id=row["turn_id"],
            operations=row["operations"],
            inflight_call_id=inflight_ids[0] if inflight_ids else None,
            inflight_call_ids=inflight_ids,
            exhausted=bool(row["exhausted"]),
        )

    async def read_turn(self, *, session_id: str) -> TurnState | None:
        with self._read() as connection:
            return self._turn(connection, session_id)

    async def begin_turn(self, *, session_id: str, owner: str) -> TurnState:
        with self._transaction() as connection:
            self._fence(connection, session_id, owner)
            row = connection.execute(
                "SELECT idle FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            turn = self._turn(connection, session_id)
            fresh = (
                turn is not None
                and not turn.inflight_call_ids
                and (turn.exhausted or (row is not None and row["idle"]))
                and self._has_unconsumed_inbox(connection, session_id)
            )
            if turn is None or fresh:
                turn = TurnState(turn_id=new_id())
                connection.execute("DELETE FROM inflight_calls WHERE session_id=?", (session_id,))
                connection.execute(
                    "UPDATE sessions SET turn_id=?, operations=0, inflight_call_id=NULL, "
                    "exhausted=0, idle=0 WHERE session_id=?",
                    (turn.turn_id, session_id),
                )
            connection.execute("UPDATE sessions SET idle=0 WHERE session_id=?", (session_id,))
            return turn

    async def begin_operation(
        self, *, session_id: str, owner: str, call_id: str, expected_next_index: int
    ) -> None:
        with self._transaction() as connection:
            self._fence(connection, session_id, owner)
            session = self._session(connection, session_id)
            if session.version != expected_next_index:
                raise SessionVersionConflictError("Invocation requires a fresh Session decision")
            turn = self._turn(connection, session_id)
            if turn is None or turn.exhausted or call_id not in session.calls:
                raise ValueError("An advancement requires an eligible turn and accepted Call")
            call = session.call(call_id)
            if call.attempt_failure is not None:
                has_response = (
                    connection.execute(
                        "SELECT 1 FROM inbox WHERE session_id=? AND call_id=? "
                        "AND state!='consumed' LIMIT 1",
                        (session_id, call_id),
                    ).fetchone()
                    is not None
                )
                evidence = self._read_execution(connection, session_id, call_id)
                report_available = has_response or (
                    evidence is not None and evidence.state == "completed"
                )
                if not report_available and (
                    call.retry is None or self.now() < call.retry.retry_at
                ):
                    raise ValueError("A failed attempt requires a due retry arrangement")
            if call_id in turn.inflight_call_ids:
                return
            if turn.inflight_call_ids:
                source = self._sibling_tool_source(session, call_id)
                if source is None or any(
                    self._sibling_tool_source(session, existing_id) != source
                    for existing_id in turn.inflight_call_ids
                ):
                    raise ValueError("Recover the current advancement before starting another")
            if turn.operations >= session.config.max_operations_per_run:
                raise ValueError("The turn budget is exhausted")
            position = connection.execute(
                "SELECT COALESCE(MAX(position), -1)+1 FROM inflight_calls WHERE session_id=?",
                (session_id,),
            ).fetchone()[0]
            connection.execute(
                "INSERT INTO inflight_calls(session_id, call_id, position) VALUES (?, ?, ?)",
                (session_id, call_id, position),
            )
            connection.execute(
                "UPDATE sessions SET operations=operations+1, idle=0 WHERE session_id=?",
                (session_id,),
            )
            self._sync_inflight_head(connection, session_id)
            self._ready(connection, session_id, True)

    async def finish_operation(self, *, session_id: str, owner: str, call_id: str) -> None:
        with self._transaction() as connection:
            self._fence(connection, session_id, owner)
            turn = self._turn(connection, session_id)
            if turn is None:
                raise ValueError("Advancement does not match the durable turn")
            if call_id in turn.inflight_call_ids:
                connection.execute(
                    "DELETE FROM inflight_calls WHERE session_id=? AND call_id=?",
                    (session_id, call_id),
                )
                self._sync_inflight_head(connection, session_id)
                return
            if not turn.inflight_call_ids:
                return
            session = self._session(connection, session_id)
            source = self._sibling_tool_source(session, call_id)
            if source is None or any(
                self._sibling_tool_source(session, existing_id) != source
                for existing_id in turn.inflight_call_ids
            ):
                raise ValueError("Advancement does not match the durable turn")

    @staticmethod
    def _has_unconsumed_inbox(connection: sqlite3.Connection, session_id: str) -> bool:
        return (
            connection.execute(
                "SELECT 1 FROM inbox WHERE session_id=? AND state!='consumed' LIMIT 1",
                (session_id,),
            ).fetchone()
            is not None
        )

    async def mark_idle(self, *, session_id: str, owner: str) -> None:
        with self._transaction() as connection:
            self._fence(connection, session_id, owner)
            self._ready(connection, session_id, self._has_unconsumed_inbox(connection, session_id))
            connection.execute("UPDATE sessions SET idle=1 WHERE session_id=?", (session_id,))

    async def pending_sessions(self) -> tuple[str, ...]:
        with self._read(snapshot=True) as connection:
            ready = []
            for row in connection.execute("SELECT session_id, ready FROM sessions"):
                session_id = row["session_id"]
                turn = self._turn(connection, session_id)
                if self._has_unconsumed_inbox(connection, session_id) or (
                    row["ready"] and (turn is None or not turn.exhausted)
                ):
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
                    ) or any(
                        not call.finished
                        and not call.waiting
                        and call.retry is not None
                        and call.retry.retry_at <= self.now()
                        for call in session.calls.values()
                    ):
                        ready.append(session_id)
            return tuple(ready)

    @staticmethod
    def _pending_inputs(connection: sqlite3.Connection, session_id: str) -> tuple[Event, ...]:
        rows = connection.execute(
            "SELECT data FROM inbox WHERE session_id=? AND call_id IS NULL AND state!='consumed' "
            "ORDER BY position",
            (session_id,),
        )
        return tuple(decode_event(row["data"]) for row in rows)

    async def pending_inputs(self, *, session_id: str) -> tuple[Event, ...]:
        with self._read() as connection:
            return self._pending_inputs(connection, session_id)

    def _insert_input(self, connection: sqlite3.Connection, event: Event) -> None:
        history_position = connection.execute(
            "SELECT COALESCE(MAX(position), -1)+1 FROM history WHERE session_id=?",
            (event.session_id,),
        ).fetchone()[0]
        connection.execute(
            "INSERT INTO history VALUES (?, ?, ?, ?, ?)",
            (
                event.session_id,
                history_position,
                event.event_id,
                encode_event(event),
                self.now().isoformat(),
            ),
        )
        position = connection.execute(
            "SELECT COALESCE(MAX(position), -1)+1 FROM inbox WHERE session_id=?",
            (event.session_id,),
        ).fetchone()[0]
        connection.execute(
            "INSERT INTO inbox(session_id, identity, call_id, position, data) "
            "VALUES (?, ?, NULL, ?, ?)",
            (event.session_id, event.event_id, position, encode_event(event)),
        )
        SqliteStore._ready(connection, event.session_id, True)

    @staticmethod
    def _insert_response(
        connection: sqlite3.Connection, session_id: str, identity: str, report: Report
    ) -> None:
        position = connection.execute(
            "SELECT COALESCE(MAX(position), -1)+1 FROM inbox WHERE session_id=?",
            (session_id,),
        ).fetchone()[0]
        connection.execute(
            "INSERT INTO inbox(session_id, identity, call_id, position, data) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, identity, report.call_id, position, encode_report(report)),
        )
        SqliteStore._ready(connection, session_id, True)

    @staticmethod
    def _ready(connection: sqlite3.Connection, session_id: str, ready: bool) -> None:
        connection.execute(
            "UPDATE sessions SET ready=? WHERE session_id=?",
            (int(ready), session_id),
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
                UserInputEvent | ResumeRequestedEvent | ExternalInputEvent,
            ):
                raise InputRejectedError("Only Input events can enter the input inbox")
            existing = connection.execute(
                "SELECT call_id, data FROM inbox WHERE session_id=? AND identity=?",
                (session_id, item.event_id),
            ).fetchone()
            if existing is not None:
                if existing["call_id"] is not None:
                    raise InputRejectedError(
                        "Event identity is already occupied by a different input"
                    )
                accepted = decode_event(existing["data"])
                if (
                    isinstance(item, ExternalInputEvent) or isinstance(accepted, ExternalInputEvent)
                ) and (type(accepted) is not type(item) or not json_equal(accepted, item)):
                    raise InputRejectedError(
                        "Event identity is already occupied by a different input"
                    )
                return Admission(created=False, item=accepted)
            session = self._session(connection, session_id)
            try:
                session.accept(item)
            except ValueError as error:
                raise InputRejectedError(str(error)) from error
            self._insert_input(connection, item)
            return Admission(created=True, item=item)

    async def update_pending_input(
        self,
        *,
        session_id: str,
        event_id: str,
        content: str,
        content_blocks: tuple[ContentBlock, ...] | None = None,
    ) -> Event:
        with self._transaction() as connection:
            self._session(connection, session_id)
            row = connection.execute(
                "SELECT state, call_id, data FROM inbox WHERE session_id=? AND identity=?",
                (session_id, event_id),
            ).fetchone()
            if row is None:
                raise PendingInputNotFoundError(f"Unknown inbox input: {event_id}")
            if row["call_id"] is not None or row["state"] != "pending":
                raise InputAlreadyConsumedError(
                    "Input has already been consumed by the execution loop"
                )
            existing = decode_event(row["data"])
            if not isinstance(existing, UserInputEvent):
                raise InputRejectedError("Only UserInputEvent inbox entries can be updated")
            try:
                updated = revalidated(
                    replace(
                        existing,
                        content=content,
                        content_blocks=(
                            existing.content_blocks if content_blocks is None else content_blocks
                        ),
                    )
                )
            except ValueError as error:
                raise InputRejectedError(str(error)) from error
            encoded = encode_event(updated)
            connection.execute(
                "UPDATE inbox SET data=? WHERE session_id=? AND identity=? AND state='pending'",
                (encoded, session_id, event_id),
            )
            connection.execute(
                "UPDATE history SET data=? WHERE session_id=? AND event_id=?",
                (encoded, session_id, event_id),
            )
            return updated

    async def delete_pending_input(self, *, session_id: str, event_id: str) -> Event:
        with self._transaction() as connection:
            self._session(connection, session_id)
            row = connection.execute(
                "SELECT state, call_id, data FROM inbox WHERE session_id=? AND identity=?",
                (session_id, event_id),
            ).fetchone()
            if row is None:
                raise PendingInputNotFoundError(f"Unknown inbox input: {event_id}")
            if row["call_id"] is not None or row["state"] != "pending":
                raise InputAlreadyConsumedError(
                    "Input has already been consumed by the execution loop"
                )
            existing = decode_event(row["data"])
            if not isinstance(existing, UserInputEvent):
                raise InputRejectedError("Only UserInputEvent inbox entries can be deleted")
            history_row = connection.execute(
                "SELECT position FROM history WHERE session_id=? AND event_id=?",
                (session_id, event_id),
            ).fetchone()
            connection.execute(
                "DELETE FROM inbox WHERE session_id=? AND identity=? AND state='pending'",
                (session_id, event_id),
            )
            if history_row is not None:
                deleted_position = int(history_row["position"])
                connection.execute(
                    "DELETE FROM history WHERE session_id=? AND event_id=?",
                    (session_id, event_id),
                )
                # Two-step compaction avoids transient UNIQUE(session_id, position) collisions.
                connection.execute(
                    "UPDATE history SET position = -(position - 1) "
                    "WHERE session_id=? AND position > ?",
                    (session_id, deleted_position),
                )
                connection.execute(
                    "UPDATE history SET position = -position WHERE session_id=? AND position < 0",
                    (session_id,),
                )
            session_after = self._session(connection, session_id)
            self._ready(
                connection,
                session_id,
                self._has_unconsumed_inbox(connection, session_id) or not session_after.quiescent,
            )
            return existing

    async def admit_response(
        self, *, session_id: str, response: Report, response_id: str | None = None
    ) -> ResponseAdmission:
        try:
            response = revalidated(response)
        except ValueError as error:
            raise InputRejectedError(str(error)) from error
        if (
            not isinstance(response, ModelResponse | ToolResponse)
            or response.session_id != session_id
        ):
            raise InputRejectedError("Report belongs to another Session")
        identity = new_id() if response_id is None else response_id
        try:
            nonblank(identity, "response_id")
        except ValueError as error:
            raise InputRejectedError(str(error)) from error
        with self._transaction() as connection:
            return self._admit_report(connection, session_id, response, self.now(), identity)

    def _admit_report(
        self,
        connection: sqlite3.Connection,
        session_id: str,
        report: Report,
        received_at: datetime,
        identity: str,
    ) -> ResponseAdmission:
        rows = connection.execute(
            "SELECT identity, call_id, data FROM inbox "
            "WHERE session_id=? AND (call_id=? OR identity=?)",
            (session_id, report.call_id, identity),
        ).fetchall()
        if len(rows) > 1:
            raise InputRejectedError("Report identity and Call identify different inputs")
        for row in rows:
            if row["call_id"] is None:
                raise InputRejectedError("Report identity is already occupied by another input")
            accepted = decode_report(row["data"])
            proposed = report
            if isinstance(report, ToolResponse) and isinstance(accepted, ToolResponse):
                proposed = replace(report, received_at=accepted.received_at)
            if type(report) is not type(accepted) or not json_equal(proposed, accepted):
                raise InputRejectedError("Conflicting report for an existing execution")
            return ResponseAdmission(created=False, response_id=row["identity"], response=accepted)
        session = self._session(connection, session_id)
        call = session.calls.get(report.call_id)
        if call is None or call.finished:
            raise InputRejectedError("Report has no unfinished Call")
        if isinstance(report, ToolResponse):
            execution = self._read_execution(connection, session_id, report.call_id)
            if execution is not None and execution.state == "completed":
                if execution.outcome != report.outcome or not json_equal(
                    execution.result, report.result
                ):
                    raise InputRejectedError("Receipt contradicts the recorded tool effect")
                if execution.received_at is None:
                    raise ValueError("Completed tool effect lacks its durable report time")
                received_at = execution.received_at
        accepted = (
            replace(report, received_at=received_at) if isinstance(report, ToolResponse) else report
        )
        try:
            session.validate_report(accepted)
        except ValueError as error:
            raise InputRejectedError(str(error)) from error
        self._insert_response(connection, session_id, identity, accepted)
        return ResponseAdmission(created=True, response_id=identity, response=accepted)

    async def read_response(self, *, session_id: str, call_id: str) -> Report | None:
        with self._read() as connection:
            row = connection.execute(
                "SELECT data FROM inbox WHERE session_id=? AND call_id=?", (session_id, call_id)
            ).fetchone()
            if row is None:
                return None
            return decode_report(row["data"])

    @staticmethod
    def _has_pending_receipt(connection: sqlite3.Connection, session_id: str, call_id: str) -> bool:
        return (
            connection.execute(
                "SELECT 1 FROM inbox WHERE session_id=? AND call_id=? AND state='pending' LIMIT 1",
                (session_id, call_id),
            ).fetchone()
            is not None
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
            admission = self._admit_report(
                connection,
                session_id,
                response,
                self.now(),
                new_id(),
            )
            connection.execute(
                "UPDATE inbox SET state='staged' WHERE session_id=? AND identity=?",
                (session_id, admission.response_id),
            )
            return StagedResult(
                result_id=admission.response_id,
                response=admission.response,
                created=admission.created,
            )

    @staticmethod
    def _staged(
        connection: sqlite3.Connection, session_id: str, call_id: str
    ) -> StagedResult | None:
        row = connection.execute(
            "SELECT identity, data FROM inbox WHERE session_id=? AND call_id=? AND state='staged'",
            (session_id, call_id),
        ).fetchone()
        if row is None:
            return None
        return StagedResult(result_id=row["identity"], response=decode_report(row["data"]))

    async def staged_result(
        self, *, session_id: str, call_id: str, owner: str, lease_seconds: float
    ) -> StagedResult | None:
        with self._transaction() as connection:
            self._fence(connection, session_id, owner, lease_seconds)
            return self._staged(connection, session_id, call_id)

    @staticmethod
    def _matches_report(result: FinalResultEvent, report: Report) -> bool:
        return json_equal(
            result,
            replace(
                report.final_result(),
                event_id=result.event_id,
                causation_id=result.causation_id,
                correlation_id=result.correlation_id,
                dependencies=result.dependencies,
            ),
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
        consume_inputs: tuple[str, ...] = (),
    ) -> None:
        events = tuple(revalidated(event) for event in events)
        with self._transaction() as connection:
            self._fence(connection, session_id, owner, lease_seconds)
            session = self._session(connection, session_id)
            if len(session.history) != expected_next_index:
                raise SessionVersionConflictError("Session history changed before commitment")
            session.accept(*events)
            for identity in consume_inputs:
                row = connection.execute(
                    "SELECT data FROM inbox WHERE session_id=? AND identity=? "
                    "AND call_id IS NULL AND state='pending'",
                    (session_id, identity),
                ).fetchone()
                if row is None:
                    raise ValueError("Input disposition requires a pending ordinary input")
                connection.execute(
                    "UPDATE inbox SET state='consumed' WHERE session_id=? AND identity=?",
                    (session_id, identity),
                )
            consumed = None
            if consume_result is not None:
                row = connection.execute(
                    "SELECT call_id FROM inbox "
                    "WHERE session_id=? AND identity=? AND state='staged'",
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
                transforms = [
                    event
                    for event in events
                    if isinstance(event, CallReportTransformedEvent)
                    and event.call_id == row["call_id"]
                ]
                expected_report = (
                    transforms[-1].report
                    if transforms
                    else (consumed.response if consumed is not None else None)
                )
                if (
                    consumed is None
                    or expected_report is None
                    or len(finals) != 1
                    or (
                        isinstance(consumed.response, ToolResponse)
                        and (
                            not isinstance(expected_report, ToolResponse)
                            or expected_report.received_at != consumed.response.received_at
                        )
                    )
                    or not self._matches_report(finals[0], expected_report)
                ):
                    raise ValueError("Final commitment disagrees with the staged report")
            cancelled = any(isinstance(event, TurnCancelledEvent) for event in events)
            for offset, event in enumerate(events):
                if isinstance(event, FinalResultEvent) and not cancelled:
                    staged = self._staged(connection, session_id, event.call_id)
                    if staged is None and self._has_pending_receipt(
                        connection, session_id, event.call_id
                    ):
                        raise ReceiptPendingError("An admitted receipt must be staged first")
                    if staged is not None and staged.result_id != consume_result:
                        raise ValueError(
                            "Final result must acknowledge its staged report atomically"
                        )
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
            if consumed is not None:
                connection.execute(
                    "UPDATE inbox SET state='consumed' WHERE session_id=? AND identity=?",
                    (session_id, consumed.result_id),
                )
            if cancelled:
                connection.execute(
                    "UPDATE inbox SET state='consumed' "
                    "WHERE session_id=? AND call_id IS NOT NULL AND state IN ('pending', 'staged')",
                    (session_id,),
                )
                connection.execute(
                    "DELETE FROM inflight_calls WHERE session_id=?",
                    (session_id,),
                )
                self._sync_inflight_head(connection, session_id)
                connection.execute(
                    "UPDATE sessions SET exhausted=0 WHERE session_id=?",
                    (session_id,),
                )
            turn = self._turn(connection, session_id)
            if turn is not None:
                cleared = {
                    inflight_id
                    for inflight_id in turn.inflight_call_ids
                    if any(
                        (
                            isinstance(event, FinalResultEvent | CallAttemptFailedEvent)
                            and event.call_id == inflight_id
                        )
                        or (
                            isinstance(event, CallRequestEvent)
                            and event.origin is not None
                            and event.origin.status != "completed"
                            and event.origin.call_id == inflight_id
                        )
                        for event in events
                    )
                }
                if cleared:
                    for inflight_id in cleared:
                        connection.execute(
                            "DELETE FROM inflight_calls WHERE session_id=? AND call_id=?",
                            (session_id, inflight_id),
                        )
                    self._sync_inflight_head(connection, session_id)
                    turn = self._turn(connection, session_id)
                for event in events:
                    if isinstance(event, TurnLimitReachedEvent):
                        if (
                            turn is None
                            or event.turn_id != turn.turn_id
                            or event.operations != turn.operations
                            or event.limit != session.config.max_operations_per_run
                            or bool(turn.inflight_call_ids)
                            or turn.exhausted
                        ):
                            raise ValueError("Limit notification disagrees with durable turn")
                        connection.execute(
                            "UPDATE sessions SET exhausted=1 WHERE session_id=?", (session_id,)
                        )
            exhausted = any(isinstance(event, TurnLimitReachedEvent) for event in events)
            self._ready(
                connection,
                session_id,
                (not exhausted and not cancelled)
                or bool(self._pending_inputs(connection, session_id)),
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
        with self._read() as connection:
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
            if self._has_pending_receipt(connection, session_id, request.call_id):
                raise ReceiptPendingError("An admitted receipt supersedes tool execution")
            row = connection.execute(
                "SELECT state FROM executions WHERE session_id=? AND call_id=?",
                (session_id, request.call_id),
            ).fetchone()
            if row is not None and row["state"] == "completed":
                result = self._read_execution(connection, session_id, request.call_id)
                if result is None:
                    raise ValueError("Missing completed execution")
                return result
            connection.execute(
                "INSERT INTO executions(session_id, call_id, owner, state) "
                "VALUES (?, ?, ?, 'claimed') ON CONFLICT(session_id, call_id) "
                "DO UPDATE SET owner=excluded.owner",
                (session_id, request.call_id, owner),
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
            row = connection.execute(
                "SELECT data FROM inbox WHERE session_id=? AND call_id=? AND state!='consumed'",
                (session_id, request.call_id),
            ).fetchone()
            stored = decode_report(row["data"]) if row is not None else None
            receipt = stored if isinstance(stored, ToolResponse) else None
            if receipt is not None and (
                receipt.outcome != outcome or not json_equal(receipt.result, result)
            ):
                raise InputRejectedError("Tool output contradicts an admitted receipt")
            instant = self.now() if receipt is None else receipt.received_at
            if instant is None:
                raise ValueError("An admitted tool report lacks its durable receipt time")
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
