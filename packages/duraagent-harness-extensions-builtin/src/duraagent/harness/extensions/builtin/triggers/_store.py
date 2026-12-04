"""SQLite durable storage for namespace-partitioned triggers and fire deduplication."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

from ._models import (
    DEFAULT_SIGNATURE_HEADER,
    MisfirePolicy,
    TriggerAlreadyExistsError,
    TriggerDefinition,
    TriggerFireRecord,
    TriggerFireStatus,
    TriggerKind,
    TriggerNotFoundError,
    TriggerStatus,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS triggers (
    namespace TEXT NOT NULL,
    trigger_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    status TEXT NOT NULL,
    event_name TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    cron TEXT,
    timezone TEXT NOT NULL,
    interval_seconds REAL,
    run_at TEXT,
    misfire_policy TEXT NOT NULL,
    webhook_secret TEXT,
    signature_header TEXT NOT NULL,
    next_fire_at TEXT,
    last_fired_at TEXT,
    fire_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (namespace, trigger_id)
);

CREATE INDEX IF NOT EXISTS idx_triggers_due
    ON triggers (namespace, status, next_fire_at)
    WHERE status = 'active' AND next_fire_at IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_triggers_session
    ON triggers (namespace, session_id);

CREATE TABLE IF NOT EXISTS trigger_fires (
    namespace TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    fire_id TEXT NOT NULL,
    trigger_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    source TEXT NOT NULL,
    event_name TEXT NOT NULL,
    scheduled_for TEXT,
    fired_at TEXT NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    PRIMARY KEY (namespace, idempotency_key)
);

CREATE INDEX IF NOT EXISTS idx_trigger_fires_trigger
    ON trigger_fires (namespace, trigger_id, fired_at DESC);
"""


def _format_ts(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def _parse_ts(value: str | None) -> datetime | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _row_to_trigger(row: sqlite3.Row) -> TriggerDefinition:
    return TriggerDefinition(
        trigger_id=row["trigger_id"],
        namespace=row["namespace"],
        session_id=row["session_id"],
        kind=row["kind"],
        name=row["name"],
        status=row["status"],
        event_name=row["event_name"],
        payload=json.loads(row["payload_json"]),
        cron=row["cron"],
        timezone=row["timezone"],
        interval_seconds=row["interval_seconds"],
        run_at=_parse_ts(row["run_at"]),
        misfire_policy=row["misfire_policy"],
        webhook_secret=row["webhook_secret"],
        signature_header=row["signature_header"] or DEFAULT_SIGNATURE_HEADER,
        next_fire_at=_parse_ts(row["next_fire_at"]),
        last_fired_at=_parse_ts(row["last_fired_at"]),
        fire_count=int(row["fire_count"]),
        created_at=_parse_ts(row["created_at"]) or datetime.now(UTC),
        updated_at=_parse_ts(row["updated_at"]) or datetime.now(UTC),
    )


def _row_to_fire(row: sqlite3.Row) -> TriggerFireRecord:
    return TriggerFireRecord(
        fire_id=row["fire_id"],
        trigger_id=row["trigger_id"],
        namespace=row["namespace"],
        session_id=row["session_id"],
        idempotency_key=row["idempotency_key"],
        event_id=row["event_id"],
        source=row["source"],
        event_name=row["event_name"],
        scheduled_for=_parse_ts(row["scheduled_for"]),
        fired_at=_parse_ts(row["fired_at"]) or datetime.now(UTC),
        status=row["status"],
        error=row["error"],
    )


class SqliteTriggerStore:
    """Durable SQLite store for trigger definitions, fire logs, and deduplication keys."""

    def __init__(self, location: Path | str) -> None:
        self._location = str(location)
        self._is_memory = self._location == ":memory:"
        self._lock = threading.RLock()
        self._connection: sqlite3.Connection | None = None

    @property
    def location(self) -> str:
        return self._location

    def _connect(self) -> sqlite3.Connection:
        if self._connection is not None:
            return self._connection
        if not self._is_memory:
            path = Path(self._location).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(path), check_same_thread=False, timeout=30.0)
            conn.execute("PRAGMA journal_mode=WAL")
        else:
            conn = sqlite3.connect(":memory:", check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=30000")
        self._connection = conn
        return conn

    def initialize(self) -> None:
        with self._lock:
            conn = self._connect()
            conn.executescript(_SCHEMA)
            conn.commit()

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def create_trigger(self, trigger: TriggerDefinition) -> TriggerDefinition:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO triggers (
                        namespace, trigger_id, session_id, kind, name, status,
                        event_name, payload_json, cron, timezone, interval_seconds,
                        run_at, misfire_policy, webhook_secret, signature_header,
                        next_fire_at, last_fired_at, fire_count, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trigger.namespace,
                        trigger.trigger_id,
                        trigger.session_id,
                        trigger.kind,
                        trigger.name,
                        trigger.status,
                        trigger.event_name,
                        json.dumps(trigger.payload, allow_nan=False),
                        trigger.cron,
                        trigger.timezone,
                        trigger.interval_seconds,
                        _format_ts(trigger.run_at),
                        trigger.misfire_policy,
                        trigger.webhook_secret,
                        trigger.signature_header,
                        _format_ts(trigger.next_fire_at),
                        _format_ts(trigger.last_fired_at),
                        trigger.fire_count,
                        _format_ts(trigger.created_at),
                        _format_ts(trigger.updated_at),
                    ),
                )
                conn.commit()
            except sqlite3.IntegrityError as error:
                conn.rollback()
                raise TriggerAlreadyExistsError(
                    f"Trigger {trigger.trigger_id!r} already exists in namespace "
                    f"{trigger.namespace!r}"
                ) from error
            return trigger

    def get_trigger(self, *, namespace: str, trigger_id: str) -> TriggerDefinition:
        with self._lock:
            conn = self._connect()
            row = conn.execute(
                "SELECT * FROM triggers WHERE namespace = ? AND trigger_id = ?",
                (namespace, trigger_id),
            ).fetchone()
            if row is None:
                raise TriggerNotFoundError(
                    f"Unknown trigger {trigger_id!r} in namespace {namespace!r}"
                )
            return _row_to_trigger(row)

    def list_triggers(
        self,
        *,
        namespace: str,
        session_id: str | None = None,
        kind: TriggerKind | None = None,
        status: TriggerStatus | None = None,
    ) -> tuple[TriggerDefinition, ...]:
        clauses = ["namespace = ?"]
        params: list[object] = [namespace]
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        query = (
            f"SELECT * FROM triggers WHERE {' AND '.join(clauses)} "
            "ORDER BY created_at ASC, trigger_id ASC"
        )
        with self._lock:
            conn = self._connect()
            rows = conn.execute(query, tuple(params)).fetchall()
            return tuple(_row_to_trigger(row) for row in rows)

    def update_trigger_state(
        self,
        *,
        namespace: str,
        trigger_id: str,
        status: TriggerStatus,
        next_fire_at: datetime | None,
        updated_at: datetime,
        last_fired_at: datetime | object | None = ...,
        increment_fire_count: int = 0,
    ) -> TriggerDefinition:
        with self._lock:
            conn = self._connect()
            if last_fired_at is ...:
                cursor = conn.execute(
                    """
                    UPDATE triggers
                    SET status = ?, next_fire_at = ?, fire_count = fire_count + ?, updated_at = ?
                    WHERE namespace = ? AND trigger_id = ?
                    """,
                    (
                        status,
                        _format_ts(next_fire_at),
                        increment_fire_count,
                        _format_ts(updated_at),
                        namespace,
                        trigger_id,
                    ),
                )
            else:
                cursor = conn.execute(
                    """
                    UPDATE triggers
                    SET status = ?, next_fire_at = ?, last_fired_at = ?,
                        fire_count = fire_count + ?, updated_at = ?
                    WHERE namespace = ? AND trigger_id = ?
                    """,
                    (
                        status,
                        _format_ts(next_fire_at),
                        _format_ts(last_fired_at if isinstance(last_fired_at, datetime) else None),
                        increment_fire_count,
                        _format_ts(updated_at),
                        namespace,
                        trigger_id,
                    ),
                )
            if cursor.rowcount == 0:
                conn.rollback()
                raise TriggerNotFoundError(
                    f"Unknown trigger {trigger_id!r} in namespace {namespace!r}"
                )
            conn.commit()
            return self.get_trigger(namespace=namespace, trigger_id=trigger_id)

    def delete_trigger(self, *, namespace: str, trigger_id: str) -> bool:
        with self._lock:
            conn = self._connect()
            cursor = conn.execute(
                "DELETE FROM triggers WHERE namespace = ? AND trigger_id = ?",
                (namespace, trigger_id),
            )
            conn.commit()
            return cursor.rowcount > 0

    def list_due_triggers(
        self,
        *,
        namespace: str,
        now: datetime,
    ) -> tuple[TriggerDefinition, ...]:
        with self._lock:
            conn = self._connect()
            rows = conn.execute(
                """
                SELECT * FROM triggers
                WHERE namespace = ?
                  AND status = 'active'
                  AND kind IN ('cron', 'interval', 'once')
                  AND next_fire_at IS NOT NULL
                  AND next_fire_at <= ?
                ORDER BY next_fire_at ASC, trigger_id ASC
                """,
                (namespace, _format_ts(now)),
            ).fetchall()
            return tuple(_row_to_trigger(row) for row in rows)

    def try_claim_fire(self, record: TriggerFireRecord) -> tuple[bool, TriggerFireRecord]:
        """Atomically insert a fire record for ``(namespace, idempotency_key)``.

        Returns ``(True, record)`` when newly claimed or ``(False, existing_record)``
        when the idempotency key has already been recorded.
        """
        with self._lock:
            conn = self._connect()
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO trigger_fires (
                    namespace, idempotency_key, fire_id, trigger_id, session_id,
                    event_id, source, event_name, scheduled_for, fired_at, status, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.namespace,
                    record.idempotency_key,
                    record.fire_id,
                    record.trigger_id,
                    record.session_id,
                    record.event_id,
                    record.source,
                    record.event_name,
                    _format_ts(record.scheduled_for),
                    _format_ts(record.fired_at),
                    record.status,
                    record.error,
                ),
            )
            conn.commit()
            if cursor.rowcount == 1:
                return True, record
            row = conn.execute(
                "SELECT * FROM trigger_fires WHERE namespace = ? AND idempotency_key = ?",
                (record.namespace, record.idempotency_key),
            ).fetchone()
            assert row is not None
            return False, _row_to_fire(row)

    def release_fire_claim(self, *, namespace: str, idempotency_key: str) -> None:
        """Remove a claimed fire record when delivery failed before reaching the Runtime."""
        with self._lock:
            conn = self._connect()
            conn.execute(
                "DELETE FROM trigger_fires WHERE namespace = ? AND idempotency_key = ?",
                (namespace, idempotency_key),
            )
            conn.commit()

    def update_fire_status(
        self,
        *,
        namespace: str,
        idempotency_key: str,
        status: TriggerFireStatus,
        error: str | None = None,
    ) -> None:
        with self._lock:
            conn = self._connect()
            conn.execute(
                """
                UPDATE trigger_fires
                SET status = ?, error = ?
                WHERE namespace = ? AND idempotency_key = ?
                """,
                (status, error, namespace, idempotency_key),
            )
            conn.commit()

    def list_fires(
        self,
        *,
        namespace: str,
        trigger_id: str | None = None,
        limit: int = 50,
    ) -> tuple[TriggerFireRecord, ...]:
        clauses = ["namespace = ?"]
        params: list[object] = [namespace]
        if trigger_id is not None:
            clauses.append("trigger_id = ?")
            params.append(trigger_id)
        params.append(max(1, limit))
        query = (
            f"SELECT * FROM trigger_fires WHERE {' AND '.join(clauses)} "
            "ORDER BY fired_at DESC, fire_id DESC LIMIT ?"
        )
        with self._lock:
            conn = self._connect()
            rows = conn.execute(query, tuple(params)).fetchall()
            return tuple(_row_to_fire(row) for row in rows)


__all__ = ["MisfirePolicy", "SqliteTriggerStore"]
