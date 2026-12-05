"""SQLite durable store with FTS5 full-text search and strict namespace partitioning."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from duraagent.harness.domain._validation import finite_json
from duraagent.harness.extensions.api import Json

from ._models import (
    DEFAULT_RECALL_LIMIT,
    MAX_RECALL_LIMIT,
    MemoryEntry,
    MemorySearchHit,
    MemoryValidationError,
    normalize_tags,
    validate_importance,
    validate_limit,
    validate_namespace,
)

_TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    namespace TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    memory_key TEXT,
    content TEXT NOT NULL,
    tags_json TEXT NOT NULL,
    tags_text TEXT NOT NULL,
    importance REAL NOT NULL DEFAULT 0.5,
    source_session_id TEXT,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    expires_at TEXT,
    UNIQUE (namespace, memory_id)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_memories_ns_key
    ON memories (namespace, memory_key)
    WHERE memory_key IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_memories_ns_updated
    ON memories (namespace, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_memories_ns_expires
    ON memories (namespace, expires_at)
    WHERE expires_at IS NOT NULL;

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    content,
    tags_text,
    memory_key,
    content='memories',
    content_rowid='rowid',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, content, tags_text, memory_key)
    VALUES (new.rowid, new.content, new.tags_text, COALESCE(new.memory_key, ''));
END;

CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, tags_text, memory_key)
    VALUES ('delete', old.rowid, old.content, old.tags_text, COALESCE(old.memory_key, ''));
END;

CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, tags_text, memory_key)
    VALUES ('delete', old.rowid, old.content, old.tags_text, COALESCE(old.memory_key, ''));
    INSERT INTO memories_fts(rowid, content, tags_text, memory_key)
    VALUES (new.rowid, new.content, new.tags_text, COALESCE(new.memory_key, ''));
END;
"""


def _format_ts(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def _parse_ts(value: str | None) -> datetime | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _row_to_entry(row: sqlite3.Row) -> MemoryEntry:
    tags_raw = json.loads(row["tags_json"])
    metadata_raw = json.loads(row["metadata_json"])
    created_at = _parse_ts(row["created_at"]) or datetime.now(UTC)
    updated_at = _parse_ts(row["updated_at"]) or created_at
    return MemoryEntry(
        memory_id=row["memory_id"],
        namespace=row["namespace"],
        content=row["content"],
        key=row["memory_key"],
        tags=tuple(tags_raw),
        importance=float(row["importance"]),
        source_session_id=row["source_session_id"],
        metadata=metadata_raw,
        created_at=created_at,
        updated_at=updated_at,
        expires_at=_parse_ts(row["expires_at"]),
    )


def _build_fts_query(query: str) -> str | None:
    tokens: list[str] = []
    seen: set[str] = set()
    for match in _TOKEN_RE.findall(query.lower()):
        if match not in seen:
            seen.add(match)
            tokens.append(match)
    if not tokens:
        return None
    return " OR ".join(f'"{token}"*' for token in tokens[:32])


def _recency_factor(updated_at: datetime, now: datetime) -> float:
    age_seconds = max(0.0, (now - updated_at).total_seconds())
    age_days = age_seconds / 86400.0
    return 1.0 / (1.0 + age_days / 30.0)


def _score_fts_hit(
    bm25_value: float, importance: float, updated_at: datetime, now: datetime
) -> float:
    # SQLite FTS5 bm25() returns negative scores where more-negative means stronger match.
    magnitude = max(0.0, -float(bm25_value))
    relevance = magnitude / (1.0 + magnitude) if magnitude > 0.0 else 0.5
    recency = _recency_factor(updated_at, now)
    return 0.70 * relevance + 0.25 * importance + 0.05 * recency


def _score_baseline_hit(importance: float, updated_at: datetime, now: datetime) -> float:
    recency = _recency_factor(updated_at, now)
    return 0.80 * importance + 0.20 * recency


class SqliteMemoryStore:
    """Durable SQLite store for namespace-partitioned cross-session memories."""

    def __init__(
        self,
        location: Path | str,
        *,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._location = str(location)
        self._is_memory = self._location == ":memory:"
        self._now = (lambda: datetime.now(UTC)) if now is None else now
        self._lock = threading.RLock()
        self._connection: sqlite3.Connection | None = None
        self._initialized = False

    @property
    def location(self) -> str:
        return self._location

    def _current_time(self) -> datetime:
        current = self._now()
        if current.tzinfo is None:
            return current.replace(tzinfo=UTC)
        return current.astimezone(UTC)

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
            self._initialized = True

    def _ensure_initialized(self) -> sqlite3.Connection:
        conn = self._connect()
        if not self._initialized:
            conn.executescript(_SCHEMA)
            conn.commit()
            self._initialized = True
        return conn

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None
                self._initialized = False

    def remember(
        self,
        *,
        namespace: str,
        content: str,
        key: str | None = None,
        tags: Sequence[str] = (),
        importance: float = 0.5,
        source_session_id: str | None = None,
        metadata: dict[str, Json] | None = None,
        ttl_seconds: float | None = None,
        expires_at: datetime | None = None,
        memory_id: str | None = None,
    ) -> MemoryEntry:
        ns = validate_namespace(namespace)
        if not isinstance(content, str) or not content.strip():
            raise MemoryValidationError("Memory content must be a non-empty string")
        cleaned_content = content.strip()
        cleaned_key: str | None = None
        if key is not None:
            if not isinstance(key, str) or not key.strip():
                raise MemoryValidationError("Memory key must be a non-empty string or null")
            cleaned_key = key.strip()
        normalized_tags = normalize_tags(tags)
        validated_importance = validate_importance(importance)
        cleaned_metadata: dict[str, Json] = {} if metadata is None else dict(metadata)
        if not isinstance(cleaned_metadata, dict):
            raise MemoryValidationError("Memory metadata must be a JSON object")
        finite_json(cleaned_metadata)
        if ttl_seconds is not None and expires_at is not None:
            raise MemoryValidationError("Specify either ttl_seconds or expires_at, not both")

        now = self._current_time()
        resolved_expires: datetime | None = None
        if ttl_seconds is not None:
            if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float)):
                raise MemoryValidationError("ttl_seconds must be a positive number")
            ttl = float(ttl_seconds)
            if not math.isfinite(ttl) or ttl <= 0.0:
                raise MemoryValidationError("ttl_seconds must be greater than 0")
            resolved_expires = now + timedelta(seconds=ttl)
        elif expires_at is not None:
            resolved_expires = (
                expires_at.replace(tzinfo=UTC)
                if expires_at.tzinfo is None
                else expires_at.astimezone(UTC)
            )

        if memory_id is not None and (not isinstance(memory_id, str) or not memory_id.strip()):
            raise MemoryValidationError("memory_id must be a non-empty string or null")

        tags_json = json.dumps(list(normalized_tags), ensure_ascii=False)
        tags_text = " ".join(normalized_tags)
        metadata_json = json.dumps(cleaned_metadata, allow_nan=False, ensure_ascii=False)
        now_str = _format_ts(now)
        expires_str = _format_ts(resolved_expires)

        with self._lock:
            conn = self._ensure_initialized()
            existing: sqlite3.Row | None = None
            if cleaned_key is not None:
                existing = conn.execute(
                    "SELECT * FROM memories WHERE namespace = ? AND memory_key = ?",
                    (ns, cleaned_key),
                ).fetchone()
            elif memory_id is not None:
                existing = conn.execute(
                    "SELECT * FROM memories WHERE namespace = ? AND memory_id = ?",
                    (ns, memory_id.strip()),
                ).fetchone()

            if existing is not None:
                target_id = str(existing["memory_id"])
                conn.execute(
                    """
                    UPDATE memories
                    SET content = ?,
                        tags_json = ?,
                        tags_text = ?,
                        importance = ?,
                        source_session_id = ?,
                        metadata_json = ?,
                        updated_at = ?,
                        expires_at = ?
                    WHERE namespace = ? AND memory_id = ?
                    """,
                    (
                        cleaned_content,
                        tags_json,
                        tags_text,
                        validated_importance,
                        source_session_id,
                        metadata_json,
                        now_str,
                        expires_str,
                        ns,
                        target_id,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM memories WHERE namespace = ? AND memory_id = ?",
                    (ns, target_id),
                ).fetchone()
                conn.commit()
                return _row_to_entry(row)

            new_id = memory_id.strip() if memory_id is not None else f"mem-{uuid.uuid4().hex}"
            conn.execute(
                """
                INSERT INTO memories (
                    namespace, memory_id, memory_key, content, tags_json, tags_text,
                    importance, source_session_id, metadata_json, created_at, updated_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ns,
                    new_id,
                    cleaned_key,
                    cleaned_content,
                    tags_json,
                    tags_text,
                    validated_importance,
                    source_session_id,
                    metadata_json,
                    now_str,
                    now_str,
                    expires_str,
                ),
            )
            row = conn.execute(
                "SELECT * FROM memories WHERE namespace = ? AND memory_id = ?",
                (ns, new_id),
            ).fetchone()
            conn.commit()
            return _row_to_entry(row)

    def get(
        self,
        *,
        namespace: str,
        memory_id: str,
        include_expired: bool = False,
    ) -> MemoryEntry | None:
        ns = validate_namespace(namespace)
        if not isinstance(memory_id, str) or not memory_id.strip():
            raise MemoryValidationError("memory_id must be a non-empty string")
        now_str = _format_ts(self._current_time())
        with self._lock:
            conn = self._ensure_initialized()
            if include_expired:
                row = conn.execute(
                    "SELECT * FROM memories WHERE namespace = ? AND memory_id = ?",
                    (ns, memory_id.strip()),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE namespace = ? AND memory_id = ?
                      AND (expires_at IS NULL OR expires_at > ?)
                    """,
                    (ns, memory_id.strip(), now_str),
                ).fetchone()
            return None if row is None else _row_to_entry(row)

    def get_by_key(
        self,
        *,
        namespace: str,
        key: str,
        include_expired: bool = False,
    ) -> MemoryEntry | None:
        ns = validate_namespace(namespace)
        if not isinstance(key, str) or not key.strip():
            raise MemoryValidationError("Memory key must be a non-empty string")
        now_str = _format_ts(self._current_time())
        with self._lock:
            conn = self._ensure_initialized()
            if include_expired:
                row = conn.execute(
                    "SELECT * FROM memories WHERE namespace = ? AND memory_key = ?",
                    (ns, key.strip()),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE namespace = ? AND memory_key = ?
                      AND (expires_at IS NULL OR expires_at > ?)
                    """,
                    (ns, key.strip(), now_str),
                ).fetchone()
            return None if row is None else _row_to_entry(row)

    def list_memories(
        self,
        *,
        namespace: str,
        limit: int = MAX_RECALL_LIMIT,
        include_expired: bool = False,
    ) -> tuple[MemoryEntry, ...]:
        ns = validate_namespace(namespace)
        validated_limit = validate_limit(limit)
        now_str = _format_ts(self._current_time())
        with self._lock:
            conn = self._ensure_initialized()
            if include_expired:
                rows = conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE namespace = ?
                    ORDER BY importance DESC, updated_at DESC, memory_id ASC
                    LIMIT ?
                    """,
                    (ns, validated_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE namespace = ?
                      AND (expires_at IS NULL OR expires_at > ?)
                    ORDER BY importance DESC, updated_at DESC, memory_id ASC
                    LIMIT ?
                    """,
                    (ns, now_str, validated_limit),
                ).fetchall()
            return tuple(_row_to_entry(row) for row in rows)

    def recall(
        self,
        *,
        namespace: str,
        query: str | None = None,
        tags: Sequence[str] = (),
        key: str | None = None,
        min_importance: float | None = None,
        limit: int = DEFAULT_RECALL_LIMIT,
    ) -> tuple[MemorySearchHit, ...]:
        ns = validate_namespace(namespace)
        validated_limit = validate_limit(limit)
        required_tags = set(normalize_tags(tags))
        validated_min_imp = None if min_importance is None else validate_importance(min_importance)
        cleaned_key = None
        if key is not None:
            if not isinstance(key, str) or not key.strip():
                raise MemoryValidationError("Memory key filter must be a non-empty string or null")
            cleaned_key = key.strip()

        now = self._current_time()
        now_str = _format_ts(now)
        cleaned_query = query.strip() if isinstance(query, str) and query.strip() else None

        with self._lock:
            conn = self._ensure_initialized()
            hits: list[MemorySearchHit] = []

            if cleaned_query is not None:
                fts_query = _build_fts_query(cleaned_query)
                rows: list[sqlite3.Row] = []
                used_fts = False
                if fts_query is not None:
                    clauses = [
                        "memories_fts MATCH ?",
                        "m.namespace = ?",
                        "(m.expires_at IS NULL OR m.expires_at > ?)",
                    ]
                    params: list[object] = [fts_query, ns, now_str]
                    if cleaned_key is not None:
                        clauses.append("m.memory_key = ?")
                        params.append(cleaned_key)
                    if validated_min_imp is not None:
                        clauses.append("m.importance >= ?")
                        params.append(validated_min_imp)
                    rows = conn.execute(
                        f"""
                        SELECT m.*, bm25(memories_fts, 2.0, 1.5, 1.0) AS fts_rank
                        FROM memories_fts
                        JOIN memories m ON m.rowid = memories_fts.rowid
                        WHERE {" AND ".join(clauses)}
                        """,
                        params,
                    ).fetchall()
                    used_fts = bool(rows)

                if not used_fts:
                    like_pattern = f"%{cleaned_query.lower()}%"
                    clauses = [
                        "m.namespace = ?",
                        "(m.expires_at IS NULL OR m.expires_at > ?)",
                        "(LOWER(m.content) LIKE ? OR LOWER(m.tags_text) LIKE ? "
                        "OR LOWER(COALESCE(m.memory_key, '')) LIKE ?)",
                    ]
                    params = [ns, now_str, like_pattern, like_pattern, like_pattern]
                    if cleaned_key is not None:
                        clauses.append("m.memory_key = ?")
                        params.append(cleaned_key)
                    if validated_min_imp is not None:
                        clauses.append("m.importance >= ?")
                        params.append(validated_min_imp)
                    rows = conn.execute(
                        f"SELECT m.* FROM memories m WHERE {' AND '.join(clauses)}",
                        params,
                    ).fetchall()

                for row in rows:
                    entry = _row_to_entry(row)
                    if required_tags and not required_tags.issubset(entry.tags):
                        continue
                    if used_fts:
                        score = _score_fts_hit(
                            float(row["fts_rank"]), entry.importance, entry.updated_at, now
                        )
                    else:
                        score = (
                            0.50
                            + 0.30 * entry.importance
                            + 0.20 * _recency_factor(entry.updated_at, now)
                        )
                    hits.append(MemorySearchHit(entry=entry, score=score))
            else:
                clauses = [
                    "m.namespace = ?",
                    "(m.expires_at IS NULL OR m.expires_at > ?)",
                ]
                params = [ns, now_str]
                if cleaned_key is not None:
                    clauses.append("m.memory_key = ?")
                    params.append(cleaned_key)
                if validated_min_imp is not None:
                    clauses.append("m.importance >= ?")
                    params.append(validated_min_imp)
                rows = conn.execute(
                    f"SELECT m.* FROM memories m WHERE {' AND '.join(clauses)}",
                    params,
                ).fetchall()
                for row in rows:
                    entry = _row_to_entry(row)
                    if required_tags and not required_tags.issubset(entry.tags):
                        continue
                    score = _score_baseline_hit(entry.importance, entry.updated_at, now)
                    hits.append(MemorySearchHit(entry=entry, score=score))

        hits.sort(
            key=lambda item: (
                -item.score,
                -item.entry.updated_at.timestamp(),
                item.entry.memory_id,
            )
        )
        return tuple(hits[:validated_limit])

    def forget(
        self,
        *,
        namespace: str,
        memory_id: str | None = None,
        key: str | None = None,
        tags: Sequence[str] = (),
    ) -> int:
        ns = validate_namespace(namespace)
        required_tags = set(normalize_tags(tags))
        cleaned_id: str | None = None
        if memory_id is not None:
            if not isinstance(memory_id, str) or not memory_id.strip():
                raise MemoryValidationError("memory_id must be a non-empty string or null")
            cleaned_id = memory_id.strip()
        cleaned_key: str | None = None
        if key is not None:
            if not isinstance(key, str) or not key.strip():
                raise MemoryValidationError("Memory key must be a non-empty string or null")
            cleaned_key = key.strip()
        if cleaned_id is None and cleaned_key is None and not required_tags:
            raise MemoryValidationError(
                "forget requires at least one selector: memory_id, key, or tags"
            )

        with self._lock:
            conn = self._ensure_initialized()
            clauses = ["namespace = ?"]
            params: list[object] = [ns]
            if cleaned_id is not None:
                clauses.append("memory_id = ?")
                params.append(cleaned_id)
            if cleaned_key is not None:
                clauses.append("memory_key = ?")
                params.append(cleaned_key)
            rows = conn.execute(
                f"SELECT memory_id, tags_json FROM memories WHERE {' AND '.join(clauses)}",
                params,
            ).fetchall()

            target_ids: list[str] = []
            for row in rows:
                if required_tags:
                    entry_tags = set(json.loads(row["tags_json"]))
                    if not required_tags.issubset(entry_tags):
                        continue
                target_ids.append(str(row["memory_id"]))

            if not target_ids:
                return 0

            placeholders = ", ".join("?" for _ in target_ids)
            cursor = conn.execute(
                f"DELETE FROM memories WHERE namespace = ? AND memory_id IN ({placeholders})",
                [ns, *target_ids],
            )
            conn.commit()
            return int(cursor.rowcount)

    def purge_expired(self, *, namespace: str | None = None) -> int:
        now_str = _format_ts(self._current_time())
        with self._lock:
            conn = self._ensure_initialized()
            if namespace is not None:
                ns = validate_namespace(namespace)
                cursor = conn.execute(
                    "DELETE FROM memories WHERE namespace = ? "
                    "AND expires_at IS NOT NULL AND expires_at <= ?",
                    (ns, now_str),
                )
            else:
                cursor = conn.execute(
                    "DELETE FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?",
                    (now_str,),
                )
            conn.commit()
            return int(cursor.rowcount)
