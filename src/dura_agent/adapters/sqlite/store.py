from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import aiosqlite
from pydantic import JsonValue

from dura_agent.adapters.sqlite import codec
from dura_agent.adapters.sqlite.errors import ConcurrencyError
from dura_agent.adapters.sqlite.schema import SCHEMA_SQL, SCHEMA_VERSION
from dura_agent.core.events import (
    EVENT_ADAPTER,
    AgentId,
    Event,
    InputExpiredEvent,
    InputReceivedEvent,
    SessionId,
    SessionStartedEvent,
    ToolOutcome,
    UserMessageEvent,
)
from dura_agent.core.interaction import validate_response
from dura_agent.core.operations import Operation
from dura_agent.core.ports.runtime import EnqueueResult, RunLeaseLostError
from dura_agent.core.ports.tools import ToolExecutionClaim
from dura_agent.core.session import (
    AgentSession,
    AgentSessionConfig,
    AgentSessionRecord,
    EventEnvelope,
)


class SqliteRuntimeStore:
    def __init__(self, database: str | Path) -> None:
        self._database = str(database)

    async def initialize(self) -> None:
        async with self._connect() as connection:
            cursor = await connection.execute("PRAGMA user_version")
            version_row = await cursor.fetchone()
            assert version_row is not None
            version = codec.int_column(version_row, "user_version")
            cursor = await connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
            tables = {codec.text_column(row, "name") for row in await cursor.fetchall()}
            if version == 0 and not tables:
                await connection.executescript(SCHEMA_SQL)
                return
            if (
                version != SCHEMA_VERSION
                or not {"agent_sessions", "events", "inbox_events", "tool_executions"} <= tables
            ):
                raise ValueError(f"unsupported database schema: version {version}")
            cursor = await connection.execute("PRAGMA table_info(tool_executions)")
            if not any(
                codec.text_column(row, "name") == "execution_owner"
                and codec.int_column(row, "notnull") == 1
                for row in await cursor.fetchall()
            ):
                raise ValueError("unsupported database schema: execution_owner is required")

    async def acquire_run(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        owner: str,
        lease_seconds: int,
    ) -> bool:
        now = datetime.now(UTC)
        lease_until = now + timedelta(seconds=lease_seconds)
        async with self._connect() as connection:
            cursor = await connection.execute(
                """
                UPDATE agent_sessions
                SET run_owner = ?, run_lease_until = ?
                WHERE session_id = ?
                  AND agent_id = ?
                  AND (
                      run_owner IS NULL
                      OR run_lease_until <= ?
                  )
                """,
                (
                    owner,
                    lease_until.isoformat(),
                    session_id,
                    agent_id,
                    now.isoformat(),
                ),
            )
            await connection.commit()
        return cursor.rowcount == 1

    async def release_run(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        owner: str,
    ) -> None:
        async with self._connect() as connection:
            await connection.execute(
                """
                UPDATE agent_sessions
                SET run_owner = NULL, run_lease_until = NULL
                WHERE session_id = ? AND agent_id = ? AND run_owner = ?
                """,
                (session_id, agent_id, owner),
            )
            await connection.commit()

    async def renew_run(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        owner: str,
        lease_seconds: int,
    ) -> bool:
        now = datetime.now(UTC)
        lease_until = now + timedelta(seconds=lease_seconds)
        async with self._connect() as connection:
            cursor = await connection.execute(
                """
                UPDATE agent_sessions
                SET run_lease_until = ?
                WHERE session_id = ?
                  AND agent_id = ?
                  AND run_owner = ?
                  AND run_lease_until > ?
                """,
                (
                    lease_until.isoformat(),
                    session_id,
                    agent_id,
                    owner,
                    now.isoformat(),
                ),
            )
            await connection.commit()
        return cursor.rowcount == 1

    async def create_session(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        config: AgentSessionConfig,
        metadata: dict[str, JsonValue],
    ) -> AgentSessionRecord:
        now = _utc_now_text()
        config_json = config.model_dump_json()
        metadata_json = codec.canonical_json(metadata)
        async with self._connect() as connection:
            await connection.execute(
                """
                INSERT OR IGNORE INTO agent_sessions (
                    session_id, agent_id, created_at, updated_at,
                    config_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    agent_id,
                    now,
                    now,
                    config_json,
                    metadata_json,
                ),
            )
            await connection.commit()
            row = await codec.fetch_one(
                connection,
                """
                SELECT created_at, updated_at, config_json, metadata_json
                FROM agent_sessions
                WHERE session_id = ? AND agent_id = ?
                """,
                (session_id, agent_id),
            )
        record = codec.session_record(session_id, agent_id, row)
        if record.config != config or record.metadata != metadata:
            raise ValueError("agent session already exists with different configuration")
        return record

    async def read_session(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
    ) -> AgentSessionRecord | None:
        async with self._connect() as connection:
            row = await codec.fetch_optional(
                connection,
                """
                SELECT created_at, updated_at, config_json, metadata_json
                FROM agent_sessions
                WHERE session_id = ? AND agent_id = ?
                """,
                (session_id, agent_id),
            )
        if row is None:
            return None
        return codec.session_record(session_id, agent_id, row)

    async def enqueue(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        event: UserMessageEvent | InputReceivedEvent,
    ) -> EnqueueResult:
        async with self._connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            now = _utc_now_text()
            session = await codec.fetch_optional(
                connection,
                """
                SELECT 1
                FROM agent_sessions
                WHERE session_id = ? AND agent_id = ?
                """,
                (session_id, agent_id),
            )
            if session is None:
                raise LookupError(f"agent session does not exist: {session_id}/{agent_id}")
            if isinstance(event, InputReceivedEvent):
                existing = await codec.fetch_optional(
                    connection,
                    """
                    SELECT event_json FROM inbox_events
                    WHERE session_id = ? AND agent_id = ?
                      AND json_extract(event_json, '$.event_type') = 'input_received'
                      AND json_extract(event_json, '$.response.request_id') = ?
                    """,
                    (session_id, agent_id, event.response.request_id),
                )
                if existing is not None:
                    prior = EVENT_ADAPTER.validate_json(codec.text_column(existing, "event_json"))
                    if (
                        not isinstance(prior, InputReceivedEvent)
                        or prior.response != event.response
                    ):
                        raise ValueError("input request already has a different response")
                    await connection.commit()
                    return EnqueueResult(event=prior, created=False)
                projection = await self._restore_in_transaction(connection, session_id, agent_id)
                active = projection.active_operation
                waiting = active.waiting if active is not None and not active.blocked else None
                if waiting is None or waiting.request.request_id != event.response.request_id:
                    raise ValueError("input request is no longer pending")
                received_at = datetime.now(UTC)
                validate_response(waiting.request, event.response, now=received_at)
                event = event.model_copy(
                    update={
                        "received_at": received_at,
                        "operation_id": waiting.operation_id,
                        "causation_id": waiting.event_id,
                        "correlation_id": waiting.correlation_id,
                    }
                )
                projection.validate_events((event,))
            cursor = await connection.execute(
                """
                INSERT OR IGNORE INTO inbox_events (
                    event_id, session_id, agent_id, event_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    session_id,
                    agent_id,
                    event.model_dump_json(),
                    now,
                ),
            )
            created = cursor.rowcount == 1
            await connection.commit()
            row = await codec.fetch_one(
                connection,
                """
                SELECT session_id, agent_id, event_json
                FROM inbox_events
                WHERE event_id = ?
                """,
                (event.event_id,),
            )
        if (
            codec.text_column(row, "session_id") != session_id
            or codec.text_column(row, "agent_id") != agent_id
        ):
            raise ValueError(f"event_id reused in a different agent session: {event.event_id}")
        persisted = EVENT_ADAPTER.validate_json(codec.text_column(row, "event_json"))
        if not isinstance(persisted, UserMessageEvent | InputReceivedEvent):
            raise TypeError("unsupported inbox event")
        if isinstance(event, InputReceivedEvent) and persisted != event:
            raise ValueError("input response event_id reused")
        return EnqueueResult(event=persisted, created=created)

    async def promote_next(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        owner: str,
        lease_seconds: int,
        request_id: str | None = None,
    ) -> EventEnvelope | None:
        async with self._connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            try:
                await self._fence_run(
                    connection,
                    session_id=session_id,
                    agent_id=agent_id,
                    owner=owner,
                    lease_seconds=lease_seconds,
                )
                row = await codec.fetch_optional(
                    connection,
                    """
                    SELECT inbox_index, event_json
                    FROM inbox_events
                    WHERE session_id = ?
                      AND agent_id = ?
                      AND consumed_event_index IS NULL
                      AND (
                          (? IS NULL
                            AND json_extract(event_json, '$.event_type') = 'user_message')
                          OR json_extract(event_json, '$.response.request_id') = ?
                      )
                    ORDER BY inbox_index
                    LIMIT 1
                    """,
                    (session_id, agent_id, request_id, request_id),
                )
                if row is None:
                    if request_id is not None:
                        projection = await self._restore_in_transaction(
                            connection, session_id, agent_id
                        )
                        active = projection.active_operation
                        waiting = (
                            active.waiting if active is not None and not active.blocked else None
                        )
                        if (
                            waiting is not None
                            and waiting.request.request_id == request_id
                            and waiting.request.expires_at is not None
                            and waiting.request.expires_at <= datetime.now(UTC)
                        ):
                            rejection = InputExpiredEvent(
                                operation_id=waiting.operation_id,
                                causation_id=waiting.event_id,
                                correlation_id=waiting.correlation_id,
                                request_id=waiting.request.request_id,
                            )
                            projection.validate_events((rejection,))
                            stored = await self._insert_event(
                                connection,
                                session_id=session_id,
                                agent_id=agent_id,
                                event_index=projection.next_event_index,
                                event=rejection,
                            )
                            await self._touch_session(connection, session_id, agent_id)
                            await connection.commit()
                            return stored
                    await connection.commit()
                    return None

                next_index = await self._next_index(connection, session_id, agent_id)
                if next_index == 0:
                    config = await codec.fetch_one(
                        connection,
                        """SELECT config_json, metadata_json FROM agent_sessions
                           WHERE session_id = ? AND agent_id = ?""",
                        (session_id, agent_id),
                    )
                    fingerprint = hashlib.sha256(
                        (
                            codec.text_column(config, "config_json")
                            + codec.text_column(config, "metadata_json")
                        ).encode()
                    ).hexdigest()
                    await self._insert_event(
                        connection,
                        session_id=session_id,
                        agent_id=agent_id,
                        event_index=0,
                        event=SessionStartedEvent(configuration_fingerprint=fingerprint),
                    )
                    next_index = 1

                event = EVENT_ADAPTER.validate_json(codec.text_column(row, "event_json"))
                if request_id is not None:
                    projection = await self._restore_in_transaction(
                        connection, session_id, agent_id
                    )
                    projection.validate_events((event,))
                stored = await self._insert_event(
                    connection,
                    session_id=session_id,
                    agent_id=agent_id,
                    event_index=next_index,
                    event=event,
                )
                await connection.execute(
                    """
                    UPDATE inbox_events
                    SET consumed_event_index = ?
                    WHERE inbox_index = ?
                    """,
                    (next_index, codec.int_column(row, "inbox_index")),
                )
                await self._touch_session(connection, session_id, agent_id)
                await connection.commit()
                return stored
            except BaseException:
                await connection.rollback()
                raise

    async def append(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        owner: str,
        lease_seconds: int,
        expected_next_index: int,
        events: Sequence[Event],
    ) -> list[EventEnvelope]:
        async with self._connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            try:
                await self._fence_run(
                    connection,
                    session_id=session_id,
                    agent_id=agent_id,
                    owner=owner,
                    lease_seconds=lease_seconds,
                )
                actual_next_index = await self._next_index(connection, session_id, agent_id)
                if actual_next_index != expected_next_index:
                    raise ConcurrencyError(
                        f"expected next index {expected_next_index}, got {actual_next_index}"
                    )
                stored: list[EventEnvelope] = []
                for offset, event in enumerate(events):
                    stored.append(
                        await self._insert_event(
                            connection,
                            session_id=session_id,
                            agent_id=agent_id,
                            event_index=expected_next_index + offset,
                            event=event,
                        )
                    )
                if stored:
                    await self._touch_session(connection, session_id, agent_id)
                await connection.commit()
                return stored
            except BaseException:
                await connection.rollback()
                raise

    async def read_history(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        index: int = 0,
    ) -> list[EventEnvelope]:
        async with self._connect() as connection:
            cursor = await connection.execute(
                """
                SELECT event_index, event_json, recorded_at
                FROM events
                WHERE session_id = ? AND agent_id = ? AND event_index >= ?
                ORDER BY event_index
                """,
                (session_id, agent_id, index),
            )
            rows = await cursor.fetchall()
        return [
            EventEnvelope(
                session_id=session_id,
                agent_id=agent_id,
                event_index=codec.int_column(row, "event_index"),
                recorded_at=datetime.fromisoformat(codec.text_column(row, "recorded_at")),
                event=EVENT_ADAPTER.validate_json(codec.text_column(row, "event_json")),
            )
            for row in rows
        ]

    async def claim_tool_call(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        operation: Operation,
        owner: str,
    ) -> ToolExecutionClaim:
        if operation.kind != "tool":
            raise ValueError("tool execution requires a tool operation")
        arguments_json = codec.canonical_json(operation.arguments)
        async with self._connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            try:
                await self._assert_owner(connection, session_id, agent_id, owner)
                cursor = await connection.execute(
                    """
                    INSERT OR IGNORE INTO tool_executions (
                        session_id, agent_id, tool_call_id,
                        tool_name, arguments_json, status, started_at, execution_owner
                    ) VALUES (?, ?, ?, ?, ?, 'started', ?, ?)
                    """,
                    (
                        session_id,
                        agent_id,
                        operation.operation_id,
                        operation.name,
                        arguments_json,
                        _utc_now_text(),
                        owner,
                    ),
                )
                created = cursor.rowcount == 1
                row = await codec.fetch_one(
                    connection,
                    """
                    SELECT tool_name, arguments_json, status, outcome, result_json
                    FROM tool_executions
                    WHERE session_id = ?
                      AND agent_id = ?
                      AND tool_call_id = ?
                    """,
                    (session_id, agent_id, operation.operation_id),
                )
                if (
                    codec.text_column(row, "tool_name") != operation.name
                    or codec.text_column(row, "arguments_json") != arguments_json
                ):
                    raise ValueError(
                        f"tool_call_id reused with different call: {operation.operation_id}"
                    )
                await connection.commit()
            except BaseException:
                await connection.rollback()
                raise

        if created:
            return ToolExecutionClaim(state="claimed")
        status = codec.text_column(row, "status")
        if status == "started":
            return ToolExecutionClaim(state="uncertain")
        if status != "completed":
            raise ValueError(f"invalid tool execution status: {status}")
        outcome_text = codec.optional_text_column(row, "outcome")
        result_json = codec.optional_text_column(row, "result_json")
        if outcome_text is None or result_json is None:
            raise ValueError("completed tool execution is missing its result")
        return ToolExecutionClaim(
            state="completed",
            outcome=codec.TOOL_OUTCOME_ADAPTER.validate_python(outcome_text),
            result=codec.JSON_VALUE_ADAPTER.validate_json(result_json),
        )

    async def complete_tool_call(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        tool_call_id: str,
        outcome: ToolOutcome,
        result: JsonValue,
        owner: str,
    ) -> ToolExecutionClaim:
        result_json = codec.canonical_json(result)
        async with self._connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            try:
                await self._assert_owner(connection, session_id, agent_id, owner)
                cursor = await connection.execute(
                    """
                    UPDATE tool_executions
                    SET status = 'completed',
                        outcome = ?,
                        result_json = ?,
                        completed_at = ?
                    WHERE session_id = ?
                      AND agent_id = ?
                      AND tool_call_id = ?
                      AND status = 'started'
                      AND execution_owner = ?
                    """,
                    (
                        outcome,
                        result_json,
                        _utc_now_text(),
                        session_id,
                        agent_id,
                        tool_call_id,
                        owner,
                    ),
                )
                if cursor.rowcount != 1:
                    raise ConcurrencyError(f"tool call is not in started state: {tool_call_id}")
                await connection.commit()
            except BaseException:
                await connection.rollback()
                raise
        return ToolExecutionClaim(state="completed", outcome=outcome, result=result)

    async def _assert_owner(
        self,
        connection: aiosqlite.Connection,
        session_id: SessionId,
        agent_id: AgentId,
        owner: str,
    ) -> None:
        row = await codec.fetch_optional(
            connection,
            """
            SELECT 1 FROM agent_sessions
            WHERE session_id = ? AND agent_id = ? AND run_owner = ?
              AND run_lease_until > ?
            """,
            (session_id, agent_id, owner, _utc_now_text()),
        )
        if row is None:
            raise RunLeaseLostError(f"run lease lost for {session_id}/{agent_id}")

    async def read_response(
        self, *, session_id: SessionId, agent_id: AgentId, request_id: str
    ) -> InputReceivedEvent | None:
        async with self._connect() as connection:
            row = await codec.fetch_optional(
                connection,
                """
                SELECT event_json FROM inbox_events
                WHERE session_id = ? AND agent_id = ?
                  AND json_extract(event_json, '$.event_type') = 'input_received'
                  AND json_extract(event_json, '$.response.request_id') = ?
                """,
                (session_id, agent_id, request_id),
            )
        if row is None:
            return None
        event = EVENT_ADAPTER.validate_json(codec.text_column(row, "event_json"))
        if not isinstance(event, InputReceivedEvent):
            raise TypeError("response inbox entry has an invalid event type")
        return event

    async def ready_sessions(
        self, *, limit: int = 100, bindings: dict[str, JsonValue] | None = None
    ) -> list[tuple[SessionId, AgentId]]:
        if limit < 1:
            raise ValueError("limit must be positive")
        async with self._connect() as connection:
            cursor = await connection.execute(
                """
                SELECT session_id, agent_id, created_at, updated_at, config_json, metadata_json
                FROM agent_sessions
                WHERE run_owner IS NULL OR run_lease_until <= ?
                ORDER BY updated_at
                """,
                (_utc_now_text(),),
            )
            rows = await cursor.fetchall()
        ready: list[tuple[SessionId, AgentId]] = []
        for row in rows:
            session_id = codec.text_column(row, "session_id")
            agent_id = codec.text_column(row, "agent_id")
            record = codec.session_record(session_id, agent_id, row)
            if bindings is not None and any(
                record.metadata.get(key) != value for key, value in bindings.items()
            ):
                continue
            session = AgentSession(
                record=record,
                history=await self.read_history(session_id=session_id, agent_id=agent_id),
            )
            active = session.active_operation
            if active is not None and active.blocked:
                continue
            waiting = active.waiting if active is not None else None
            expired = (
                waiting is not None
                and waiting.request.expires_at is not None
                and waiting.request.expires_at <= datetime.now(UTC)
            )
            if expired or (
                waiting is None and (active is not None or session.next_operation() is not None)
            ):
                ready.append((session_id, agent_id))
            else:
                async with self._connect() as connection:
                    pending = await codec.fetch_optional(
                        connection,
                        """
                        SELECT 1 FROM inbox_events
                        WHERE session_id = ? AND agent_id = ? AND consumed_event_index IS NULL
                          AND (
                            (? IS NULL
                              AND json_extract(event_json, '$.event_type') = 'user_message')
                            OR json_extract(event_json, '$.response.request_id') = ?
                          )
                        LIMIT 1
                        """,
                        (
                            session_id,
                            agent_id,
                            waiting.request.request_id if waiting else None,
                            waiting.request.request_id if waiting else None,
                        ),
                    )
                if pending is not None:
                    ready.append((session_id, agent_id))
            if len(ready) >= limit:
                break
        return ready

    @asynccontextmanager
    async def _connect(self) -> AsyncIterator[aiosqlite.Connection]:
        connection = await aiosqlite.connect(self._database)
        connection.row_factory = aiosqlite.Row
        await connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
        finally:
            await connection.close()

    async def _next_index(
        self,
        connection: aiosqlite.Connection,
        session_id: SessionId,
        agent_id: AgentId,
    ) -> int:
        row = await codec.fetch_one(
            connection,
            """
            SELECT COALESCE(MAX(event_index) + 1, 0) AS next_index
            FROM events
            WHERE session_id = ? AND agent_id = ?
            """,
            (session_id, agent_id),
        )
        return codec.int_column(row, "next_index")

    async def _restore_in_transaction(
        self,
        connection: aiosqlite.Connection,
        session_id: SessionId,
        agent_id: AgentId,
    ) -> AgentSession:
        row = await codec.fetch_one(
            connection,
            """SELECT created_at, updated_at, config_json, metadata_json
               FROM agent_sessions WHERE session_id = ? AND agent_id = ?""",
            (session_id, agent_id),
        )
        session = AgentSession(record=codec.session_record(session_id, agent_id, row))
        cursor = await connection.execute(
            """SELECT event_index, event_json, recorded_at FROM events
               WHERE session_id = ? AND agent_id = ? ORDER BY event_index""",
            (session_id, agent_id),
        )
        for entry in await cursor.fetchall():
            session.apply(
                EventEnvelope(
                    session_id=session_id,
                    agent_id=agent_id,
                    event_index=codec.int_column(entry, "event_index"),
                    recorded_at=datetime.fromisoformat(codec.text_column(entry, "recorded_at")),
                    event=EVENT_ADAPTER.validate_json(codec.text_column(entry, "event_json")),
                )
            )
        return session

    async def _fence_run(
        self,
        connection: aiosqlite.Connection,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        owner: str,
        lease_seconds: int,
    ) -> None:
        now = datetime.now(UTC)
        lease_until = now + timedelta(seconds=lease_seconds)
        cursor = await connection.execute(
            """
            UPDATE agent_sessions
            SET run_lease_until = ?
            WHERE session_id = ?
              AND agent_id = ?
              AND run_owner = ?
              AND run_lease_until > ?
            """,
            (
                lease_until.isoformat(),
                session_id,
                agent_id,
                owner,
                now.isoformat(),
            ),
        )
        if cursor.rowcount != 1:
            raise RunLeaseLostError(f"run lease lost for {session_id}/{agent_id}")

    async def _insert_event(
        self,
        connection: aiosqlite.Connection,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        event_index: int,
        event: Event,
    ) -> EventEnvelope:
        recorded_at = datetime.now(UTC)
        await connection.execute(
            """
            INSERT INTO events (
                session_id, agent_id, event_index, event_id, event_json, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                agent_id,
                event_index,
                event.event_id,
                event.model_dump_json(),
                recorded_at.isoformat(),
            ),
        )
        return EventEnvelope(
            session_id=session_id,
            agent_id=agent_id,
            event_index=event_index,
            recorded_at=recorded_at,
            event=event,
        )

    async def _touch_session(
        self,
        connection: aiosqlite.Connection,
        session_id: SessionId,
        agent_id: AgentId,
    ) -> None:
        cursor = await connection.execute(
            """
            UPDATE agent_sessions
            SET updated_at = ?
            WHERE session_id = ? AND agent_id = ?
            """,
            (_utc_now_text(), session_id, agent_id),
        )
        if cursor.rowcount != 1:
            raise LookupError(f"agent session does not exist: {session_id}/{agent_id}")


def _utc_now_text() -> str:
    return datetime.now(UTC).isoformat()
