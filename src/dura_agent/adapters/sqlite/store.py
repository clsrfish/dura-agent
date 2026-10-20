from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import aiosqlite
from pydantic import JsonValue

from dura_agent.adapters.sqlite import codec
from dura_agent.adapters.sqlite.errors import ConcurrencyError
from dura_agent.adapters.sqlite.schema import (
    SCHEDULING_DDL,
    SCHEMA_SQL,
)
from dura_agent.core.session.events import (
    CallAwaitingEvent,
    CallRequestedEvent,
    CallResultEvent,
    Event,
    ExtensionEvent,
    ModelCallFinishedEvent,
    SessionStartedEvent,
    ToolCallFinishedEvent,
    ToolCallRequestedEvent,
    UserMessageEvent,
)
from dura_agent.core.session.models import SessionBinding, SessionId
from dura_agent.core.session.scheduler import SessionScheduler
from dura_agent.core.storage import (
    EnqueueResult,
    EventEnvelope,
    RunLeaseLostError,
    ToolCallClaimed,
    ToolCallCompleted,
    ToolCallUncertain,
    ToolExecutionClaim,
)
from dura_agent.core.tools.contracts import ToolOutcome


class SqliteRuntimeStore:
    def __init__(self, database: str | Path) -> None:
        self._database = str(database)

    async def initialize(self) -> None:
        async with self._connect() as connection:
            cursor = await connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
            tables = {codec.text_column(row, "name") for row in await cursor.fetchall()}
            if not tables:
                await connection.executescript(SCHEMA_SQL)
                return
            if not {"agent_sessions", "events", "inbox_events", "tool_executions"} <= tables:
                raise ValueError("incomplete database schema")
            if "scheduling_projection" not in tables:
                raise ValueError(
                    "missing scheduling projection; run rebuild_scheduling_projection()"
                )
            cursor = await connection.execute("PRAGMA table_info(tool_executions)")
            if not any(
                codec.text_column(row, "name") == "execution_owner"
                and codec.int_column(row, "notnull") == 1
                for row in await cursor.fetchall()
            ):
                raise ValueError("invalid database schema: execution_owner must be non-null")
            row = await codec.fetch_one(
                connection,
                """SELECT
                    (SELECT COUNT(*) FROM agent_sessions) =
                    (SELECT COUNT(*) FROM scheduling_projection) AS complete""",
                (),
            )
            if not codec.int_column(row, "complete"):
                raise ValueError(
                    "incomplete scheduling projection; run rebuild_scheduling_projection()"
                )

    async def acquire_run(
        self,
        *,
        session_id: SessionId,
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
                  AND (
                      run_owner IS NULL
                      OR run_lease_until <= ?
                  )
                """,
                (
                    owner,
                    lease_until.isoformat(),
                    session_id,
                    now.isoformat(),
                ),
            )
            await connection.commit()
        return cursor.rowcount == 1

    async def release_run(
        self,
        *,
        session_id: SessionId,
        owner: str,
    ) -> None:
        async with self._connect() as connection:
            await connection.execute(
                """
                UPDATE agent_sessions
                SET run_owner = NULL, run_lease_until = NULL
                WHERE session_id = ? AND run_owner = ?
                """,
                (
                    session_id,
                    owner,
                ),
            )
            await connection.commit()

    async def renew_run(
        self,
        *,
        session_id: SessionId,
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
                  AND run_owner = ?
                  AND run_lease_until > ?
                """,
                (
                    lease_until.isoformat(),
                    session_id,
                    owner,
                    now.isoformat(),
                ),
            )
            await connection.commit()
        return cursor.rowcount == 1

    async def create_session(
        self,
        *,
        event: SessionStartedEvent,
    ) -> EventEnvelope:
        session_id = event.session_id
        now = _utc_now_text()
        config_json = event.config.model_dump_json()
        binding_json = event.binding.canonical_json()
        metadata_json = codec.canonical_json(event.metadata)
        async with self._connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            cursor = await connection.execute(
                """
                INSERT OR IGNORE INTO agent_sessions (
                    session_id, created_at, updated_at,
                    config_json, binding_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    now,
                    now,
                    config_json,
                    binding_json,
                    metadata_json,
                ),
            )
            if cursor.rowcount == 1:
                await connection.execute(
                    """INSERT INTO scheduling_projection
                       (session_id, state_json, ready_at, updated_at)
                       VALUES (?, ?, NULL, ?)""",
                    (
                        session_id,
                        SessionScheduler().model_dump_json(),
                        now,
                    ),
                )
                await self._insert_event(
                    connection,
                    session_id=session_id,
                    event_index=0,
                    event=event,
                    recorded_at=datetime.fromisoformat(now),
                )
            creation = await self._read_session_start(connection, session_id)
            if creation is None:
                raise LookupError(f"created Session has no creation fact: {session_id}")
            stored = creation.event
            assert isinstance(stored, SessionStartedEvent)
            if (
                stored.config != event.config
                or not stored.binding.matches(event.binding)
                or stored.metadata != event.metadata
            ):
                raise ValueError("agent session already exists with different configuration")
            await connection.commit()
            return creation

    async def read_session_start(
        self,
        *,
        session_id: SessionId,
    ) -> SessionStartedEvent | None:
        async with self._connect() as connection:
            creation = await self._read_session_start(connection, session_id)
        if creation is None:
            return None
        event = creation.event
        assert isinstance(event, SessionStartedEvent)
        return event

    async def _read_session_start(
        self, connection: aiosqlite.Connection, session_id: SessionId
    ) -> EventEnvelope | None:
        row = await codec.fetch_optional(
            connection,
            """SELECT s.config_json, s.binding_json, s.metadata_json,
                      e.event_json, e.recorded_at
               FROM agent_sessions AS s
               LEFT JOIN events AS e ON e.session_id = s.session_id AND e.event_index = 0
               WHERE s.session_id = ?""",
            (session_id,),
        )
        if row is None:
            return None
        if row["event_json"] is None:
            raise ValueError("Session history must start with its creation fact")
        event = codec.stored_event(row, session_id)
        if not isinstance(event, SessionStartedEvent):
            raise ValueError("Session history must start with its creation fact")
        codec.validate_session_projection(row, event)
        return EventEnvelope(
            event=event,
            event_index=0,
            recorded_at=datetime.fromisoformat(codec.text_column(row, "recorded_at")),
        )

    async def enqueue(
        self,
        *,
        session_id: SessionId,
        event: UserMessageEvent | ToolCallFinishedEvent | ExtensionEvent,
    ) -> EnqueueResult:
        if isinstance(event, ExtensionEvent):
            event = ExtensionEvent.model_validate(event.model_dump(mode="python"), strict=True)
        codec.validate_event_owner(event, session_id)
        async with self._connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            now = _utc_now_text()
            session = await codec.fetch_optional(
                connection,
                """
                SELECT 1
                FROM agent_sessions
                WHERE session_id = ?
                """,
                (session_id,),
            )
            if session is None:
                raise LookupError(f"agent session does not exist: {session_id}")
            if isinstance(event, ToolCallFinishedEvent):
                if not event.request_id:
                    raise ValueError("client tool result requires a pending request_id")
                existing = await codec.fetch_optional(
                    connection,
                    """
                    SELECT event_json FROM inbox_events
                    WHERE session_id = ?
                      AND json_extract(event_json, '$.event_type')
                          = 'tool_call_finished'
                      AND json_extract(event_json, '$.request_id') = ?
                    """,
                    (
                        session_id,
                        event.request_id,
                    ),
                )
                if existing is not None:
                    prior = codec.stored_event(existing, session_id)
                    if not _same_client_result(prior, event):
                        raise ValueError("request already has a different response")
                    assert isinstance(prior, ToolCallFinishedEvent)
                    await connection.commit()
                    return EnqueueResult(event=prior, created=False)
                projection = await self._read_scheduling(connection, session_id)
                waiting = projection.waiting if not projection.blocked else None
                if waiting is None or waiting.request.request_id != event.request_id:
                    known = await codec.fetch_optional(
                        connection,
                        """SELECT 1 FROM events
                           WHERE session_id = ?
                             AND json_extract(event_json, '$.event_type')
                                 = 'tool_call_dispatched'
                             AND json_extract(event_json, '$.request.request_id') = ?
                           LIMIT 1""",
                        (
                            session_id,
                            event.request_id,
                        ),
                    )
                    if known is None:
                        raise LookupError(f"unknown request: {event.request_id}")
                    raise ValueError("request is no longer pending")
                received_at = datetime.now(UTC)
                if event.tool_call_id != waiting.tool_call_id:
                    raise ValueError("tool result references a different tool call")
                waiting.request.validate_result(
                    event.result,
                    received_at=received_at,
                    outcome=event.outcome,
                )
                event = event.model_copy(
                    update={
                        "received_at": received_at,
                        "causation_id": waiting.event_id,
                        "correlation_id": waiting.correlation_id,
                    }
                )
                projection.validate_reply(event)
            elif isinstance(event, ExtensionEvent):
                if event.phase != "input" or event.in_reply_to is None:
                    raise ValueError("only extension replies may enter the inbox")
                existing = await codec.fetch_optional(
                    connection,
                    """SELECT event_json FROM inbox_events
                       WHERE session_id = ?
                         AND json_extract(event_json, '$.event_type') = 'extension_event'
                         AND json_extract(event_json, '$.in_reply_to') = ?""",
                    (session_id, event.in_reply_to),
                )
                if existing is not None:
                    prior = codec.stored_event(existing, session_id)
                    if not isinstance(prior, ExtensionEvent) or codec.canonical_json(
                        prior.model_dump(mode="json", exclude={"event_id"})
                    ) != codec.canonical_json(event.model_dump(mode="json", exclude={"event_id"})):
                        raise ValueError("request already has a different extension response")
                    await connection.commit()
                    return EnqueueResult(event=prior, created=False)
                request_row = await codec.fetch_optional(
                    connection,
                    "SELECT event_json FROM events WHERE session_id = ? AND event_id = ?",
                    (session_id, event.in_reply_to),
                )
                if request_row is None:
                    raise LookupError(f"unknown extension request: {event.in_reply_to}")
                request = codec.stored_event(request_row, session_id)
                if not isinstance(request, ExtensionEvent):
                    raise ValueError("extension reply requires an extension request")
                request.validate_reply(event)
                if (
                    await codec.fetch_optional(
                        connection, "SELECT 1 FROM events WHERE event_id = ?", (event.event_id,)
                    )
                    is not None
                ):
                    raise ValueError("extension response event_id is already committed")
                projection = await self._read_scheduling(connection, session_id)
                projection.validate_reply(event)
            cursor = await connection.execute(
                """
                INSERT OR IGNORE INTO inbox_events (
                    event_id, session_id, event_json, created_at
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    session_id,
                    event.model_dump_json(),
                    now,
                ),
            )
            created = cursor.rowcount == 1
            if created:
                await self._refresh_scheduling(connection, session_id)
            await connection.commit()
            row = await codec.fetch_one(
                connection,
                """
                SELECT session_id, event_json
                FROM inbox_events
                WHERE event_id = ?
                """,
                (event.event_id,),
            )
        if codec.text_column(row, "session_id") != session_id:
            raise ValueError(f"event_id reused in a different agent session: {event.event_id}")
        persisted = codec.stored_event(row, session_id)
        if not isinstance(persisted, UserMessageEvent | ToolCallFinishedEvent | ExtensionEvent):
            raise TypeError("unsupported inbox event")
        if not isinstance(event, UserMessageEvent) and persisted != event:
            raise ValueError("input response event_id reused")
        return EnqueueResult(event=persisted, created=created)

    async def promote_next(
        self,
        *,
        session_id: SessionId,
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
                    owner=owner,
                    lease_seconds=lease_seconds,
                )
                projection = await self._read_scheduling(connection, session_id)
                row = await codec.fetch_optional(
                    connection,
                    """
                    SELECT inbox_index, event_json
                    FROM inbox_events
                    WHERE session_id = ?
                      AND consumed_event_index IS NULL
                      AND (
                          (? IS NULL
                            AND json_extract(event_json, '$.event_type') = 'user_message')
                          OR (json_extract(event_json, '$.event_type') = 'extension_event'
                              AND json_extract(event_json, '$.in_reply_to') = ?)
                      )
                    ORDER BY inbox_index
                    LIMIT 1
                    """,
                    (
                        session_id,
                        request_id,
                        request_id,
                    ),
                )
                if row is None:
                    await connection.commit()
                    return None

                next_index = await self._next_index(connection, session_id)
                event = codec.stored_event(row, session_id)
                if request_id is not None:
                    projection = await self._read_scheduling(connection, session_id)
                    if not isinstance(event, ExtensionEvent):
                        raise TypeError("response inbox entry has an invalid event type")
                    projection.validate_reply(event)
                stored = await self._insert_event(
                    connection,
                    session_id=session_id,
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
                await self._touch_session(connection, session_id)
                await connection.commit()
                return stored
            except BaseException:
                await connection.rollback()
                raise

    async def _pending_result(
        self, connection: aiosqlite.Connection, session_id: SessionId, operation_id: str
    ) -> CallResultEvent | None:
        row = await codec.fetch_optional(
            connection,
            """SELECT event_json FROM inbox_events
               WHERE session_id = ? AND consumed_event_index IS NULL
                 AND json_extract(event_json, '$.event_type')
                     IN ('model_call_finished', 'tool_call_finished')
                 AND COALESCE(json_extract(event_json, '$.operation_id'),
                              json_extract(event_json, '$.tool_call_id')) = ?""",
            (session_id, operation_id),
        )
        if row is None:
            return None
        event = codec.stored_event(row, session_id)
        if not isinstance(event, ModelCallFinishedEvent | ToolCallFinishedEvent):
            raise TypeError("invalid pending call result")
        return event

    async def _stage_result(
        self, connection: aiosqlite.Connection, session_id: SessionId, event: CallResultEvent
    ) -> None:
        await connection.execute(
            """INSERT INTO inbox_events (event_id, session_id, event_json, created_at)
               VALUES (?, ?, ?, ?)""",
            (event.event_id, session_id, event.model_dump_json(), _utc_now_text()),
        )
        await self._refresh_scheduling(connection, session_id)

    async def pending_result(
        self,
        *,
        session_id: SessionId,
        operation_id: str,
        owner: str,
        lease_seconds: int,
    ) -> CallResultEvent | None:
        async with self._connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            try:
                await self._fence_run(
                    connection, session_id=session_id, owner=owner, lease_seconds=lease_seconds
                )
                result = await self._pending_result(connection, session_id, operation_id)
                if result is None:
                    projection = await self._read_scheduling(connection, session_id)
                    waiting = projection.waiting if not projection.blocked else None
                    if (
                        waiting is not None
                        and waiting.operation_id == operation_id
                        and waiting.request.expires_at is not None
                        and waiting.request.expires_at <= datetime.now(UTC)
                    ):
                        result = ToolCallFinishedEvent(
                            session_id=session_id,
                            tool_call_id=operation_id,
                            request_id=waiting.request.request_id,
                            received_at=datetime.now(UTC),
                            causation_id=waiting.event_id,
                            correlation_id=waiting.correlation_id,
                            outcome="failed",
                            result="tool call expired",
                        )
                        await self._stage_result(connection, session_id, result)
                await connection.commit()
                return result
            except BaseException:
                await connection.rollback()
                raise

    async def stage_result(
        self,
        *,
        session_id: SessionId,
        owner: str,
        lease_seconds: int,
        event: CallResultEvent,
    ) -> CallResultEvent:
        codec.validate_event_owner(event, session_id)
        async with self._connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            try:
                await self._fence_run(
                    connection, session_id=session_id, owner=owner, lease_seconds=lease_seconds
                )
                projection = await self._read_scheduling(connection, session_id)
                if projection.active_operation_id != event.operation_id or projection.blocked:
                    raise ValueError("result does not belong to a runnable operation")
                previous = await self._pending_result(connection, session_id, event.operation_id)
                if previous is not None:
                    if previous != event:
                        raise ValueError("operation already has a different pending result")
                else:
                    await self._stage_result(connection, session_id, event)
                await connection.commit()
                return event
            except BaseException:
                await connection.rollback()
                raise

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
        for event in events:
            codec.validate_event_owner(event, session_id)
        async with self._connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            try:
                await self._fence_run(
                    connection,
                    session_id=session_id,
                    owner=owner,
                    lease_seconds=lease_seconds,
                )
                actual_next_index = await self._next_index(connection, session_id)
                if actual_next_index != expected_next_index:
                    raise ConcurrencyError(
                        f"expected next index {expected_next_index}, got {actual_next_index}"
                    )
                previous = (
                    await self._read_scheduling(connection, session_id)
                    if consume_result is not None
                    else None
                )
                stored: list[EventEnvelope] = []
                for offset, event in enumerate(events):
                    stored.append(
                        await self._insert_event(
                            connection,
                            session_id=session_id,
                            event_index=expected_next_index + offset,
                            event=event,
                        )
                    )
                if consume_result is not None:
                    pending = await codec.fetch_optional(
                        connection,
                        """SELECT event_json FROM inbox_events
                           WHERE session_id = ? AND event_id = ?
                             AND consumed_event_index IS NULL""",
                        (session_id, consume_result),
                    )
                    if pending is None:
                        raise ValueError("pending result does not exist or was already consumed")
                    result = codec.stored_event(pending, session_id)
                    if not isinstance(result, ModelCallFinishedEvent | ToolCallFinishedEvent):
                        raise ValueError("only call results may be acknowledged by append")
                    final = next(
                        (
                            envelope
                            for envelope in stored
                            if isinstance(
                                envelope.event, ModelCallFinishedEvent | ToolCallFinishedEvent
                            )
                            and envelope.event.operation_id == result.operation_id
                        ),
                        None,
                    )
                    if final is None:
                        raise ValueError(
                            "acknowledgement requires a final result in the same batch"
                        )
                    if final.event != result and not (
                        previous is not None
                        and previous.blocked
                        and previous.active_operation_id == result.operation_id
                    ):
                        raise ValueError("final result differs from the staged result")
                    await connection.execute(
                        """UPDATE inbox_events SET consumed_event_index = ?
                           WHERE session_id = ? AND event_id = ?""",
                        (final.event_index, session_id, consume_result),
                    )
                if stored:
                    await self._touch_session(connection, session_id)
                await connection.commit()
                return stored
            except BaseException:
                await connection.rollback()
                raise

    async def read_history(
        self,
        *,
        session_id: SessionId,
        index: int = 0,
    ) -> list[EventEnvelope]:
        async with self._connect() as connection:
            cursor = await connection.execute(
                """
                SELECT event_index, event_json, recorded_at
                FROM events
                WHERE session_id = ? AND event_index >= ?
                ORDER BY event_index
                """,
                (
                    session_id,
                    index,
                ),
            )
            rows = await cursor.fetchall()
        return [
            EventEnvelope(
                event_index=codec.int_column(row, "event_index"),
                recorded_at=datetime.fromisoformat(codec.text_column(row, "recorded_at")),
                event=codec.stored_event(row, session_id),
            )
            for row in rows
        ]

    async def claim_tool_call(
        self,
        *,
        session_id: SessionId,
        operation: ToolCallRequestedEvent,
        owner: str,
    ) -> ToolExecutionClaim:
        if not isinstance(operation, ToolCallRequestedEvent):
            raise ValueError("tool execution requires a tool operation")
        codec.validate_event_owner(operation, session_id)
        arguments_json = codec.canonical_json(operation.arguments)
        async with self._connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            try:
                await self._assert_owner(connection, session_id, owner)
                cursor = await connection.execute(
                    """
                    INSERT OR IGNORE INTO tool_executions (
                        session_id, tool_call_id,
                        tool_name, arguments_json, status, started_at, execution_owner
                    ) VALUES (?, ?, ?, ?, 'started', ?, ?)
                    """,
                    (
                        session_id,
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
                      AND tool_call_id = ?
                    """,
                    (
                        session_id,
                        operation.operation_id,
                    ),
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
            return ToolCallClaimed()
        status = codec.text_column(row, "status")
        if status == "started":
            return ToolCallUncertain()
        if status != "completed":
            raise ValueError(f"invalid tool execution status: {status}")
        outcome_text = codec.optional_text_column(row, "outcome")
        result_json = codec.optional_text_column(row, "result_json")
        if outcome_text is None or result_json is None:
            raise ValueError("completed tool execution is missing its result")
        return ToolCallCompleted(
            outcome=codec.TOOL_OUTCOME_ADAPTER.validate_python(outcome_text),
            result=codec.JSON_VALUE_ADAPTER.validate_json(result_json),
        )

    async def complete_tool_call(
        self,
        *,
        session_id: SessionId,
        tool_call_id: str,
        outcome: ToolOutcome,
        result: JsonValue,
        owner: str,
    ) -> ToolCallCompleted:
        result_json = codec.canonical_json(result)
        async with self._connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            try:
                await self._assert_owner(connection, session_id, owner)
                cursor = await connection.execute(
                    """
                    UPDATE tool_executions
                    SET status = 'completed',
                        outcome = ?,
                        result_json = ?,
                        completed_at = ?
                    WHERE session_id = ?
                      AND tool_call_id = ?
                      AND status = 'started'
                      AND execution_owner = ?
                    """,
                    (
                        outcome,
                        result_json,
                        _utc_now_text(),
                        session_id,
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
        return ToolCallCompleted(outcome=outcome, result=result)

    async def _assert_owner(
        self,
        connection: aiosqlite.Connection,
        session_id: SessionId,
        owner: str,
    ) -> None:
        row = await codec.fetch_optional(
            connection,
            """
            SELECT 1 FROM agent_sessions
            WHERE session_id = ? AND run_owner = ?
              AND run_lease_until > ?
            """,
            (
                session_id,
                owner,
                _utc_now_text(),
            ),
        )
        if row is None:
            raise RunLeaseLostError(f"run lease lost for {session_id}")

    async def read_response(
        self, *, session_id: SessionId, request_id: str
    ) -> ToolCallFinishedEvent | None:
        async with self._connect() as connection:
            row = await codec.fetch_optional(
                connection,
                """
                SELECT event_json FROM inbox_events
                WHERE session_id = ?
                  AND json_extract(event_json, '$.event_type')
                      = 'tool_call_finished'
                  AND json_extract(event_json, '$.request_id') = ?
                """,
                (
                    session_id,
                    request_id,
                ),
            )
        if row is None:
            return None
        event = codec.stored_event(row, session_id)
        if not isinstance(event, ToolCallFinishedEvent):
            raise TypeError("response inbox entry has an invalid event type")
        return event

    async def ready_sessions(
        self,
        *,
        limit: int = 100,
        binding: SessionBinding | None = None,
        unhandled_tools: tuple[str, ...] | None = None,
    ) -> list[SessionId]:
        if limit < 1:
            raise ValueError("limit must be positive")
        binding_filter = "AND s.binding_json = ?" if binding is not None else ""
        candidates = """
            SELECT session_id, ready_at AS due_at, updated_at
            FROM scheduling_projection WHERE ready_at <= ?
        """
        parameters: tuple[object, ...] = (_utc_now_text(),)
        if unhandled_tools is not None:
            # Consumer availability is process wiring, not persisted tool semantics.
            candidates += """
                UNION ALL
                SELECT session_id, updated_at AS due_at, updated_at
                FROM scheduling_projection
                WHERE json_extract(state_json, '$.waiting.event_type') = 'tool_call_dispatched'
                  AND json_extract(state_json, '$.event_wait') IS NULL
                  AND json_extract(state_json, '$.blocked') = 0
            """
            if unhandled_tools:
                placeholders = ", ".join("?" for _ in unhandled_tools)
                candidates += (
                    f" AND json_extract(state_json, '$.waiting.tool_name') NOT IN ({placeholders})"
                )
                parameters += unhandled_tools
        parameters += (_utc_now_text(),)
        if binding is not None:
            parameters += (binding.canonical_json(),)
        parameters += (limit,)
        grouping = "GROUP BY p.session_id" if unhandled_tools is not None else ""
        ordering = "MIN(p.due_at)" if unhandled_tools is not None else "p.due_at"
        async with self._connect() as connection:
            cursor = await connection.execute(
                f"""
                WITH candidates AS ({candidates})
                SELECT p.session_id
                FROM candidates AS p
                JOIN agent_sessions AS s
                  ON s.session_id = p.session_id
                WHERE (s.run_owner IS NULL OR s.run_lease_until <= ?)
                  {binding_filter}
                {grouping}
                ORDER BY {ordering}, p.updated_at, p.session_id
                LIMIT ?
                """,
                parameters,
            )
            rows = await cursor.fetchall()
        return [codec.text_column(row, "session_id") for row in rows]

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
    ) -> int:
        row = await codec.fetch_one(
            connection,
            """
            SELECT COALESCE(MAX(event_index) + 1, 0) AS next_index
            FROM events
            WHERE session_id = ?
            """,
            (session_id,),
        )
        return codec.int_column(row, "next_index")

    async def _read_scheduling(
        self,
        connection: aiosqlite.Connection,
        session_id: SessionId,
    ) -> SessionScheduler:
        row = await codec.fetch_optional(
            connection,
            """SELECT state_json FROM scheduling_projection
               WHERE session_id = ?""",
            (session_id,),
        )
        if row is None:
            raise ValueError("missing scheduling projection; run rebuild_scheduling_projection()")
        return SessionScheduler.model_validate_json(codec.text_column(row, "state_json"))

    async def _refresh_scheduling(
        self,
        connection: aiosqlite.Connection,
        session_id: SessionId,
        state: SessionScheduler | None = None,
    ) -> None:
        if state is None:
            state = await self._read_scheduling(connection, session_id)
        request_id = state.waiting.request.request_id if state.waiting is not None else None
        row = await codec.fetch_one(
            connection,
            """SELECT updated_at,
                EXISTS(SELECT 1 FROM inbox_events
                    WHERE session_id = ? AND consumed_event_index IS NULL
                      AND json_extract(event_json, '$.event_type') = 'user_message')
                    AS pending_message,
                EXISTS(SELECT 1 FROM inbox_events
                    WHERE session_id = ? AND consumed_event_index IS NULL
                      AND json_extract(event_json, '$.event_type')
                          = 'tool_call_finished'
                      AND json_extract(event_json, '$.request_id') = ?)
                    AS pending_response,
                EXISTS(SELECT 1 FROM inbox_events
                    WHERE session_id = ? AND consumed_event_index IS NULL
                      AND json_extract(event_json, '$.event_type') = 'extension_event'
                      AND json_extract(event_json, '$.in_reply_to')
                          IN (SELECT value FROM json_each(?)))
                    AS pending_event
                FROM agent_sessions WHERE session_id = ?""",
            (
                session_id,
                session_id,
                request_id,
                session_id,
                codec.canonical_json(list(state.reply_dependencies)),
                session_id,
            ),
        )
        updated_at = codec.text_column(row, "updated_at")
        await connection.execute(
            """UPDATE scheduling_projection SET state_json = ?, ready_at = ?, updated_at = ?
               WHERE session_id = ?""",
            (
                state.model_dump_json(),
                state.ready_at(
                    updated_at=updated_at,
                    pending_message=bool(codec.int_column(row, "pending_message")),
                    pending_response=bool(codec.int_column(row, "pending_response")),
                    pending_event=bool(codec.int_column(row, "pending_event")),
                ),
                updated_at,
                session_id,
            ),
        )

    async def rebuild_scheduling_projection(self) -> None:
        """Rebuild disposable scheduling data from events and pending inbox entries.

        This explicit maintenance transaction blocks writers. It does not
        read/write the authoritative tool execution ledger.
        """
        async with self._connect() as connection:
            await connection.execute("BEGIN IMMEDIATE")
            try:
                await connection.execute("DROP TABLE IF EXISTS scheduling_projection")
                for statement in SCHEDULING_DDL:
                    await connection.execute(statement)
                cursor = await connection.execute(
                    "SELECT session_id, updated_at FROM agent_sessions"
                )
                async for row in cursor:
                    session_id = codec.text_column(row, "session_id")
                    state = SessionScheduler()
                    events = await connection.execute(
                        """SELECT event_index, event_json FROM events
                           WHERE session_id = ? ORDER BY event_index""",
                        (session_id,),
                    )
                    async for entry in events:
                        if codec.int_column(entry, "event_index") != state.next_event_index:
                            raise ValueError(
                                "non-contiguous event stream during scheduling rebuild"
                            )
                        state.apply(codec.stored_event(entry, session_id))
                    await connection.execute(
                        """INSERT INTO scheduling_projection
                           (session_id, state_json, updated_at)
                           VALUES (?, ?, ?)""",
                        (
                            session_id,
                            state.model_dump_json(),
                            codec.text_column(row, "updated_at"),
                        ),
                    )
                    await self._refresh_scheduling(connection, session_id, state)
                await connection.commit()
            except BaseException:
                await connection.rollback()
                raise

    async def _fence_run(
        self,
        connection: aiosqlite.Connection,
        *,
        session_id: SessionId,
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
              AND run_owner = ?
              AND run_lease_until > ?
            """,
            (
                lease_until.isoformat(),
                session_id,
                owner,
                now.isoformat(),
            ),
        )
        if cursor.rowcount != 1:
            raise RunLeaseLostError(f"run lease lost for {session_id}")

    async def _insert_event(
        self,
        connection: aiosqlite.Connection,
        *,
        session_id: SessionId,
        event_index: int,
        event: Event,
        recorded_at: datetime | None = None,
    ) -> EventEnvelope:
        codec.validate_event_owner(event, session_id)
        recorded_at = recorded_at or datetime.now(UTC)
        state = await self._read_scheduling(connection, session_id)
        if state.next_event_index != event_index:
            raise ValueError("stale scheduling projection; run rebuild_scheduling_projection()")
        if event.dependencies:
            row = await codec.fetch_one(
                connection,
                """SELECT COUNT(*) AS found FROM events
                   WHERE session_id = ? AND event_id IN (SELECT value FROM json_each(?))""",
                (session_id, codec.canonical_json(list(event.dependencies))),
            )
            if codec.int_column(row, "found") != len(event.dependencies):
                raise ValueError("event dependency references an unknown or future event")
            if not isinstance(event, CallRequestedEvent | CallAwaitingEvent) and (
                state.pending_dependencies(event)
            ):
                raise ValueError("event dependencies must finish before committing this fact")
        await connection.execute(
            """
            INSERT INTO events (
                session_id, event_index, event_id, event_json, recorded_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                session_id,
                event_index,
                event.event_id,
                event.model_dump_json(),
                recorded_at.isoformat(),
            ),
        )
        state.apply(event)
        await self._refresh_scheduling(connection, session_id, state)
        return EventEnvelope(
            event_index=event_index,
            recorded_at=recorded_at,
            event=event,
        )

    async def _touch_session(
        self,
        connection: aiosqlite.Connection,
        session_id: SessionId,
    ) -> None:
        cursor = await connection.execute(
            """
            UPDATE agent_sessions
            SET updated_at = ?
            WHERE session_id = ?
            """,
            (
                _utc_now_text(),
                session_id,
            ),
        )
        if cursor.rowcount != 1:
            raise LookupError(f"agent session does not exist: {session_id}")
        await self._refresh_scheduling(connection, session_id)


def _utc_now_text() -> str:
    return datetime.now(UTC).isoformat()


def _same_client_result(prior: Event, incoming: ToolCallFinishedEvent) -> bool:
    if isinstance(prior, ToolCallFinishedEvent) and isinstance(incoming, ToolCallFinishedEvent):
        return (
            prior.tool_call_id == incoming.tool_call_id
            and prior.request_id == incoming.request_id
            and prior.outcome == incoming.outcome
            and codec.canonical_json(prior.result) == codec.canonical_json(incoming.result)
        )
    return False
