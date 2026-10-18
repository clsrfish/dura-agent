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
from dura_agent.core.approval import validate_approval
from dura_agent.core.events import (
    ApprovalExpiredEvent,
    ApprovalRequestedEvent,
    ApprovalResolvedEvent,
    Event,
    SessionStartedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    UserMessageEvent,
)
from dura_agent.core.operations import Operation
from dura_agent.core.session import AgentSessionRecord
from dura_agent.core.session.models import SessionBinding, SessionId
from dura_agent.core.session.state import SessionProgress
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
                        SessionProgress().model_dump_json(),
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
            await connection.commit()
            row = await codec.fetch_one(
                connection,
                """
                SELECT created_at, updated_at, config_json, binding_json, metadata_json
                FROM agent_sessions
                WHERE session_id = ?
                """,
                (session_id,),
            )
            creation = await codec.fetch_one(
                connection,
                "SELECT event_index, event_json, recorded_at FROM events "
                "WHERE session_id = ? AND event_index = 0",
                (session_id,),
            )
        record = codec.session_record(session_id, row)
        if (
            record.config != event.config
            or not record.binding.matches(event.binding)
            or record.metadata != event.metadata
        ):
            raise ValueError("agent session already exists with different configuration")
        stored = codec.stored_event(creation, session_id)
        if not isinstance(stored, SessionStartedEvent):
            raise ValueError("Session history must start with its creation fact")
        if (
            stored.config != record.config
            or not stored.binding.matches(record.binding)
            or stored.metadata != record.metadata
        ):
            raise ValueError("Session record differs from its creation fact")
        return EventEnvelope(
            event=stored,
            event_index=0,
            recorded_at=datetime.fromisoformat(codec.text_column(creation, "recorded_at")),
        )

    async def read_session(
        self,
        *,
        session_id: SessionId,
    ) -> AgentSessionRecord | None:
        async with self._connect() as connection:
            row = await codec.fetch_optional(
                connection,
                """
                SELECT created_at, updated_at, config_json, binding_json, metadata_json
                FROM agent_sessions
                WHERE session_id = ?
                """,
                (session_id,),
            )
        if row is None:
            return None
        return codec.session_record(session_id, row)

    async def enqueue(
        self,
        *,
        session_id: SessionId,
        event: UserMessageEvent | ApprovalResolvedEvent | ToolCallFinishedEvent,
    ) -> EnqueueResult:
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
            if isinstance(event, ApprovalResolvedEvent | ToolCallFinishedEvent):
                if not event.request_id:
                    raise ValueError("client tool result requires a pending request_id")
                if isinstance(event, ToolCallFinishedEvent) and (not event.actor_id):
                    raise ValueError("tool result requires an authenticated executor actor")
                existing = await codec.fetch_optional(
                    connection,
                    """
                    SELECT event_json FROM inbox_events
                    WHERE session_id = ?
                      AND json_extract(event_json, '$.event_type')
                          IN ('approval_resolved', 'tool_call_finished')
                      AND COALESCE(json_extract(event_json, '$.request_id'),
                                   json_extract(event_json, '$.response.request_id')) = ?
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
                    assert isinstance(prior, ApprovalResolvedEvent | ToolCallFinishedEvent)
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
                                 IN ('approval_requested', 'tool_call_dispatched')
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
                if isinstance(waiting, ApprovalRequestedEvent) and isinstance(
                    event, ApprovalResolvedEvent
                ):
                    validate_approval(waiting.request, event.response, now=received_at)
                elif isinstance(waiting, ToolCallDispatchedEvent) and isinstance(
                    event, ToolCallFinishedEvent
                ):
                    if event.tool_call_id != waiting.tool_call_id:
                        raise ValueError("tool result references a different tool call")
                    assert event.actor_id is not None
                    waiting.request.validate_result(
                        event.result,
                        actor_id=event.actor_id,
                        received_at=received_at,
                        outcome=event.outcome,
                    )
                else:
                    raise ValueError("client result type does not match the pending request")
                event = event.model_copy(
                    update={
                        "received_at": received_at,
                        "operation_id": waiting.operation_id,
                        "causation_id": waiting.event_id,
                        "correlation_id": waiting.correlation_id,
                    }
                )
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
        if not isinstance(
            persisted, UserMessageEvent | ApprovalResolvedEvent | ToolCallFinishedEvent
        ):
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
                          OR COALESCE(json_extract(event_json, '$.request_id'),
                                      json_extract(event_json, '$.response.request_id')) = ?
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
                    if request_id is not None:
                        projection = await self._read_scheduling(connection, session_id)
                        waiting = projection.waiting if not projection.blocked else None
                        if (
                            waiting is not None
                            and waiting.request.request_id == request_id
                            and waiting.request.expires_at is not None
                            and waiting.request.expires_at <= datetime.now(UTC)
                        ):
                            rejection: Event
                            if isinstance(waiting, ApprovalRequestedEvent):
                                rejection = ApprovalExpiredEvent(
                                    session_id=session_id,
                                    operation_id=waiting.operation_id,
                                    causation_id=waiting.event_id,
                                    correlation_id=waiting.correlation_id,
                                    request_id=waiting.request.request_id,
                                )
                            else:
                                rejection = ToolCallFinishedEvent(
                                    session_id=session_id,
                                    operation_id=waiting.operation_id,
                                    causation_id=waiting.event_id,
                                    correlation_id=waiting.correlation_id,
                                    tool_call_id=waiting.tool_call_id,
                                    request_id=waiting.request.request_id,
                                    outcome="failed",
                                    result="tool call expired",
                                    received_at=datetime.now(UTC),
                                )
                            stored = await self._insert_event(
                                connection,
                                session_id=session_id,
                                event_index=projection.next_event_index,
                                event=rejection,
                            )
                            await self._touch_session(connection, session_id)
                            await connection.commit()
                            return stored
                    await connection.commit()
                    return None

                next_index = await self._next_index(connection, session_id)
                event = codec.stored_event(row, session_id)
                if request_id is not None:
                    projection = await self._read_scheduling(connection, session_id)
                    if not isinstance(event, ApprovalResolvedEvent | ToolCallFinishedEvent):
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

    async def append(
        self,
        *,
        session_id: SessionId,
        owner: str,
        lease_seconds: int,
        expected_next_index: int,
        events: Sequence[Event],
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
        operation: Operation,
        owner: str,
    ) -> ToolExecutionClaim:
        if operation.kind != "tool":
            raise ValueError("tool execution requires a tool operation")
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
    ) -> ApprovalResolvedEvent | ToolCallFinishedEvent | None:
        async with self._connect() as connection:
            row = await codec.fetch_optional(
                connection,
                """
                SELECT event_json FROM inbox_events
                WHERE session_id = ?
                  AND json_extract(event_json, '$.event_type')
                      IN ('approval_resolved', 'tool_call_finished')
                  AND COALESCE(json_extract(event_json, '$.request_id'),
                               json_extract(event_json, '$.response.request_id')) = ?
                """,
                (
                    session_id,
                    request_id,
                ),
            )
        if row is None:
            return None
        event = codec.stored_event(row, session_id)
        if not isinstance(event, ApprovalResolvedEvent | ToolCallFinishedEvent):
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
    ) -> SessionProgress:
        row = await codec.fetch_optional(
            connection,
            """SELECT state_json FROM scheduling_projection
               WHERE session_id = ?""",
            (session_id,),
        )
        if row is None:
            raise ValueError("missing scheduling projection; run rebuild_scheduling_projection()")
        return SessionProgress.model_validate_json(codec.text_column(row, "state_json"))

    async def _refresh_scheduling(
        self,
        connection: aiosqlite.Connection,
        session_id: SessionId,
        state: SessionProgress | None = None,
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
                          IN ('approval_resolved', 'tool_call_finished')
                      AND COALESCE(json_extract(event_json, '$.request_id'),
                                   json_extract(event_json, '$.response.request_id')) = ?)
                    AS pending_response
                FROM agent_sessions WHERE session_id = ?""",
            (
                session_id,
                session_id,
                request_id,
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
                    state = SessionProgress()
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


def _same_client_result(
    prior: Event, incoming: ApprovalResolvedEvent | ToolCallFinishedEvent
) -> bool:
    if isinstance(prior, ApprovalResolvedEvent) and isinstance(incoming, ApprovalResolvedEvent):
        return prior.response == incoming.response
    if isinstance(prior, ToolCallFinishedEvent) and isinstance(incoming, ToolCallFinishedEvent):
        return (
            prior.tool_call_id == incoming.tool_call_id
            and prior.request_id == incoming.request_id
            and prior.actor_id == incoming.actor_id
            and prior.outcome == incoming.outcome
            and codec.canonical_json(prior.result) == codec.canonical_json(incoming.result)
        )
    return False
