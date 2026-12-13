"""SQLite store schema initialization, migrations, and WAL connection reuse."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import pytest

from duraagent.harness.domain import (
    CallStartedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelToolCall,
    Session,
    SessionChoices,
    SessionCreatedEvent,
    ToolCallRequestEvent,
    UserInputEvent,
)
from duraagent.harness.testing import MOCK_MODEL
from duraagent.services.infrastructure.storage.sqlite import (
    CURRENT_SCHEMA_VERSION,
    MIGRATIONS,
    IncompatibleSchemaVersionError,
    SchemaMigration,
    SqliteStore,
)
from tests._support.spec import spec


@spec(
    given="a fresh SQLite database",
    when="initialize() runs once and again",
    then="stamp CURRENT_SCHEMA_VERSION and treat repeated calls as idempotent no-ops",
)
async def test_sqlite_store_initialize_creates_current_schema_version_and_is_idempotent(
    tmp_path: Path,
):
    ticks = iter(
        [
            datetime(2030, 1, 1, 0, 0, 0, tzinfo=UTC),
            datetime(2030, 1, 1, 0, 0, 1, tzinfo=UTC),
            datetime(2030, 1, 1, 0, 0, 2, tzinfo=UTC),
        ]
    )
    store = SqliteStore(location=tmp_path, now=lambda: next(ticks))
    assert await store.schema_version() == 0

    await store.initialize()
    assert await store.schema_version() == CURRENT_SCHEMA_VERSION

    with closing(sqlite3.connect(store.path)) as conn:
        user_version = conn.execute("PRAGMA user_version").fetchone()[0]
        rows_before = conn.execute(
            "SELECT version, name, applied_at FROM schema_migrations ORDER BY version"
        ).fetchall()

    assert user_version == CURRENT_SCHEMA_VERSION
    assert [(v, n) for v, n, _ in rows_before] == [(m.version, m.name) for m in MIGRATIONS]

    await store.initialize()

    with closing(sqlite3.connect(store.path)) as conn:
        rows_after = conn.execute(
            "SELECT version, name, applied_at FROM schema_migrations ORDER BY version"
        ).fetchall()

    assert rows_after == rows_before


@spec(
    given="a SQLite database stamped with a future schema version",
    when="initialize() runs",
    then="fail fast with IncompatibleSchemaVersionError",
)
@pytest.mark.parametrize("mode", ["table_only", "pragma_only", "both"])
async def test_sqlite_store_initialize_fails_fast_on_future_schema_version(
    tmp_path: Path, mode: str
):
    clock = lambda: datetime(2030, 1, 1, tzinfo=UTC)  # noqa: E731
    store = SqliteStore(location=tmp_path, now=clock)
    await store.initialize()

    future_version = CURRENT_SCHEMA_VERSION + 1
    with closing(sqlite3.connect(store.path)) as conn, conn:
        if mode in {"table_only", "both"}:
            conn.execute(
                "INSERT INTO schema_migrations(version, name, applied_at) VALUES (?, ?, ?)",
                (future_version, "future_feature", "2031-01-01T00:00:00+00:00"),
            )
        if mode in {"pragma_only", "both"}:
            conn.execute(f"PRAGMA user_version = {future_version}")

    reopened = SqliteStore(location=tmp_path, now=clock)
    with pytest.raises(IncompatibleSchemaVersionError) as caught:
        await reopened.initialize()

    assert caught.value.found_version == future_version
    assert caught.value.max_supported_version == CURRENT_SCHEMA_VERSION
    assert str(future_version) in str(caught.value)
    assert str(CURRENT_SCHEMA_VERSION) in str(caught.value)


@spec(
    given="a SQLite migration that fails midway",
    when="initialize() aborts",
    then="roll back DDL and DML changes and leave the recorded schema version intact",
)
async def test_sqlite_store_initialize_rolls_back_failed_migration(tmp_path: Path):
    clock = lambda: datetime(2030, 1, 1, tzinfo=UTC)  # noqa: E731
    store = SqliteStore(location=tmp_path, now=clock)
    await store.initialize()
    created = SessionCreatedEvent(
        session_id="session",
        config=SessionChoices(max_operations_per_run=8, model=MOCK_MODEL),
    )
    assert await store.create_session(event=created)

    def broken_migration(conn: sqlite3.Connection) -> None:
        conn.execute("CREATE TABLE partial_table (id INTEGER PRIMARY KEY)")
        conn.execute("UPDATE sessions SET idle = 1 WHERE session_id = 'session'")
        raise RuntimeError("simulated migration failure")

    failing_store = SqliteStore(
        location=tmp_path,
        now=clock,
        migrations=(
            *MIGRATIONS,
            SchemaMigration(
                version=CURRENT_SCHEMA_VERSION + 1,
                name="broken",
                apply=broken_migration,
            ),
        ),
    )
    with pytest.raises(RuntimeError, match="simulated migration failure"):
        await failing_store.initialize()

    assert await store.schema_version() == CURRENT_SCHEMA_VERSION
    with closing(sqlite3.connect(store.path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == CURRENT_SCHEMA_VERSION
        versions = [
            row[0] for row in conn.execute("SELECT version FROM schema_migrations ORDER BY version")
        ]
        assert versions == [m.version for m in MIGRATIONS]
        partial = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='partial_table'"
        ).fetchone()
        assert partial is None
        idle = conn.execute("SELECT idle FROM sessions WHERE session_id='session'").fetchone()[0]
        assert idle == 0


@spec(
    given="a legacy v1 SQLite database containing sessions.inflight_call_id",
    when="initialize() runs",
    then="upgrade and backfill inflight_calls idempotently",
)
async def test_sqlite_store_initialize_backfills_legacy_inflight_call_id(tmp_path: Path):
    clock = lambda: datetime(2030, 1, 1, tzinfo=UTC)  # noqa: E731
    store = SqliteStore(location=tmp_path, now=clock)
    await store.initialize()

    created = SessionCreatedEvent(
        session_id="session",
        config=SessionChoices(max_operations_per_run=8, model=MOCK_MODEL),
    )
    assert await store.create_session(event=created)
    user = UserInputEvent(session_id="session", content="Run two tools")
    await store.enqueue(session_id="session", item=user)
    assert await store.acquire_run(session_id="session", owner="run-1", lease_seconds=60)
    await store.begin_turn(session_id="session", owner="run-1")

    m1 = ModelCallRequestEvent(session_id="session")
    tc1 = ModelToolCall(tool_call_id="tc-1", name="work", arguments={"k": "1"})
    tc2 = ModelToolCall(tool_call_id="tc-2", name="work", arguments={"k": "2"})
    m1_start = CallStartedEvent(session_id="session", call_id=m1.call_id)
    m1_res = ModelResultEvent(
        session_id="session",
        call_id=m1.call_id,
        content="",
        tool_calls=(tc1, tc2),
    )
    await store.append(
        session_id="session",
        owner="run-1",
        lease_seconds=60,
        expected_next_index=2,
        events=(m1, m1_start, m1_res),
        consume_inputs=(user.event_id,),
    )
    history = (await store.read_snapshot(session_id="session")).history
    replayed = Session.replay(entry.event for entry in history)
    req1 = replayed.calls[m1.call_id].derive(
        ToolCallRequestEvent(session_id="session", name="work", arguments={"k": "1"}),
        point="result",
        key="tc-1",
    )
    req2 = replayed.calls[m1.call_id].derive(
        ToolCallRequestEvent(session_id="session", name="work", arguments={"k": "2"}),
        point="result",
        key="tc-2",
    )
    await store.append(
        session_id="session",
        owner="run-1",
        lease_seconds=60,
        expected_next_index=len(history),
        events=(req1, req2),
    )

    # Simulate a legacy v1 DB: no inflight_calls, no schema_migrations, user_version=0.
    with closing(sqlite3.connect(store.path)) as conn, conn:
        conn.execute("DROP TABLE inflight_calls")
        conn.execute("DROP TABLE schema_migrations")
        conn.execute("PRAGMA user_version = 0")
        conn.execute(
            "UPDATE sessions SET operations=1, inflight_call_id=? WHERE session_id='session'",
            (req1.call_id,),
        )

    upgraded = SqliteStore(location=tmp_path, now=clock)
    await upgraded.initialize()
    # Calling initialize() a second time must be idempotent.
    await upgraded.initialize()

    assert await upgraded.schema_version() == CURRENT_SCHEMA_VERSION
    with closing(sqlite3.connect(store.path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == CURRENT_SCHEMA_VERSION
        versions = [
            row[0] for row in conn.execute("SELECT version FROM schema_migrations ORDER BY version")
        ]
        assert versions == [1, 2, 3]

    turn_before = await upgraded.read_turn(session_id="session")
    assert turn_before is not None
    assert turn_before.inflight_call_id == req1.call_id
    assert turn_before.inflight_call_ids == (req1.call_id,)

    # Reserving the sibling tool must preserve the legacy in-flight call alongside the new one.
    await upgraded.begin_operation(
        session_id="session",
        owner="run-1",
        call_id=req2.call_id,
        expected_next_index=7,
    )
    turn_after = await upgraded.read_turn(session_id="session")
    assert turn_after is not None
    assert turn_after.inflight_call_id == req1.call_id
    assert turn_after.inflight_call_ids == (req1.call_id, req2.call_id)
    assert turn_after.operations == 2


@spec(
    given="an unversioned SQLite database that already has inflight_calls",
    when="initialize() runs",
    then="stamp the schema version without losing existing rows",
)
async def test_sqlite_store_initialize_stamps_legacy_unversioned_db_with_inflight_calls(
    tmp_path: Path,
):
    clock = lambda: datetime(2030, 1, 1, tzinfo=UTC)  # noqa: E731
    store = SqliteStore(location=tmp_path, now=clock)
    await store.initialize()

    created = SessionCreatedEvent(
        session_id="session",
        config=SessionChoices(max_operations_per_run=8, model=MOCK_MODEL),
    )
    assert await store.create_session(event=created)
    with closing(sqlite3.connect(store.path)) as conn, conn:
        conn.execute(
            "UPDATE sessions SET turn_id='t-1', operations=2, inflight_call_id='c-1' "
            "WHERE session_id='session'"
        )
        conn.execute(
            "INSERT INTO inflight_calls(session_id, call_id, position) VALUES "
            "('session', 'c-1', 0), ('session', 'c-2', 1)"
        )
        conn.execute("DROP TABLE schema_migrations")
        conn.execute("PRAGMA user_version = 0")

    reopened = SqliteStore(location=tmp_path, now=clock)
    await reopened.initialize()

    assert await reopened.schema_version() == CURRENT_SCHEMA_VERSION
    turn = await reopened.read_turn(session_id="session")
    assert turn is not None
    assert turn.inflight_call_ids == ("c-1", "c-2")


@spec(
    given="repeated idle reads on SqliteStore",
    when="queries execute",
    then="reuse one persistent WAL connection instead of recreating -shm/-wal files",
)
async def test_sqlite_store_reuses_persistent_connection_without_wal_churn(tmp_path: Path):
    clock = lambda: datetime(2030, 1, 1, tzinfo=UTC)  # noqa: E731
    store = SqliteStore(location=tmp_path, now=clock)
    await store.initialize()

    # Warm up the persistent WAL connection.
    assert await store.pending_sessions() == ()
    assert await store.list_sessions() == ()
    dir_mtime_before = tmp_path.stat().st_mtime_ns

    for _ in range(25):
        assert await store.pending_sessions() == ()
        assert await store.list_sessions() == ()

    # Directory mtime must remain untouched because -shm/-wal are not unlinked and recreated.
    assert tmp_path.stat().st_mtime_ns == dir_mtime_before

    store.close()
    # Reconnecting on demand after close remains safe.
    assert await store.list_sessions() == ()
    store.close()
