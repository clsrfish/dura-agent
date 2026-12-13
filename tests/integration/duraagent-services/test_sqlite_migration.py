"""SQLite storage schema migration, backward compatibility, and version gating."""

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pytest

from duraagent.harness.codec import encode_event
from duraagent.harness.domain import (
    CallStartedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelToolCall,
    Session,
    SessionChoices,
    SessionCreatedEvent,
    ToolCallRequestEvent,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.extensions.api import BoundTool, Extension, Json, ToolContext, ToolDefinition
from duraagent.harness.runtime import ModelResponse, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.infrastructure.storage.sqlite import (
    CURRENT_SCHEMA_VERSION,
    IncompatibleSchemaVersionError,
    SqliteStore,
)
from tests._support.spec import spec

_V1_LEGACY_SCHEMA = """
CREATE TABLE sessions (
    session_id TEXT PRIMARY KEY,
    owner TEXT,
    lease_until REAL,
    ready INTEGER NOT NULL DEFAULT 0,
    turn_id TEXT,
    operations INTEGER NOT NULL DEFAULT 0,
    inflight_call_id TEXT,
    exhausted INTEGER NOT NULL DEFAULT 0,
    idle INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE history (
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    position INTEGER NOT NULL,
    event_id TEXT NOT NULL,
    data TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (session_id, event_id),
    UNIQUE (session_id, position)
);
CREATE TABLE inbox (
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    identity TEXT NOT NULL,
    call_id TEXT,
    position INTEGER NOT NULL,
    data TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending', 'staged', 'consumed')),
    PRIMARY KEY (session_id, identity),
    UNIQUE (session_id, position),
    UNIQUE (session_id, call_id)
);
CREATE TABLE executions (
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    call_id TEXT NOT NULL,
    owner TEXT NOT NULL,
    state TEXT NOT NULL,
    outcome TEXT,
    result TEXT,
    received_at TEXT,
    PRIMARY KEY (session_id, call_id)
);
"""


def _echo_extension(calls: list[str]) -> Extension:
    @dataclass(frozen=True)
    class EchoArgs:
        text: str

    async def run_echo(arguments: EchoArgs, context: ToolContext) -> Json:
        calls.append(arguments.text)
        return {"echoed": arguments.text}

    return Extension(
        id="tools",
        version="1",
        tools=(
            BoundTool(
                definition=ToolDefinition(name="echo"),
                arguments_type=EchoArgs,
                handler=run_echo,
            ),
        ),
    )


def _insert_history(
    conn: sqlite3.Connection,
    session_id: str,
    events: tuple,
    recorded_at: str,
) -> None:
    for position, event in enumerate(events):
        conn.execute(
            "INSERT INTO history VALUES (?, ?, ?, ?, ?)",
            (session_id, position, event.event_id, encode_event(event), recorded_at),
        )


def _build_legacy_v1_snapshot(db_path: Path) -> str:
    """Create a pre-versioning v1 SQLite DB with completed, multi-turn, and interrupted sessions."""
    recorded_at = datetime(2029, 12, 31, 23, 59, 0, tzinfo=UTC).isoformat()
    base_config = SessionChoices(max_operations_per_run=8, model=MOCK_MODEL)

    # 1. Completed single-turn session.
    s1_created = SessionCreatedEvent(session_id="completed-session", config=base_config)
    s1_user = UserInputEvent(session_id="completed-session", content="Hello")
    s1_m1 = ModelCallRequestEvent(session_id="completed-session")
    s1_m1_start = CallStartedEvent(session_id="completed-session", call_id=s1_m1.call_id)
    s1_m1_res = ModelResultEvent(
        session_id="completed-session", call_id=s1_m1.call_id, content="Hi there!"
    )
    s1_events = (s1_created, s1_user, s1_m1, s1_m1_start, s1_m1_res)
    Session.replay(s1_events)

    # 2. Idle multi-turn session.
    s2_created = SessionCreatedEvent(session_id="multi-turn-session", config=base_config)
    s2_u1 = UserInputEvent(session_id="multi-turn-session", content="Turn 1")
    s2_m1 = ModelCallRequestEvent(session_id="multi-turn-session")
    s2_m1_start = CallStartedEvent(session_id="multi-turn-session", call_id=s2_m1.call_id)
    s2_m1_res = ModelResultEvent(
        session_id="multi-turn-session", call_id=s2_m1.call_id, content="Reply 1"
    )
    s2_u2 = UserInputEvent(session_id="multi-turn-session", content="Turn 2")
    s2_m2 = ModelCallRequestEvent(session_id="multi-turn-session")
    s2_m2_start = CallStartedEvent(session_id="multi-turn-session", call_id=s2_m2.call_id)
    s2_m2_res = ModelResultEvent(
        session_id="multi-turn-session", call_id=s2_m2.call_id, content="Reply 2"
    )
    s2_events = (
        s2_created,
        s2_u1,
        s2_m1,
        s2_m1_start,
        s2_m1_res,
        s2_u2,
        s2_m2,
        s2_m2_start,
        s2_m2_res,
    )
    Session.replay(s2_events)

    # 3. Interrupted session with legacy sessions.inflight_call_id pointing to a Tool Call.
    s3_created = SessionCreatedEvent(session_id="interrupted-session", config=base_config)
    s3_user = UserInputEvent(session_id="interrupted-session", content="Echo hello")
    s3_m1 = ModelCallRequestEvent(session_id="interrupted-session")
    s3_m1_start = CallStartedEvent(session_id="interrupted-session", call_id=s3_m1.call_id)
    s3_tc = ModelToolCall(tool_call_id="tc-echo", name="echo", arguments={"text": "hello"})
    s3_m1_res = ModelResultEvent(
        session_id="interrupted-session",
        call_id=s3_m1.call_id,
        content="",
        tool_calls=(s3_tc,),
    )
    partial = Session.replay((s3_created, s3_user, s3_m1, s3_m1_start, s3_m1_res))
    s3_tool_req = partial.calls[s3_m1.call_id].derive(
        ToolCallRequestEvent(
            session_id="interrupted-session",
            name="echo",
            arguments={"text": "hello"},
        ),
        point="result",
        key="tc-echo",
    )
    s3_events = (s3_created, s3_user, s3_m1, s3_m1_start, s3_m1_res, s3_tool_req)
    Session.replay(s3_events)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.executescript(_V1_LEGACY_SCHEMA)
        with conn:
            conn.execute(
                "INSERT INTO sessions(session_id, ready, turn_id, operations, idle) "
                "VALUES ('completed-session', 0, 'turn-s1', 1, 1)"
            )
            _insert_history(conn, "completed-session", s1_events, recorded_at)
            conn.execute(
                "INSERT INTO inbox(session_id, identity, call_id, position, data, state) "
                "VALUES (?, ?, NULL, 0, ?, 'consumed')",
                ("completed-session", s1_user.event_id, encode_event(s1_user)),
            )

            conn.execute(
                "INSERT INTO sessions(session_id, ready, turn_id, operations, idle) "
                "VALUES ('multi-turn-session', 0, 'turn-s2', 1, 1)"
            )
            _insert_history(conn, "multi-turn-session", s2_events, recorded_at)
            for pos, evt in enumerate((s2_u1, s2_u2)):
                conn.execute(
                    "INSERT INTO inbox(session_id, identity, call_id, position, data, state) "
                    "VALUES (?, ?, NULL, ?, ?, 'consumed')",
                    ("multi-turn-session", evt.event_id, pos, encode_event(evt)),
                )

            conn.execute(
                "INSERT INTO sessions("
                "session_id, owner, lease_until, ready, turn_id, operations, inflight_call_id, idle"
                ") VALUES ('interrupted-session', 'crashed-worker', 0.0, 1, 'turn-s3', 2, ?, 0)",
                (s3_tool_req.call_id,),
            )
            _insert_history(conn, "interrupted-session", s3_events, recorded_at)
            conn.execute(
                "INSERT INTO inbox(session_id, identity, call_id, position, data, state) "
                "VALUES (?, ?, NULL, 0, ?, 'consumed')",
                ("interrupted-session", s3_user.event_id, encode_event(s3_user)),
            )

    return s3_tool_req.call_id


@spec(
    given="an older v1 SQLite snapshot",
    when="opened by the current Runtime",
    then="upgrade the schema and replay and resume all Sessions cleanly",
)
async def test_migrating_legacy_v1_snapshot_replays_and_resumes_sessions_cleanly(tmp_path: Path):
    executed_tools: list[str] = []
    tool_ext = _echo_extension(executed_tools)

    store = SqliteStore(location=tmp_path, now=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    legacy_inflight_call_id = _build_legacy_v1_snapshot(store.path)

    # Confirm pre-migration state: user_version == 0, no schema_migrations, no inflight_calls.
    with closing(sqlite3.connect(store.path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 0
        tables = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert "schema_migrations" not in tables
        assert "inflight_calls" not in tables

    provider = MockModelProvider(
        [
            ModelResponse(session_id="template", call_id="template", content="Reply 3"),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Tool echoed hello!",
            ),
        ]
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(tool_ext, provider.extension()),
        default_session_config=SessionChoices(max_operations_per_run=8, model=MOCK_MODEL),
    )
    await runtime.initialize()

    # Verify schema upgraded to CURRENT_SCHEMA_VERSION.
    assert await store.schema_version() == CURRENT_SCHEMA_VERSION
    with closing(sqlite3.connect(store.path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == CURRENT_SCHEMA_VERSION
        applied = conn.execute(
            "SELECT version, name FROM schema_migrations ORDER BY version"
        ).fetchall()
        assert applied == [(1, "baseline"), (2, "inflight_calls"), (3, "fork_requests")]

    # 1. Completed session replays cleanly with full history intact.
    completed = await runtime.restore(session_id="completed-session")
    assert len(completed.history) == 5
    assert completed.active_call is None
    assert [e.content for e in completed.history if isinstance(e, ModelResultEvent)] == [
        "Hi there!"
    ]

    # 2. Multi-turn idle session replays cleanly and accepts a new turn.
    multi = await runtime.restore(session_id="multi-turn-session")
    assert [e.content for e in multi.history if isinstance(e, ModelResultEvent)] == [
        "Reply 1",
        "Reply 2",
    ]
    await runtime.submit_message(session_id="multi-turn-session", content="Turn 3")
    await runtime.run(session_id="multi-turn-session")
    multi_after = await runtime.restore(session_id="multi-turn-session")
    assert [e.content for e in multi_after.history if isinstance(e, ModelResultEvent)] == [
        "Reply 1",
        "Reply 2",
        "Reply 3",
    ]

    # 3. Interrupted session had its legacy inflight_call_id backfilled and resumes cleanly.
    turn = await store.read_turn(session_id="interrupted-session")
    assert turn is not None
    assert turn.inflight_call_id == legacy_inflight_call_id
    assert turn.inflight_call_ids == (legacy_inflight_call_id,)

    await runtime.run(session_id="interrupted-session")
    assert executed_tools == ["hello"]

    resumed = await runtime.restore(session_id="interrupted-session")
    assert resumed.active_call is None
    tool_results = [e for e in resumed.history if isinstance(e, ToolResultEvent)]
    assert len(tool_results) == 1
    assert tool_results[0].call_id == legacy_inflight_call_id
    assert tool_results[0].result == {"echoed": "hello"}
    model_results = [e.content for e in resumed.history if isinstance(e, ModelResultEvent)]
    assert model_results[-1] == "Tool echoed hello!"


@spec(
    given="a SQLite store stamped with a newer schema version",
    when="Runtime.initialize() runs",
    then="fail fast with a schema version error",
)
async def test_runtime_initialize_rejects_future_schema_version(tmp_path: Path):
    store = SqliteStore(location=tmp_path, now=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    await store.initialize()

    future_version = CURRENT_SCHEMA_VERSION + 1
    with closing(sqlite3.connect(store.path)) as conn, conn:
        conn.execute(
            "INSERT INTO schema_migrations(version, name, applied_at) VALUES (?, ?, ?)",
            (future_version, "future_release", "2031-01-01T00:00:00+00:00"),
        )
        conn.execute(f"PRAGMA user_version = {future_version}")

    provider = MockModelProvider([])
    runtime = create_runtime(
        store=SqliteStore(location=tmp_path, now=lambda: datetime(2030, 1, 1, tzinfo=UTC)),
        tool_executions=SqliteStore(
            location=tmp_path, now=lambda: datetime(2030, 1, 1, tzinfo=UTC)
        ),
        extensions=(provider.extension(),),
        default_session_config=SessionChoices(max_operations_per_run=8, model=MOCK_MODEL),
    )
    with pytest.raises(IncompatibleSchemaVersionError) as caught:
        await runtime.initialize()

    assert caught.value.found_version == future_version
    assert caught.value.max_supported_version == CURRENT_SCHEMA_VERSION
