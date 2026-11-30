import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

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
from duraagent.services.infrastructure.storage.sqlite import SqliteStore


async def test_sqlite_store_initialize_backfills_legacy_inflight_call_id(tmp_path: Path):
    """Opening a legacy DB with sessions.inflight_call_id backfills inflight_calls idempotently."""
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

    # Simulate a legacy DB that only had sessions.inflight_call_id and no inflight_calls table.
    with closing(sqlite3.connect(store.path)) as conn, conn:
        conn.execute("DROP TABLE inflight_calls")
        conn.execute(
            "UPDATE sessions SET operations=1, inflight_call_id=? WHERE session_id='session'",
            (req1.call_id,),
        )

    upgraded = SqliteStore(location=tmp_path, now=clock)
    await upgraded.initialize()
    # Calling initialize() a second time must be idempotent.
    await upgraded.initialize()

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
