import asyncio
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from threading import Event
from unittest.mock import AsyncMock, Mock

import pytest

from duraagent.harness.domain import SessionChoices
from duraagent.harness.runtime import ModelResponse, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.application.runtime import RuntimeEndpoint
from duraagent.services.infrastructure.storage.sqlite import SqliteStore


async def test_status_does_not_mix_old_history_with_a_newly_consumed_inbox(tmp_path, monkeypatch):
    writer_store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    provider = MockModelProvider(
        [
            ModelResponse(session_id="template", call_id="template", content="done"),
        ]
    )
    writer = create_runtime(
        store=writer_store,
        tool_executions=writer_store,
        extensions=(provider.extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await writer.initialize()
    await writer.submit_message(session_id="session", content="work", event_id="input")
    reader_store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    reader = create_runtime(
        store=reader_store,
        tool_executions=reader_store,
        extensions=(MockModelProvider([]).extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    read_started = Event()
    read_history = reader_store._history

    def advance():
        assert read_started.wait(timeout=10)
        asyncio.run(writer.run(session_id="session"))

    with ThreadPoolExecutor(max_workers=1) as executor:
        advancing = executor.submit(advance)

        def history_before_advancement(connection, session_id):
            history = read_history(connection, session_id)
            read_started.set()
            advancing.result(timeout=10)
            return history

        with monkeypatch.context() as patch:
            patch.setattr(reader_store, "_history", history_before_advancement)
            try:
                report = await RuntimeEndpoint(reader).status(session_id="session")
            finally:
                read_started.set()
                advancing.result(timeout=10)
    assert report["version"] == 2
    assert report["pending_inputs"] == [
        {"event_id": "input", "type": "UserInputEvent", "disposition": "pending"}
    ]
    assert report["calls"] == []
    refreshed = await RuntimeEndpoint(reader).status(session_id="session")
    assert refreshed["version"] == 5
    assert refreshed["pending_inputs"] == []
    assert refreshed["calls"] == []
    history = await RuntimeEndpoint(reader).history(session_id="session")
    assert history[-1]["event"]["record"]["fields"]["content"] == "done"
    assert len(provider.requests) == 1


async def test_snapshot_inspection_is_read_only_and_does_not_take_execution_ownership(
    tmp_path, monkeypatch
):
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(MockModelProvider([]).extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    await runtime.create_session(session_id="session", metadata={"nested": {"value": "original"}})
    await runtime.submit_message(session_id="session", content="work", event_id="input")
    assert await store.acquire_run(session_id="session", owner="held", lease_seconds=60)
    original = await store.read_snapshot(session_id="session")
    statements = []
    connect = store._connect

    def traced_connection():
        connection = connect()
        connection.set_trace_callback(statements.append)
        return connection

    try:
        with monkeypatch.context() as patch:
            patch.setattr(store, "_connect", traced_connection)
            patch.setattr(
                store, "now", Mock(side_effect=AssertionError("Inspection read the clock"))
            )
            for name in (
                "initialize",
                "acquire_run",
                "release_run",
                "read_history",
                "pending_inputs",
            ):
                patch.setattr(store, name, AsyncMock(side_effect=AssertionError(name)))
            session, pending = await runtime.inspect_state(session_id="session")
            assert session.history == tuple(entry.event for entry in original.history)
            assert pending == original.pending_inputs
            assert statements[0] == "BEGIN"
            assert all(statement.startswith("SELECT") for statement in statements[1:])
        assert not await store.acquire_run(session_id="session", owner="other", lease_seconds=60)
        assert await store.read_snapshot(session_id="session") == original
    finally:
        await store.release_run(session_id="session", owner="held")
    original.history[0].event.metadata["nested"]["value"] = "changed"
    assert (await store.read_snapshot(session_id="session")).history[0].event.metadata == {
        "nested": {"value": "original"},
    }


@pytest.mark.parametrize("failing_read", ["_history", "_pending_inputs"])
async def test_snapshot_read_errors_close_the_connection_and_remain_faults(
    tmp_path, monkeypatch, failing_read
):
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(MockModelProvider([]).extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    await runtime.create_session(session_id="session")
    before = await store.read_snapshot(session_id="session")
    connections = []
    connect = store._connect
    failure = ValueError("Malformed persisted state")

    def tracked_connection():
        connection = connect()
        connections.append(connection)
        return connection

    with monkeypatch.context() as patch:
        patch.setattr(store, "_connect", tracked_connection)
        patch.setattr(store, failing_read, Mock(side_effect=failure))
        with pytest.raises(ValueError) as caught:
            await RuntimeEndpoint(runtime).status(session_id="session")
        assert caught.value is failure
    assert len(connections) == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connections[0].execute("SELECT 1")
    assert await store.read_snapshot(session_id="session") == before
