import sqlite3
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from execution_helpers import completed_model_events, model_call_request, tool_call_request

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.core.session import AgentSessionConfig
from dura_agent.core.session.agent_session import AgentSession
from dura_agent.core.session.events import (
    ExtensionEvent,
    ModelCallFinishedEvent,
    SessionStartedEvent,
    ToolCallAwaitingEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    UserMessageEvent,
)
from dura_agent.core.session.models import ExtensionBinding, SessionBinding
from dura_agent.core.tools.contracts import ToolCall, ToolDispatch


async def create_session(store, session_id, *, metadata=None, binding=None):
    await store.create_session(
        event=SessionStartedEvent(
            session_id=session_id,
            config=AgentSessionConfig(max_operations_per_run=1),
            metadata=metadata or {},
            binding=binding or SessionBinding(),
        )
    )


def forbid_replay(monkeypatch, store):
    read = AsyncMock(side_effect=AssertionError("read_history must not run"))
    monkeypatch.setattr(store, "read_history", read)

    def fail(*args, **kwargs):
        raise AssertionError("AgentSession must not be restored")

    monkeypatch.setattr(AgentSession, "__init__", fail)
    return read


async def test_ready_poll_is_indexed_and_does_not_restore_completed_histories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queries = []

    class TracedStore(SqliteRuntimeStore):
        @asynccontextmanager
        async def _connect(self):
            async with super()._connect() as connection:
                await connection.set_trace_callback(queries.append)
                yield connection

    database = tmp_path / "runtime.db"
    store = TracedStore(database)
    await store.initialize()
    for number in range(4):
        session_id = f"completed-{number}"
        await create_session(store, session_id)
        key = {"session_id": session_id}
        assert await store.acquire_run(**key, owner="owner", lease_seconds=60)
        await store.append(
            **key,
            owner="owner",
            lease_seconds=60,
            expected_next_index=1,
            events=[
                event
                for _ in range(30)
                for event in (
                    UserMessageEvent(session_id=session_id, content="question"),
                    *completed_model_events(session_id, content="done"),
                )
            ],
        )
        await store.release_run(**key, owner="owner")

    read = forbid_replay(monkeypatch, store)
    queries.clear()
    for _ in range(3):
        assert await store.ready_sessions(limit=1) == []
    assert read.await_count == 0
    assert not any("FROM events" in query for query in queries)
    ready_queries = [query for query in queries if "SELECT p.session_id" in query]
    assert len(ready_queries) == 3
    assert all("LIMIT 1" in query for query in ready_queries)
    with sqlite3.connect(database) as connection:
        plan = connection.execute("EXPLAIN QUERY PLAN " + ready_queries[0]).fetchall()
    assert any("scheduling_ready" in row[3] and "SEARCH" in row[3] for row in plan)
    assert not any("TEMP B-TREE" in row[3] for row in plan)


async def test_ready_filters_bindings_and_leases_before_limit(tmp_path: Path) -> None:
    database = tmp_path / "runtime.db"
    store = SqliteRuntimeStore(database)
    await store.initialize()
    target = SessionBinding(
        profile_name="target",
        extensions=(
            ExtensionBinding(
                id="policy",
                version="1",
                points=("tool_call",),
                config={"nested": {"b": 2, "a": [True]}},
            ),
        ),
    )
    for session_id, binding in (
        ("other-profile", SessionBinding(profile_name="other")),
        ("leased", target),
        ("first", target),
        ("second", target),
    ):
        await create_session(store, session_id, binding=binding)
        await store.enqueue(
            session_id=session_id,
            event=UserMessageEvent(session_id=session_id, content="work"),
        )
    assert await store.acquire_run(session_id="leased", owner="live", lease_seconds=60)
    assert await store.ready_sessions(limit=1, binding=target) == ["first"]
    reordered = SessionBinding(
        profile_name="target",
        extensions=(
            ExtensionBinding(
                id="policy",
                version="1",
                points=("tool_call",),
                config={"nested": {"a": [True], "b": 2}},
            ),
        ),
    )
    assert target.matches(reordered)
    assert await store.ready_sessions(limit=1, binding=reordered) == ["first"]
    changed = reordered.model_copy(
        update={
            "extensions": (
                reordered.extensions[0].model_copy(
                    update={"config": {"nested": {"a": [1], "b": 2.0}}}
                ),
            )
        }
    )
    assert not target.matches(changed)
    assert await store.ready_sessions(binding=changed) == []
    first = {"session_id": "first"}
    assert await store.acquire_run(**first, owner="first-owner", lease_seconds=60)
    await store.append(
        **first,
        owner="first-owner",
        lease_seconds=60,
        expected_next_index=1,
        events=[UserMessageEvent(session_id="first", content="partial progress")],
    )
    await store.release_run(**first, owner="first-owner")
    assert await store.ready_sessions(limit=1, binding=target) == ["second"]
    with sqlite3.connect(database) as connection:
        connection.execute(
            "UPDATE agent_sessions SET run_lease_until = ? WHERE session_id = 'leased'",
            ((datetime.now(UTC) - timedelta(seconds=1)).isoformat(),),
        )
    assert await store.ready_sessions(limit=1, binding=target) == ["leased"]
    assert await store.ready_sessions(limit=1, binding=SessionBinding(profile_name="other")) == [
        "other-profile"
    ]


async def test_waiting_tool_consumers_are_indexed_filtered_and_deduplicated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queries = []

    class TracedStore(SqliteRuntimeStore):
        @asynccontextmanager
        async def _connect(self):
            async with super()._connect() as connection:
                await connection.set_trace_callback(queries.append)
                yield connection

    database = tmp_path / "runtime.db"
    store = TracedStore(database)
    await store.initialize()
    target = SessionBinding(profile_name="target")
    dispatches = {}
    for session_id, name, binding in (
        ("client", "ask_user", target),
        ("leased", "echo", target),
        ("other", "echo", SessionBinding(profile_name="other")),
        ("worker", "echo", target),
    ):
        await create_session(store, session_id, binding=binding)
        assert await store.acquire_run(session_id=session_id, owner="owner", lease_seconds=60)
        operation = tool_call_request(operation_id="call", name=name, arguments={})
        dispatch = ToolCallDispatchedEvent(
            session_id=session_id,
            tool_call_id="call",
            tool_name=name,
            tool_version="1",
            operation_fingerprint=operation.fingerprint,
            request=ToolDispatch(arguments={}),
        )
        dispatches[session_id] = dispatch
        await store.append(
            session_id=session_id,
            owner="owner",
            lease_seconds=60,
            expected_next_index=1,
            events=[
                *completed_model_events(
                    session_id,
                    tool_calls=(ToolCall(tool_call_id="call", name=name, arguments={}),),
                ),
                operation.model_copy(update={"session_id": session_id}),
                dispatch,
            ],
        )
        if session_id != "leased":
            await store.release_run(session_id=session_id, owner="owner")
    forbid_replay(monkeypatch, store)
    assert await store.ready_sessions() == []
    queries.clear()
    assert await store.ready_sessions(
        limit=1,
        binding=target,
        unhandled_tools=("ask_user",),
    ) == ["worker"]
    ready_query = next(query for query in queries if "SELECT p.session_id" in query)
    assert not any("FROM events" in query for query in queries)
    with sqlite3.connect(database) as connection:
        plan = connection.execute("EXPLAIN QUERY PLAN " + ready_query).fetchall()
    assert any("scheduling_tool_calls" in row[3] for row in plan)
    assert await store.ready_sessions(
        limit=1,
        binding=SessionBinding(profile_name="other"),
        unhandled_tools=("ask_user",),
    ) == ["other"]
    worker = dispatches["worker"]
    await store.enqueue(
        session_id="worker",
        event=ToolCallFinishedEvent(
            session_id="worker",
            tool_call_id="call",
            request_id=worker.request.request_id,
            outcome="succeeded",
            result="done",
        ),
    )
    assert await store.ready_sessions(binding=target, unhandled_tools=("ask_user",)) == ["worker"]
    client = dispatches["client"]
    await store.enqueue(
        session_id="client",
        event=ToolCallFinishedEvent(
            session_id="client",
            tool_call_id="call",
            request_id=client.request.request_id,
            outcome="succeeded",
            result="answer",
        ),
    )
    assert set(await store.ready_sessions(binding=target, unhandled_tools=("ask_user",))) == {
        "worker",
        "client",
    }


async def test_incomplete_projection_requires_explicit_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "runtime.db"
    store = SqliteRuntimeStore(database)
    await store.initialize()
    await create_session(store, "ready")
    await create_session(store, "idle")
    await store.enqueue(
        session_id="ready",
        event=UserMessageEvent(session_id="ready", content="hello"),
    )
    with sqlite3.connect(database) as connection:
        original_events = connection.execute("SELECT * FROM events").fetchall()
        original_inbox = connection.execute("SELECT * FROM inbox_events").fetchall()
        connection.execute("DELETE FROM scheduling_projection")
    with pytest.raises(ValueError, match="rebuild_scheduling_projection"):
        await store.initialize()
    forbid_replay(monkeypatch, store)
    await store.rebuild_scheduling_projection()
    await store.initialize()
    assert await store.ready_sessions() == ["ready"]
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT * FROM events").fetchall() == original_events
        assert connection.execute("SELECT * FROM inbox_events").fetchall() == original_inbox
        connection.execute("DROP TABLE scheduling_projection")
    with pytest.raises(ValueError, match="rebuild_scheduling_projection"):
        await store.initialize()
    await store.rebuild_scheduling_projection()
    assert await store.ready_sessions() == ["ready"]


async def test_append_failure_rolls_back_projection_with_history(tmp_path: Path) -> None:
    database = tmp_path / "runtime.db"
    store = SqliteRuntimeStore(database)
    await store.initialize()
    await create_session(store, "session")
    key = {"session_id": "session"}
    assert await store.acquire_run(**key, owner="owner", lease_seconds=60)
    event = UserMessageEvent(session_id="session", content="hello")
    with pytest.raises(sqlite3.IntegrityError):
        await store.append(
            **key, owner="owner", lease_seconds=60, expected_next_index=1, events=[event, event]
        )
    assert [item.event.event_type for item in await store.read_history(**key)] == [
        "session_started"
    ]
    await store.release_run(**key, owner="owner")
    assert await store.ready_sessions() == []
    with sqlite3.connect(database) as connection:
        before = connection.execute("SELECT * FROM scheduling_projection").fetchall()
    await store.rebuild_scheduling_projection()
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT * FROM scheduling_projection").fetchall() == before


async def test_scheduling_projection_matches_core_and_survives_rebuild(tmp_path: Path) -> None:
    database = tmp_path / "runtime.db"
    store = SqliteRuntimeStore(database)
    await store.initialize()
    key = {"session_id": "session"}
    await create_session(store, "session")
    creation = await store.read_session_start(**key)
    assert creation is not None
    session = AgentSession.from_history(item.event for item in await store.read_history(**key))
    first = tool_call_request(operation_id="first", name="effect", arguments={})
    second = tool_call_request(operation_id="second", name="effect", arguments={})
    second_request = second.model_copy(update={"session_id": "session"})
    model = model_call_request(operation_id="model")
    events = [
        UserMessageEvent(session_id="session", content="work"),
        *completed_model_events(
            "session",
            tool_calls=(
                ToolCall(tool_call_id="first", name="effect", arguments={}),
                ToolCall(tool_call_id="second", name="effect", arguments={}),
            ),
        ),
        first.model_copy(update={"session_id": "session"}),
        ToolCallFinishedEvent(
            session_id="session",
            tool_call_id="first",
            outcome="failed",
            result="denied",
        ),
        second_request,
        ToolCallAwaitingEvent(
            session_id="session",
            operation_id="second",
            operation_fingerprint=second.fingerprint,
            dependencies=(second_request.event_id,),
            error="policy unavailable",
        ),
        ToolCallFinishedEvent(
            session_id="session",
            tool_call_id="second",
            outcome="failed",
            result="abandoned",
        ),
        model.model_copy(update={"session_id": "session"}),
        ExtensionEvent(
            session_id="session",
            operation_id="model",
            source_id="extension",
            source_version="1",
            hook="model_call",
            phase="interception",
            name="state",
            value={"counter": 1},
        ),
        ModelCallFinishedEvent(session_id="session", operation_id="model", content="done"),
    ]
    for event in events:
        assert await store.acquire_run(**key, owner="owner", lease_seconds=60)
        (stored,) = await store.append(
            **key,
            owner="owner",
            lease_seconds=60,
            expected_next_index=session.next_event_index,
            events=[event],
        )
        session = session.apply(stored.event)
        await store.release_run(**key, owner="owner")
        active = session.active_operation
        ready = not (active and active.blocked) and session.next_operation() is not None
        expected = ["session"] if ready else []
        assert await store.ready_sessions() == expected
        with sqlite3.connect(database) as connection:
            before = connection.execute("SELECT * FROM scheduling_projection").fetchall()
        await store.rebuild_scheduling_projection()
        assert await store.ready_sessions() == expected
        with sqlite3.connect(database) as connection:
            assert connection.execute("SELECT * FROM scheduling_projection").fetchall() == before
