import sqlite3
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.core.events import (
    ExtensionArtifact,
    ExtensionArtifactRecordedEvent,
    InterceptionFailedEvent,
    InterceptionRejectedEvent,
    OperationCompletedEvent,
    OperationRequestedEvent,
    OperationResolvedEvent,
    OperationStartedEvent,
    ReasoningEvent,
    SessionStartedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    UserMessageEvent,
)
from dura_agent.core.operations import Operation
from dura_agent.core.session import AgentSessionConfig
from dura_agent.core.session.models import ExtensionBinding, SessionBinding
from dura_agent.core.session.state import AgentSession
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
                    ReasoningEvent(session_id=session_id, content="done"),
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
        operation = Operation(operation_id="call", kind="tool", name=name, arguments={})
        dispatch = ToolCallDispatchedEvent(
            session_id=session_id,
            operation_id="call",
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
                ReasoningEvent(
                    session_id=session_id,
                    content="",
                    tool_calls=(ToolCall(tool_call_id="call", name=name, arguments={}),),
                ),
                OperationRequestedEvent(
                    session_id=session_id, operation_id="call", operation=operation
                ),
                OperationStartedEvent(session_id=session_id, operation_id="call", attempt_id="try"),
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
            actor_id="test",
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
            actor_id="user",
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
    record = await store.read_session(**key)
    assert record is not None
    session = AgentSession.from_history(await store.read_history(**key))
    first = Operation(operation_id="first", kind="tool", name="effect", arguments={})
    second = first.model_copy(update={"operation_id": "second"})
    model = Operation(operation_id="model", kind="model", name="model")
    events = [
        UserMessageEvent(session_id="session", content="work"),
        ReasoningEvent(
            session_id="session",
            content="",
            tool_calls=(
                ToolCall(tool_call_id="first", name="effect", arguments={}),
                ToolCall(tool_call_id="second", name="effect", arguments={}),
            ),
        ),
        OperationRequestedEvent(session_id="session", operation_id="first", operation=first),
        InterceptionRejectedEvent(
            session_id="session",
            operation_id="first",
            interceptor_id="policy",
            interceptor_version="1",
            operation_fingerprint=first.fingerprint,
            reason="denied",
        ),
        OperationStartedEvent(session_id="session", operation_id="first", attempt_id="attempt"),
        ToolCallFinishedEvent(
            session_id="session",
            tool_call_id="first",
            outcome="failed",
            result="denied",
        ),
        OperationCompletedEvent(
            session_id="session",
            operation_id="first",
            attempt_id="attempt",
            outcome="failed",
        ),
        OperationRequestedEvent(session_id="session", operation_id="second", operation=second),
        InterceptionFailedEvent(
            session_id="session",
            operation_id="second",
            error="policy unavailable",
        ),
        OperationResolvedEvent(
            session_id="session",
            operation_id="second",
            actor_id="operator",
            reason="abandon",
        ),
        ToolCallFinishedEvent(
            session_id="session",
            tool_call_id="second",
            outcome="failed",
            result="abandoned",
        ),
        OperationRequestedEvent(session_id="session", operation_id="model", operation=model),
        ExtensionArtifactRecordedEvent(
            session_id="session",
            operation_id="model",
            source_id="extension",
            source_version="1",
            hook="model_call",
            phase="interception",
            artifact=ExtensionArtifact(name="state", value={"counter": 1}),
        ),
        OperationStartedEvent(
            session_id="session", operation_id="model", attempt_id="model-attempt"
        ),
        ReasoningEvent(session_id="session", content="done"),
        OperationCompletedEvent(
            session_id="session",
            operation_id="model",
            attempt_id="model-attempt",
            outcome="succeeded",
        ),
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
        session.apply(stored)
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
