import sqlite3
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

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


@pytest.mark.parametrize("scenario", ["complete", "unknown", "rejected", "parent_rejected"])
async def test_nested_durable_work_resumes_directly_from_events(tmp_path, scenario):
    from execution_helpers import model_result
    from test_child_operations import assemble, call, pending

    from dura_agent.core.execution import ChildCallRequest, Continue, Reject, Wait
    from dura_agent.extensions import CallContributions, Extension
    from dura_agent.extensions.builtin.hitl import HitlConfig, InputConfig

    class Prepare:
        id, version, binding, phases = "prepare", "1", {}, ("before",)

        async def intercept(self, context):
            if context.operation.name != "effect" or context.child("question") is not None:
                return Continue()
            check = context.event("check", None, reply_name="checked", reply_version=1)
            question = tool_call_request(
                session_id=context.session_id, name="ask_user", arguments={"prompt": "Proceed?"}
            )
            analysis = model_call_request(
                session_id=context.session_id,
                prompt="Analyze",
                dependencies=(question.event_id, check.event_id),
            )
            children = (
                ChildCallRequest(key="question", request=question),
                ChildCallRequest(key="analysis", request=analysis),
            )
            if scenario == "parent_rejected":
                return Continue(events=(check,), children=children)
            return Wait(
                dependencies=(question.event_id, analysis.event_id),
                events=(check,),
                children=children,
            )

    class DenyQuestion:
        id, version, binding, phases = "deny", "1", {}, ("before",)

        async def intercept(self, context):
            denied = "effect" if scenario == "parent_rejected" else "ask_user"
            return Reject(reason="Denied") if context.operation.name == denied else Continue()

    effects = []
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    policies = (
        (Prepare(), DenyQuestion()) if scenario in ("rejected", "parent_rejected") else (Prepare(),)
    )
    runtime = assemble(
        store,
        effects,
        call(),
        model_result(content="Analysis"),
        model_result(content="Done"),
        config=HitlConfig(input=InputConfig()),
        extra=(
            Extension(
                id="prepare", version="1", tool_call=CallContributions(interceptors=policies)
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    check = session.extension_events[0]
    if scenario != "parent_rejected":
        await runtime.submit_event(check.reply("checked", True))
    if scenario not in ("rejected", "parent_rejected"):
        question = await pending(runtime)
        await runtime.submit_tool_result(
            session_id="session",
            request_id=question.request.request_id,
            tool_call_id=question.tool_call_id,
            outcome="unknown" if scenario == "unknown" else "succeeded",
            result="Proceed",
        )
    await runtime.run(session_id="session")
    history = (await runtime.restore(session_id="session")).history
    for index in range(len(history)):
        AgentSession.from_history(history[: index + 1])
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    async with store._connect() as connection:
        stored = await store._read_session(connection, "session")
    assert stored.history == history
    async with store._connect() as connection:
        assert (await store._read_session(connection, "session")).history == history
    assert effects == ([] if scenario in ("unknown", "parent_rejected") else ["effect"])


async def create_session(store, session_id, *, metadata=None, binding=None):
    await store.create_session(
        event=SessionStartedEvent(
            session_id=session_id,
            config=AgentSessionConfig(max_operations_per_run=1),
            metadata=metadata or {},
            binding=binding or SessionBinding(),
        )
    )


async def test_readiness_needs_no_stored_schedule_and_survives_restart(tmp_path):
    database = tmp_path / "runtime.db"
    store = SqliteRuntimeStore(database)
    await store.initialize()
    await create_session(store, "idle")
    await create_session(store, "complete")
    await create_session(store, "ready")
    assert await store.acquire_run(session_id="complete", owner="owner", lease_seconds=60)
    await store.append(
        session_id="complete",
        owner="owner",
        lease_seconds=60,
        expected_next_index=1,
        events=completed_model_events("complete", content="Done"),
    )
    await store.release_run(session_id="complete", owner="owner")
    await store.enqueue(
        session_id="ready", event=UserMessageEvent(session_id="ready", content="Work")
    )
    before = {
        name: await store.read_history(session_id=name) for name in ("idle", "complete", "ready")
    }
    for _ in range(2):
        store = SqliteRuntimeStore(database)
        await store.initialize()
        assert await store.ready_sessions() == ["ready"]
        assert await store.read_history(session_id="complete") == before["complete"]
    with sqlite3.connect(database) as connection:
        assert (
            connection.execute(
                "SELECT name FROM sqlite_master WHERE name LIKE 'scheduling%'"
            ).fetchall()
            == []
        )
    assert not hasattr(store, "rebuild_scheduling_projection")


@pytest.mark.parametrize("fault", ["fingerprint", "tool-name", "session", "call"])
async def test_direct_store_writes_use_the_same_domain_rules_atomically(tmp_path, fault):
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    await store.initialize()
    await create_session(store, "session")
    assert await store.acquire_run(session_id="session", owner="owner", lease_seconds=60)
    request = tool_call_request(operation_id="tool", name="echo")
    await store.append(
        session_id="session",
        owner="owner",
        lease_seconds=60,
        expected_next_index=1,
        events=(
            *completed_model_events(
                "session", tool_calls=(ToolCall(tool_call_id="tool", name="echo", arguments={}),)
            ),
            request,
        ),
    )
    before = await store.read_history(session_id="session")
    dispatch = ToolCallDispatchedEvent(
        session_id="session",
        tool_call_id=request.operation_id,
        tool_name=request.name,
        tool_version="1",
        operation_fingerprint=request.fingerprint,
        request=ToolDispatch(arguments={}),
    )
    field, value = {
        "fingerprint": ("operation_fingerprint", "changed"),
        "tool-name": ("tool_name", "changed"),
        "session": ("session_id", "foreign"),
        "call": ("tool_call_id", "unknown"),
    }[fault]
    invalid = dispatch.model_copy(update={field: value})
    with pytest.raises(ValueError):
        await store.append(
            session_id="session",
            owner="owner",
            lease_seconds=60,
            expected_next_index=len(before),
            events=(UserMessageEvent(session_id="session", content="rollback"), invalid),
        )
    assert await store.read_history(session_id="session") == before
    await store.append(
        session_id="session",
        owner="owner",
        lease_seconds=60,
        expected_next_index=len(before),
        events=(dispatch,),
    )
    await store.release_run(session_id="session", owner="owner")
    assert await store.ready_sessions() == []
    assert await store.ready_sessions(unhandled_tools=()) == ["session"]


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


async def test_waiting_tool_consumers_are_filtered_and_deduplicated(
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
    assert await store.ready_sessions() == []
    queries.clear()
    assert await store.ready_sessions(
        limit=1,
        binding=target,
        unhandled_tools=("ask_user",),
    ) == ["worker"]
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


async def test_append_failure_rolls_back_history(tmp_path: Path) -> None:
    database = tmp_path / "runtime.db"
    store = SqliteRuntimeStore(database)
    await store.initialize()
    await create_session(store, "session")
    key = {"session_id": "session"}
    assert await store.acquire_run(**key, owner="owner", lease_seconds=60)
    event = UserMessageEvent(session_id="session", content="hello")
    with pytest.raises(ValueError, match="duplicate event_id"):
        await store.append(
            **key, owner="owner", lease_seconds=60, expected_next_index=1, events=[event, event]
        )
    assert [item.event.event_type for item in await store.read_history(**key)] == [
        "session_started"
    ]
    await store.release_run(**key, owner="owner")
    assert await store.ready_sessions() == []


async def test_readiness_matches_domain_after_each_event(tmp_path: Path) -> None:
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
        active = session.active_call
        ready = not (active and active.blocked) and session.next_call() is not None
        expected = ["session"] if ready else []
        assert await store.ready_sessions() == expected
