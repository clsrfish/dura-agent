import asyncio
import sqlite3
from copy import deepcopy
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from typing import ClassVar

import pytest
from execution_helpers import completed_model_events, model_call_request, tool_call_request
from pydantic import BaseModel, TypeAdapter, ValidationError

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.execution import (
    AfterInterception,
    BeforeInterception,
    Continue,
    InterceptionPhase,
)
from dura_agent.core.session.agent_session import AgentSession
from dura_agent.core.session.events import (
    ExtensionEvent,
    ModelCallAwaitingEvent,
    ModelCallFinishedEvent,
    ModelCallRequestedEvent,
    SessionStartedEvent,
    ToolCallAwaitingEvent,
    ToolCallFinishedEvent,
    UserMessageEvent,
)
from dura_agent.core.session.models import AgentSessionConfig, SessionBinding
from dura_agent.core.tools import ToolCall, ToolDefinition
from dura_agent.core.tools.contracts import ToolDispatch
from dura_agent.extensions import CallContributions, Extension
from dura_agent.runtime import loop
from dura_agent.runtime.contracts import CallContext
from dura_agent.runtime.storage import EventEnvelope, ToolExecutionClaim
from dura_agent.runtime.tools import BoundTool


class Provider:
    async def complete(self, context: CallContext):
        return ModelCallFinishedEvent(
            session_id=context.session_id,
            operation_id=context.operation.operation_id,
            content="done",
        )


def runtime_for(store, *, extensions=()):
    return create_runtime(
        store=store, tool_executions=store, provider=Provider(), extensions=extensions
    )


def test_session_owns_configuration_and_events_without_storage_metadata():
    config = AgentSessionConfig(max_operations_per_run=4, system_prompt="Instructions")
    binding = SessionBinding(profile_name="example", config=config)
    creation = SessionStartedEvent(
        session_id="session", config=config, binding=binding, metadata={"title": "work"}
    )
    session = AgentSession.from_history(iter((creation,)))
    assert not hasattr(session, "record")
    assert session.session_id == "session"
    assert session.config == config
    assert session.binding == binding
    assert session.metadata == {"title": "work"}
    assert not hasattr(session, "created_at") and not hasattr(session, "updated_at")
    assert session.history == (creation,)
    assert session.next_call() is None
    metadata = session.metadata
    metadata["title"] = "changed"
    assert session.metadata == {"title": "work"}
    message = UserMessageEvent(session_id="session", content="Run")
    updated = session.apply(message)
    assert session.history == (creation,) and session.next_call() is None
    assert updated.history == (creation, message)
    assert updated.next_call().kind == "model"


def test_session_retains_only_history_and_recomputes_detached_views():
    root = model_call_request(operation_id="root")
    fact = ExtensionEvent(
        session_id="session",
        operation_id="root",
        source_id="example",
        source_version="1",
        hook="model_call",
        phase="interception",
        name="observed",
        value={"count": 1},
    )
    session = AgentSession.from_history(
        (
            SessionStartedEvent(
                session_id="session", config=AgentSessionConfig(max_operations_per_run=4)
            ),
            root,
            fact,
        )
    )
    history = session.history
    for _ in range(2):
        operations = session.calls
        pending = session.pending_requests
        extensions = session.extension_events
        assert session.active_call.requested == root
        assert session.next_call() == root
        assert session.next_event_index == len(history)
        assert session.config == history[0].config
        assert session.binding == history[0].binding
        assert session.metadata == {}
        with pytest.raises(FrozenInstanceError):
            operations["root"].requested = model_call_request(operation_id="tampered")
        object.__setattr__(operations["root"].requested, "operation_id", "tampered")
        operations.clear()
        assert not hasattr(session, "scheduler")
        object.__setattr__(pending[0], "operation_id", "tampered")
        extensions[0].value["count"] = 100
        extensions.clear()
        assert session.calls["root"].children == ()
        assert session.active_call.requested.operation_id == "root"
        assert session.extension_events == [fact]
        assert session.history == history
        assert set(vars(session)) == {"_history"}
    result = ModelCallFinishedEvent(session_id="session", operation_id="root", content="Done")
    updated = session.apply(result)
    assert set(vars(updated)) == {"_history"}
    assert updated.active_call is None
    assert updated.calls["root"].model_result == result
    assert session.history == history
    assert session.active_call.requested == root
    restored = AgentSession.from_history(updated.history)
    assert set(vars(restored)) == {"_history"}
    assert restored.calls == updated.calls
    assert restored.pending_requests == updated.pending_requests
    assert restored.extension_events == updated.extension_events


@pytest.mark.parametrize(
    "query", ["history", "last_event", "config", "binding", "metadata", "parent", "pending_tools"]
)
def test_session_queries_cannot_mutate_authoritative_facts_or_a_prepared_session(query):
    proposed = ToolCall(
        tool_call_id="tool", name="echo", arguments={"nested": {"value": "original"}}
    )
    config = AgentSessionConfig(max_operations_per_run=10, model={"name": "original"})
    creation = SessionStartedEvent(
        session_id="session",
        config=config,
        metadata={"nested": {"value": "original"}},
        binding=SessionBinding(
            tools=(
                ToolDefinition(
                    name="echo",
                    description="Echo",
                    input_schema={"properties": {"value": {"type": "string"}}},
                ),
            ),
        ),
    )
    session = AgentSession.from_history(
        (
            creation,
            *completed_model_events("session", tool_calls=(proposed,)),
        )
    )
    parent = session.next_call()
    session = session.apply(parent)
    child = model_call_request(parent_event_id=parent.event_id, child_key="child")
    before = session.history
    prepared = session.apply(UserMessageEvent(session_id="session", content="Later"))
    prepared_history = prepared.history
    if query == "history":
        session.history[-1].arguments["nested"]["value"] = "changed"
    elif query == "last_event":
        session.last_event.arguments["nested"]["value"] = "changed"
    elif query == "config":
        object.__setattr__(session.config.model, "name", "changed")
    elif query == "binding":
        session.binding.tools[0].input_schema["properties"]["value"]["type"] = "number"
    elif query == "metadata":
        session.metadata["nested"]["value"] = "changed"
    elif query == "parent":
        session.parent_request(child).arguments["nested"]["value"] = "changed"
    else:
        session.pending_tool_calls()[0].arguments["nested"]["value"] = "changed"
    assert session.history == before
    assert prepared.history == prepared_history
    assert session.config == config and session.binding == creation.binding
    assert session.metadata == creation.metadata
    assert session.pending_tool_calls() == (proposed,)
    assert AgentSession.from_history(session.history).calls == session.calls


@pytest.mark.parametrize("factory", ["constructor", "from_history"])
@pytest.mark.parametrize("missing", [True, False])
def test_session_cannot_be_constructed_without_its_creation_fact(factory, missing):
    history = [] if missing else [UserMessageEvent(session_id="session", content="Run")]
    with pytest.raises(ValueError, match="creation fact"):
        if factory == "constructor":
            AgentSession(history=history)
        else:
            AgentSession.from_history(history)


def test_tool_call_queries_derive_order_and_completion_from_history_without_caches():
    calls = tuple(
        ToolCall(tool_call_id=name, name="echo", arguments={"text": name})
        for name in ("first", "second", "third")
    )
    session = AgentSession.from_history(
        (
            SessionStartedEvent(
                session_id="session", config=AgentSessionConfig(max_operations_per_run=10)
            ),
            *completed_model_events("session", tool_calls=calls),
        )
    )
    for index, call in enumerate(calls):
        for view in (session, AgentSession.from_history(session.history)):
            assert view.pending_tool_calls() == calls[index:]
            assert view.next_call().operation_id == call.tool_call_id
            assert (
                not {"_tool_calls", "_pending_tool_calls", "_finished_tool_call_ids"}
                & vars(view).keys()
            )
        request = session.next_call()
        requested = session.apply(request)
        assert requested.pending_tool_calls() == session.pending_tool_calls()
        result = ToolCallFinishedEvent(
            session_id="session",
            tool_call_id=call.tool_call_id,
            outcome="failed",
            result="Rejected",
        )
        with pytest.raises(ValueError, match="unknown or future"):
            requested.apply(
                result,
                UserMessageEvent(
                    session_id="session", content="invalid", dependencies=("missing",)
                ),
            )
        assert requested.pending_tool_calls() == calls[index:]
        session = requested.apply(result)
        with pytest.raises(ValueError, match="already finished"):
            session.apply(result.model_copy(update={"event_id": "duplicate"}))
    assert session.pending_tool_calls() == ()
    assert session.next_call().kind == "model"
    request = session.next_call()
    with pytest.raises(ValueError, match="duplicate tool_call_id"):
        session.apply(
            request,
            ModelCallFinishedEvent(
                session_id="session",
                operation_id=request.operation_id,
                content="",
                tool_calls=(calls[-1],),
            ),
        )


def test_child_model_tool_suggestions_do_not_enter_the_root_pending_calls():
    call = ToolCall(tool_call_id="root-tool", name="echo", arguments={})
    session = AgentSession.from_history(
        (
            SessionStartedEvent(
                session_id="session", config=AgentSessionConfig(max_operations_per_run=10)
            ),
            *completed_model_events("session", tool_calls=(call,)),
        )
    )
    parent = session.next_call()
    child = model_call_request(
        parent_event_id=parent.event_id, child_key="analysis", prompt="Analyze"
    )
    session = session.apply(
        parent,
        child,
        ToolCallAwaitingEvent(
            session_id="session",
            operation_id=parent.operation_id,
            operation_fingerprint=parent.fingerprint,
            dependencies=(child.event_id,),
        ),
        ModelCallFinishedEvent(
            session_id="session",
            operation_id=child.operation_id,
            content="",
            tool_calls=(call, ToolCall(tool_call_id="child-only", name="echo", arguments={})),
        ),
    )
    for view in (session, AgentSession.from_history(session.history)):
        assert view.pending_tool_calls() == (call,)
        assert view.next_call() == parent
    session = session.apply(
        ToolCallFinishedEvent(
            session_id="session",
            tool_call_id=call.tool_call_id,
            outcome="failed",
            result="Rejected",
        )
    )
    assert session.pending_tool_calls() == ()


@pytest.mark.parametrize("change", ["name", "arguments", "model", "json-types"])
def test_tool_request_cannot_replace_the_input_recorded_in_model_output(change):
    proposed = ToolCall(
        tool_call_id="tool",
        name="echo",
        arguments={"flag": True} if change == "json-types" else {"text": "approved"},
    )
    session = AgentSession.from_history(
        (
            SessionStartedEvent(
                session_id="session", config=AgentSessionConfig(max_operations_per_run=10)
            ),
            *completed_model_events("session", tool_calls=(proposed,)),
        )
    )
    requested = session.next_call()
    invalid = (
        model_call_request(operation_id=proposed.tool_call_id)
        if change == "model"
        else requested.model_copy(
            update={"name": "delete"}
            if change == "name"
            else {"arguments": {"flag": 1}}
            if change == "json-types"
            else {"arguments": {"text": "replaced"}}
        )
    )
    before = session.history
    with pytest.raises(ValueError, match="different operation input"):
        session.apply(invalid)
    with pytest.raises(ValueError, match="different operation input"):
        AgentSession.from_history((*before, invalid))
    assert session.history == before and session.next_call().arguments == proposed.arguments
    assert session.apply(requested).calls[proposed.tool_call_id].requested == requested


def test_session_transition_is_atomic_and_uses_the_replay_rules(monkeypatch):
    root = model_call_request(operation_id="root")
    child = model_call_request(
        operation_id="child",
        prompt="Child task",
        parent_event_id=root.event_id,
        child_key="child",
    )
    waiting = ModelCallAwaitingEvent(
        session_id="session",
        operation_id=root.operation_id,
        operation_fingerprint=root.fingerprint,
        dependencies=(child.event_id,),
    )
    original = AgentSession.from_history(
        (
            SessionStartedEvent(
                session_id="session", config=AgentSessionConfig(max_operations_per_run=4)
            ),
            root,
            child,
            waiting,
        )
    )
    before_operations = deepcopy(original.calls)
    before_pending = original.pending_requests
    before_history = original.history
    result = ModelCallFinishedEvent(session_id="session", operation_id="child", content="Done")
    applied = []
    transition = AgentSession._apply_event

    def apply_one(session, event):
        applied.append(event.event_id)
        transition(session, event)

    monkeypatch.setattr(AgentSession, "_apply_event", apply_one)
    updated = original.apply(result)
    assert applied == [result.event_id]
    assert original.history == before_history
    assert original.pending_requests == before_pending
    assert original.calls == before_operations
    assert updated.calls["child"].finished
    assert updated.calls["root"].dependency_wait is None
    assert updated.history == (*before_history, result)
    assert set(vars(original)) == set(vars(updated)) == {"_history"}

    replayed = AgentSession.from_history(updated.history)
    assert replayed.calls == updated.calls
    assert replayed.pending_requests == updated.pending_requests
    invalid = UserMessageEvent(session_id="session", content="Invalid", dependencies=("missing",))
    with pytest.raises(ValueError, match="unknown or future"):
        original.apply(result, invalid)
    assert original.history == before_history
    assert original.pending_requests == before_pending
    assert original.calls == before_operations


def test_session_accepts_events_without_accepting_storage_envelopes():
    creation = SessionStartedEvent(
        session_id="session", config=AgentSessionConfig(max_operations_per_run=4)
    )
    session = AgentSession.from_history((creation,))
    envelope = EventEnvelope(
        event=UserMessageEvent(session_id="session", content="Run"),
        event_index=1,
        recorded_at=datetime.now(UTC),
    )
    with pytest.raises(TypeError, match="domain events"):
        session.apply(envelope)
    assert session.history == (creation,)
    assert session.apply(envelope.event).history == (creation, envelope.event)


@pytest.mark.parametrize("corruption", ["gap", "duplicate", "order", "foreign"])
async def test_runtime_checks_log_metadata_before_domain_replay(corruption):
    creation = SessionStartedEvent(
        session_id="session", config=AgentSessionConfig(max_operations_per_run=4)
    )
    history = [
        EventEnvelope(event=event, event_index=index, recorded_at=datetime.now(UTC))
        for index, event in enumerate(
            (creation, UserMessageEvent(session_id="session", content="Run"))
        )
    ]
    if corruption == "order":
        history.reverse()
    elif corruption == "foreign":
        history[1] = history[1].model_copy(
            update={
                "event": history[1].event.model_copy(update={"session_id": "another"}),
            }
        )
    else:
        history[1] = history[1].model_copy(update={"event_index": 2 if corruption == "gap" else 0})

    class EventStore:
        async def read_session_start(self, *, session_id):
            return creation

        async def read_history(self, *, session_id, index=0):
            return history[index:]

    with pytest.raises(ValueError, match=r"event index|different agent session"):
        await runtime_for(EventStore()).restore(session_id="session")


@pytest.mark.parametrize("corruption", ["index", "event", "mutation", "missing"])
async def test_runtime_checks_append_receipt_before_using_next_session(tmp_path, corruption):
    calls, observed = [], []

    class CheckedProvider:
        async def complete(self, context):
            calls.append(context.operation.event_id)
            return ModelCallFinishedEvent(
                session_id=context.session_id,
                operation_id=context.operation.operation_id,
                content="Done",
            )

    class BadReceipt(SqliteRuntimeStore):
        corrupted = False

        async def append(self, **kwargs):
            envelopes = await super().append(**kwargs)
            if not self.corrupted and isinstance(kwargs["events"][0], ModelCallRequestedEvent):
                self.corrupted = True
                if corruption == "missing":
                    return []
                envelope = envelopes[0]
                if corruption == "mutation":
                    object.__setattr__(kwargs["events"][0], "prompt", "injected")
                    return envelopes
                if corruption == "index":
                    return [envelope.model_copy(update={"event_index": envelope.event_index + 1})]
                return [
                    envelope.model_copy(
                        update={
                            "event": envelope.event.model_copy(update={"prompt": "injected"}),
                        }
                    )
                ]
            return envelopes

    async def observe(envelope, call_next):
        observed.append(envelope.event)
        await call_next(envelope)

    store = BadReceipt(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=CheckedProvider(),
        extensions=(Extension(id="observe", version="1", event_commit=(observe,)),),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Run")
    with pytest.raises(ValueError, match=r"event index|different events"):
        await runtime.run(session_id="session")
    assert not calls
    assert not any(isinstance(event, ModelCallRequestedEvent) for event in observed)
    await runtime.run(session_id="session")
    assert len(calls) == 1


@pytest.mark.parametrize("after_commit", [False, True])
async def test_append_outcome_is_confirmed_from_history(tmp_path, monkeypatch, after_commit):
    snapshots = []
    apply_events = AgentSession.apply

    def prepare(session, *events):
        updated = apply_events(session, *events)
        if any(isinstance(event, ModelCallRequestedEvent) for event in events):
            snapshots.append((session, updated))
        return updated

    class InterruptedStore(SqliteRuntimeStore):
        interrupted = False

        async def append(self, **kwargs):
            if not self.interrupted and isinstance(kwargs["events"][0], ModelCallRequestedEvent):
                self.interrupted = True
                current, proposed = snapshots[-1]
                assert current.active_call is None
                assert proposed.active_call is not None
                assert proposed.next_event_index == current.next_event_index + 1
                if after_commit:
                    await super().append(**kwargs)
                raise RuntimeError("append interrupted")
            return await super().append(**kwargs)

    monkeypatch.setattr(AgentSession, "apply", prepare)
    store = InterruptedStore(tmp_path / "runtime.db")
    runtime = runtime_for(store)
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Run")
    if after_commit:
        await runtime.run(session_id="session")
    else:
        with pytest.raises(RuntimeError, match="append interrupted"):
            await runtime.run(session_id="session")
    current, proposed = snapshots[0]
    assert current.active_call is None and len(current.history) == 2
    assert proposed.active_call is not None and len(proposed.history) == 3
    history = await runtime.history(session_id="session")
    assert tuple(item.event for item in history[: len(proposed.history)]) == (
        proposed.history if after_commit else current.history
    )
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).next_call() is None
    assert current.active_call is None and len(current.history) == 2


async def test_history_replay_does_not_duplicate_committed_requests(tmp_path):
    runtime = runtime_for(SqliteRuntimeStore(tmp_path / "runtime.db"))
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Run")
    await runtime.run(session_id="session")
    requests = [
        envelope.event
        for envelope in await runtime.history(session_id="session")
        if isinstance(envelope.event, ModelCallRequestedEvent)
    ]
    assert len(requests) == 1
    before = await runtime.history(session_id="session")
    for _ in range(2):
        session = await runtime.restore(session_id="session")
        assert session.calls[requests[0].operation_id].finished
        await runtime.run_ready()
    assert await runtime.history(session_id="session") == before


async def test_runtime_restores_domain_state_from_the_event_stream_alone():
    config = AgentSessionConfig(max_operations_per_run=4)
    history = [
        EventEnvelope(
            event=SessionStartedEvent(session_id="session", config=config),
            event_index=0,
            recorded_at=datetime.now(UTC),
        )
    ]

    class EventStore:
        async def read_session_start(self, *, session_id):
            assert session_id == "session"
            return history[0].event

        async def read_history(self, *, session_id, index=0):
            assert session_id == "session"
            return history[index:]

    restored = await runtime_for(EventStore()).restore(session_id="session")
    assert isinstance(restored, AgentSession)
    assert restored.config == config
    assert restored.history == tuple(item.event for item in history)


async def test_creation_is_an_atomic_idempotent_observable_fact(tmp_path):
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    observed = []

    async def observe(envelope, call_next):
        observed.append(envelope)
        await call_next(envelope)

    runtime = runtime_for(
        store, extensions=(Extension(id="observe", version="1", event_commit=(observe,)),)
    )
    await runtime.initialize()
    first, second = await asyncio.gather(
        runtime.create_session(session_id="session", metadata={"title": "work"}),
        runtime.create_session(session_id="session", metadata={"title": "work"}),
    )
    assert isinstance(first, AgentSession) and isinstance(second, AgentSession)
    assert first.history == second.history
    history = await runtime.history(session_id="session")
    assert len(history) == len(observed) == 1
    assert observed == history
    assert isinstance(history[0].event, SessionStartedEvent)
    assert history[0].event.config == first.config
    assert history[0].event.binding == first.binding
    assert history[0].event.metadata == {"title": "work"}
    assert first.history == (history[0].event,)
    assert history[0].recorded_at.tzinfo is not None
    await runtime.create_session(session_id="session", metadata={"title": "work"})
    assert len(observed) == 1
    assert await store.ready_sessions() == []
    with pytest.raises(ValueError, match="different configuration"):
        await runtime.create_session(session_id="session", metadata={"title": "changed"})
    assert await runtime.history(session_id="session") == history


async def test_creation_failure_leaves_no_session_or_projection(tmp_path, monkeypatch):
    database = tmp_path / "runtime.db"
    store = SqliteRuntimeStore(database)
    await store.initialize()

    async def fail(*args, **kwargs):
        raise RuntimeError("cannot commit creation")

    monkeypatch.setattr(store, "_insert_event", fail)
    with pytest.raises(RuntimeError, match="cannot commit"):
        await runtime_for(store).create_session(session_id="session")
    assert await store.read_session_start(session_id="session") is None
    assert await store.read_history(session_id="session") == []
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT count(*) FROM agent_sessions").fetchone() == (0,)


@pytest.mark.parametrize("column", ["config_json", "binding_json", "metadata_json"])
async def test_event_history_owns_config_and_detects_corrupt_query_projection(tmp_path, column):
    database = tmp_path / "runtime.db"
    store = SqliteRuntimeStore(database)
    runtime = runtime_for(store)
    await runtime.initialize()
    config = AgentSessionConfig(max_operations_per_run=4, system_prompt="Original")
    await runtime.create_session(session_id="session", config=config, metadata={"title": "one"})
    await runtime.submit_message(session_id="session", content="hello")
    await runtime.run(session_id="session")
    repeated = await runtime.create_session(
        session_id="session", config=config, metadata={"title": "one"}
    )
    history = await runtime.history(session_id="session")
    assert isinstance(repeated, AgentSession)
    assert repeated.history == tuple(item.event for item in history)
    assert await store.read_session_start(session_id="session") == history[0].event
    rebuilt = AgentSession.from_history(item.event for item in history)
    assert rebuilt.config == config
    assert rebuilt.metadata == {"title": "one"}
    assert not hasattr(rebuilt, "run_owner")
    assert not hasattr(rebuilt, "run_start_event_index")
    corrupted = {
        "config_json": config.model_copy(update={"system_prompt": "Changed"}).model_dump_json(),
        "binding_json": SessionBinding(profile_name="changed").canonical_json(),
        "metadata_json": '{"title": "changed"}',
    }
    with sqlite3.connect(database) as connection:
        connection.execute(
            f"UPDATE agent_sessions SET {column} = ?",
            (corrupted[column],),
        )
    with pytest.raises(ValueError, match="creation fact"):
        await store.read_session_start(session_id="session")
    assert await store.read_history(session_id="session") == history
    assert await store.read_history(session_id="session", index=1) == history[1:]
    with pytest.raises(ValueError, match="creation fact"):
        await runtime.restore(session_id="session")
    assert AgentSession.from_history(item.event for item in history).config == config
    with pytest.raises(ValueError, match="creation fact"):
        AgentSession.from_history(item.event for item in history[1:])


async def test_storage_does_not_synthesize_missing_creation_from_the_query_projection(tmp_path):
    database = tmp_path / "runtime.db"
    store = SqliteRuntimeStore(database)
    await store.initialize()
    await store.create_session(
        event=SessionStartedEvent(
            session_id="session", config=AgentSessionConfig(max_operations_per_run=4)
        )
    )
    with sqlite3.connect(database) as connection:
        connection.execute("DELETE FROM events")
    with pytest.raises(ValueError, match="creation fact"):
        await store.read_session_start(session_id="session")
    with pytest.raises(ValueError, match="creation fact"):
        await runtime_for(store).restore(session_id="session")


async def test_model_request_is_built_once_per_attempt_not_per_wrapper_call(tmp_path, monkeypatch):
    builds = []
    seen = []
    original = loop.build_model_request

    def build(*args):
        request = original(*args)
        builds.append(request)
        return request

    monkeypatch.setattr(loop, "build_model_request", build)

    class Inspect:
        id = "inspect"
        version = "1"
        binding: ClassVar[dict] = {}
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before", "after")

        async def intercept(self, context):
            seen.append(context.model_request)
            if context.phase == "after":
                assert context.result.content == "done"
            return Continue()

    async def repeat(context, call_next):
        assert not hasattr(context, "session")
        assert context.run_id and context.event_id and context.attempt_id
        seen.append(context.model_request)
        await call_next(context)
        return await call_next(context)

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = runtime_for(
        store,
        extensions=(
            Extension(
                id="inspect",
                version="1",
                model_call=CallContributions(interceptors=(Inspect(),), wrappers=(repeat,)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="hello")
    await runtime.run(session_id="session")
    assert len(builds) == 1
    assert len(seen) == 3
    assert all(request == builds[0] for request in seen)


@pytest.mark.parametrize(
    "payload",
    [
        {"state": "completed"},
        {"state": "completed", "result": None},
        {"state": "completed", "outcome": "succeeded"},
        {"state": "claimed", "result": "not executed"},
        {"state": "uncertain", "outcome": "succeeded"},
    ],
)
def test_claim_states_exclude_invalid_combinations(payload):
    with pytest.raises(ValidationError):
        TypeAdapter(ToolExecutionClaim).validate_python(payload)


def test_interception_contexts_enforce_phase_and_continuation_shape():
    operation = tool_call_request(name="echo")
    with pytest.raises(TypeError):
        BeforeInterception(session_id="session", operation=operation, response=True)
    with pytest.raises(TypeError):
        AfterInterception(session_id="session", operation=operation)
    before = BeforeInterception(session_id="session", operation=operation)
    assert not hasattr(before, "result")
    assert before.children == () and before.child("missing") is None
    after = AfterInterception(
        session_id="session",
        operation=operation,
        result=ModelCallFinishedEvent(
            session_id="session",
            operation_id=operation.operation_id,
            content="done",
        ),
    )
    assert not hasattr(after, "response")
    with pytest.raises(ValueError, match="after context"):
        AfterInterception(session_id="session", operation=operation, result=None)


def test_creation_config_cannot_disagree_with_profile_binding():
    with pytest.raises(ValidationError, match="execution binding"):
        SessionStartedEvent(
            session_id="session",
            config=AgentSessionConfig(max_operations_per_run=4),
            binding=SessionBinding(config=AgentSessionConfig(max_operations_per_run=8)),
        )


def test_model_invocation_requires_the_prepared_request():
    with pytest.raises(ValueError, match="prepared model request"):
        CallContext(
            session_id="session",
            operation=model_call_request(session_id="session"),
            run_id="run",
            event_id="event",
            attempt_id="attempt",
        )


async def test_tool_handler_cannot_return_dispatch_data_as_a_result():
    class Arguments(BaseModel):
        pass

    class InvalidTool:
        arguments_type = Arguments

        @property
        def definition(self):
            return ToolDefinition(
                name="invalid",
                description="",
                input_schema=Arguments.model_json_schema(),
            )

        async def invoke(self, arguments):
            return ToolDispatch(arguments={"prompt": "reply"}, result_schema={})

    tool = BoundTool.from_tool(InvalidTool())
    with pytest.raises(TypeError, match="JSON serializable"):
        await tool.invoke({})
