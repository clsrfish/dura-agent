import asyncio
import sqlite3
from datetime import UTC, datetime
from typing import ClassVar

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.approval import ApprovalRequest, ApprovalResponse
from dura_agent.core.events import ReasoningEvent, SessionStartedEvent
from dura_agent.core.execution import (
    AfterInterception,
    BeforeInterception,
    CallContext,
    Continue,
    InterceptionPhase,
    OperationContext,
)
from dura_agent.core.model import ModelResponse
from dura_agent.core.operations import Operation
from dura_agent.core.session.models import AgentSessionConfig, RunState, SessionBinding
from dura_agent.core.session.state import AgentSession
from dura_agent.core.storage import ToolExecutionClaim
from dura_agent.core.tools import BoundTool, ToolDefinition
from dura_agent.core.tools.contracts import ToolDispatch
from dura_agent.extensions import CallContributions, Extension
from dura_agent.runtime import loop


class Provider:
    async def complete(self, request):
        return ModelResponse(content="done")


def runtime_for(store, *, extensions=()):
    return create_runtime(
        store=store, tool_executions=store, provider=Provider(), extensions=extensions
    )


async def test_creation_is_an_atomic_idempotent_observable_fact(tmp_path):
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    observed = []

    async def observe(envelope):
        observed.append(envelope)

    runtime = runtime_for(
        store, extensions=(Extension(id="observe", version="1", event_commit=(observe,)),)
    )
    await runtime.initialize()
    first, second = await asyncio.gather(
        runtime.create_session(session_id="session", metadata={"title": "work"}),
        runtime.create_session(session_id="session", metadata={"title": "work"}),
    )
    assert first == second
    history = await runtime.history(session_id="session")
    assert len(history) == len(observed) == 1
    assert observed == history
    assert isinstance(history[0].event, SessionStartedEvent)
    assert history[0].event.config == first.config
    assert history[0].event.binding == first.binding
    assert history[0].event.metadata == {"title": "work"}
    assert first.created_at == history[0].recorded_at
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
    assert await store.read_session(session_id="session") is None
    assert await store.read_history(session_id="session") == []
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT count(*) FROM scheduling_projection").fetchone() == (0,)


async def test_event_history_owns_config_and_detects_corrupt_query_projection(tmp_path):
    database = tmp_path / "runtime.db"
    store = SqliteRuntimeStore(database)
    runtime = runtime_for(store)
    await runtime.initialize()
    config = AgentSessionConfig(max_operations_per_run=4, system_prompt="Original")
    await runtime.create_session(session_id="session", config=config, metadata={"title": "one"})
    await runtime.submit_message(session_id="session", content="hello")
    assert (await runtime.run(session_id="session")).state == RunState.COMPLETED
    repeated = await runtime.create_session(
        session_id="session", config=config, metadata={"title": "one"}
    )
    assert repeated == await store.read_session(session_id="session")
    history = await runtime.history(session_id="session")
    rebuilt = AgentSession.from_history(history)
    assert rebuilt.record.config == config
    assert rebuilt.metadata == {"title": "one"}
    assert not hasattr(rebuilt, "run_owner")
    assert not hasattr(rebuilt, "run_start_event_index")
    with sqlite3.connect(database) as connection:
        connection.execute(
            "UPDATE agent_sessions SET config_json = ?",
            (config.model_copy(update={"system_prompt": "Changed"}).model_dump_json(),),
        )
    with pytest.raises(ValueError, match="creation fact"):
        await runtime.restore(session_id="session")
    assert AgentSession.from_history(history).record.config == config
    with pytest.raises(ValueError, match="creation fact"):
        AgentSession.from_history(history[1:])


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
        assert not hasattr(context, "run_id")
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
                model_call=CallContributions(interceptors=(Inspect(),), control_wrappers=(repeat,)),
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


def test_interception_contexts_enforce_phase_and_reply_shape():
    operation = Operation(kind="tool", name="echo")
    request = ApprovalRequest(prompt="Reply", allowed_actors=("operator",))
    response = ApprovalResponse(request_id=request.request_id, actor_id="operator", approved=True)
    with pytest.raises(ValueError, match="matching request"):
        BeforeInterception(session_id="session", operation=operation, response=response)
    with pytest.raises(ValueError, match="matching request"):
        BeforeInterception(
            session_id="session", operation=operation, request=request, response=response
        )
    with pytest.raises(TypeError):
        AfterInterception(session_id="session", operation=operation)
    before = BeforeInterception(
        session_id="session",
        operation=operation,
        request=request,
        response=response,
        responded_at=datetime.now(UTC),
    )
    assert not hasattr(before, "result")
    after = AfterInterception(
        session_id="session",
        operation=operation,
        result=ReasoningEvent(session_id="session", content="done"),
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
        OperationContext(
            call=CallContext(session_id="session", operation=Operation(kind="model", name="model")),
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
