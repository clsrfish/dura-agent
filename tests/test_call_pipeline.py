from dataclasses import replace
from pathlib import Path

import pytest
from execution_helpers import execute_call, invocation, model_call_request, tool_call_request

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.core.session import AgentSessionConfig
from dura_agent.core.session.agent_session import AgentSession
from dura_agent.core.session.call import Call
from dura_agent.core.session.events import (
    CallRequestedEvent,
    ModelCallFinishedEvent,
    SessionStartedEvent,
    ToolCallFinishedEvent,
)
from dura_agent.extensions.builtin.tools import built_in_tools
from dura_agent.runtime._async import best_effort
from dura_agent.runtime.contracts import CallContext, ModelProvider
from dura_agent.runtime.execution.handler import build_operation_handler
from dura_agent.runtime.pipeline import PipelineHandler
from dura_agent.runtime.storage import ToolExecutionClaim
from dura_agent.runtime.tools import ToolRegistry


class StubProvider(ModelProvider):
    async def complete(self, context: CallContext) -> ModelCallFinishedEvent:
        return ModelCallFinishedEvent(
            session_id=context.session_id,
            operation_id=context.operation.operation_id,
            content="base",
        )


class TracingProvider(ModelProvider):
    def __init__(self, trace: list[str]) -> None:
        self._trace = trace

    async def complete(self, context: CallContext) -> ModelCallFinishedEvent:
        self._trace.append("model")
        return ModelCallFinishedEvent(
            session_id=context.session_id,
            operation_id=context.operation.operation_id,
            content="done",
        )


class FailingProvider(ModelProvider):
    async def complete(self, context: CallContext) -> ModelCallFinishedEvent:
        raise LookupError("model unavailable")


class ReplaceModelContentWrapper:
    async def __call__(
        self,
        context: CallContext,
        call_next: PipelineHandler[CallContext, ModelCallFinishedEvent],
    ) -> ModelCallFinishedEvent:
        event = await call_next(context)
        return event.model_copy(update={"content": "extended"})


async def test_model_wrappers_use_onion_order(tmp_path: Path) -> None:
    trace: list[str] = []
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    await store.initialize()

    async def outer(
        context: CallContext,
        call_next: PipelineHandler[CallContext, ModelCallFinishedEvent],
    ) -> ModelCallFinishedEvent:
        trace.append("outer_before")
        result = await call_next(context)
        trace.append("outer_after")
        return result

    async def inner(
        context: CallContext,
        call_next: PipelineHandler[CallContext, ModelCallFinishedEvent],
    ) -> ModelCallFinishedEvent:
        trace.append("inner_before")
        result = await call_next(context)
        trace.append("inner_after")
        return result

    handler = build_operation_handler(
        provider=TracingProvider(trace),
        tools=ToolRegistry(),
        tool_executions=store,
        model_call_wrappers=(outer, inner),
    )

    await execute_call(handler, invocation(model_call_request(), _session()))

    assert trace == [
        "outer_before",
        "inner_before",
        "model",
        "inner_after",
        "outer_after",
    ]


async def test_model_wrapper_can_transform_result(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    await store.initialize()
    handler = build_operation_handler(
        provider=StubProvider(),
        tools=ToolRegistry(),
        tool_executions=store,
        model_call_wrappers=(ReplaceModelContentWrapper(),),
    )

    event = await execute_call(handler, invocation(model_call_request(), _session()))
    assert isinstance(event, ModelCallFinishedEvent)
    assert event.content == "extended"


async def test_instrumentation_wrapper_surrounds_execution(tmp_path: Path) -> None:
    trace: list[str] = []
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    await store.initialize()

    async def instrument(context, call_next):
        trace.append("started")
        result = await call_next(context)
        trace.append(f"completed:{result.content}")
        return result

    handler = build_operation_handler(
        provider=TracingProvider(trace),
        tools=ToolRegistry(),
        tool_executions=store,
        model_call_wrappers=(instrument,),
    )

    await execute_call(handler, invocation(model_call_request(), _session()))

    assert trace == ["started", "model", "completed:done"]


async def test_instrumentation_wraps_retries_in_the_same_pipeline(tmp_path: Path) -> None:
    trace: list[str] = []
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    await store.initialize()

    async def instrument(context, call_next):
        trace.append("started")
        result = await call_next(context)
        trace.append("completed")
        return result

    async def retry(
        context: CallContext,
        call_next: PipelineHandler[CallContext, ModelCallFinishedEvent],
    ) -> ModelCallFinishedEvent:
        trace.append("attempt")
        await call_next(context)
        trace.append("attempt")
        return await call_next(context)

    handler = build_operation_handler(
        provider=TracingProvider(trace),
        tools=ToolRegistry(),
        tool_executions=store,
        model_call_wrappers=(instrument, retry),
    )

    await execute_call(handler, invocation(model_call_request(), _session()))

    assert trace == [
        "started",
        "attempt",
        "model",
        "attempt",
        "model",
        "completed",
    ]


async def test_wrapper_can_isolate_its_own_instrumentation_failure(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    await store.initialize()

    async def instrument(context, call_next):
        async with best_effort("test telemetry"):
            raise RuntimeError("telemetry unavailable")
        return await call_next(context)

    handler = build_operation_handler(
        provider=StubProvider(),
        tools=ToolRegistry(),
        tool_executions=store,
        model_call_wrappers=(instrument,),
    )

    with caplog.at_level("ERROR", logger="dura_agent.runtime._async"):
        event = await execute_call(handler, invocation(model_call_request(), _session()))

    assert isinstance(event, ModelCallFinishedEvent)
    assert event.content == "base"
    assert "test telemetry failed" in caplog.text


async def test_wrapper_sees_call_failure_without_replacing_it(tmp_path: Path) -> None:
    failures: list[str] = []
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    await store.initialize()

    async def instrument(context, call_next):
        try:
            return await call_next(context)
        except Exception as error:
            failures.append(str(error))
            raise

    handler = build_operation_handler(
        provider=FailingProvider(),
        tools=ToolRegistry(),
        tool_executions=store,
        model_call_wrappers=(instrument,),
    )

    with pytest.raises(LookupError, match="model unavailable"):
        await execute_call(handler, invocation(model_call_request(), _session()))

    assert failures == ["model unavailable"]


async def test_tool_extensions_run_for_each_call(tmp_path: Path) -> None:
    trace: list[str] = []
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    session = await _stored_session(store)

    async def instrument(context, call_next):
        trace.append(f"started:{context.operation.operation_id}")
        result = await call_next(context)
        trace.append(f"completed:{context.operation.operation_id}")
        return result

    async def trace_call(
        context: CallContext,
        call_next: PipelineHandler[CallContext, ToolCallFinishedEvent],
    ) -> ToolCallFinishedEvent:
        trace.append(f"before:{context.operation.operation_id}")
        result = await call_next(context)
        trace.append(f"after:{context.operation.operation_id}")
        return result

    handler = build_operation_handler(
        provider=StubProvider(),
        tools=ToolRegistry(built_in_tools(enabled=("echo",))),
        tool_executions=store,
        tool_call_wrappers=(instrument, trace_call),
    )

    events = [
        await execute_call(
            handler,
            invocation(
                tool_call_request(operation_id=identifier, name="echo", arguments={"text": text}),
                session,
            ),
        )
        for identifier, text in (("echo-1", "one"), ("echo-2", "two"))
    ]

    assert [event.result for event in events if isinstance(event, ToolCallFinishedEvent)] == [
        "one",
        "two",
    ]
    assert trace == [
        "started:echo-1",
        "before:echo-1",
        "after:echo-1",
        "completed:echo-1",
        "started:echo-2",
        "before:echo-2",
        "after:echo-2",
        "completed:echo-2",
    ]


async def test_tool_pipeline_rejects_mismatched_result_id(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    session = await _stored_session(store)

    async def wrong_result(
        context: CallContext,
        call_next: PipelineHandler[CallContext, ToolCallFinishedEvent],
    ) -> ToolCallFinishedEvent:
        del context, call_next
        return ToolCallFinishedEvent(
            session_id="session",
            tool_call_id="different-call",
            outcome="failed",
            result="wrong",
        )

    handler = build_operation_handler(
        provider=StubProvider(),
        tools=ToolRegistry(),
        tool_executions=store,
        tool_call_wrappers=(wrong_result,),
    )

    with pytest.raises(ValueError, match="different call"):
        await execute_call(
            handler,
            invocation(tool_call_request(operation_id="expected-call", name="missing"), session),
        )


async def test_call_context_preserves_operation_identity_and_runtime_metadata(
    tmp_path: Path,
) -> None:
    claimed: list[CallRequestedEvent] = []
    contexts: list[CallContext] = []

    class RecordingStore(SqliteRuntimeStore):
        async def claim_tool_call(
            self,
            *,
            session_id: str,
            operation: CallRequestedEvent,
            owner: str,
        ) -> ToolExecutionClaim:
            claimed.append(operation.model_copy(deep=True))
            return await super().claim_tool_call(
                session_id=session_id,
                operation=operation,
                owner=owner,
            )

    async def instrument(context, call_next):
        contexts.append(context)
        return await call_next(context)

    store = RecordingStore(tmp_path / "runtime.db")
    session = await _stored_session(store)
    handler = build_operation_handler(
        provider=StubProvider(),
        tools=ToolRegistry(built_in_tools(enabled=("echo",))),
        tool_executions=store,
        model_call_wrappers=(instrument,),
        tool_call_wrappers=(instrument,),
    )
    model_operation = model_call_request(session_id=session.session_id)
    tool_operation = tool_call_request(
        session_id=session.session_id,
        operation_id="echo-call",
        name="echo",
        arguments={"text": "hello"},
    )
    await execute_call(handler, invocation(model_operation, session))
    result = await execute_call(handler, invocation(tool_operation, session))
    assert isinstance(result, ToolCallFinishedEvent)
    assert result.tool_call_id == tool_operation.operation_id
    assert result.result == "hello"
    assert claimed == [tool_operation]
    assert claimed[0].fingerprint == tool_operation.fingerprint
    assert [context.operation for context in contexts] == [model_operation, tool_operation]
    assert all(type(context) is CallContext for context in contexts)
    assert all(context.session_id == session.session_id for context in contexts)
    assert all(not hasattr(context, "session") for context in contexts)
    assert all(context.run_id and context.event_id and context.attempt_id for context in contexts)
    assert contexts[1].operation is not tool_operation


async def test_unified_context_preserves_metadata_without_exposing_continuation_history(tmp_path):
    observed = []
    session = _session()
    model = model_call_request(session_id=session.session_id)
    parent = tool_call_request(
        session_id=session.session_id, name="parent", arguments={"secret": "private"}
    )
    child_request = model_call_request(session_id=session.session_id, prompt="Private child task")
    child = Call(
        child_request,
        (
            parent,
            child_request,
            ModelCallFinishedEvent(
                session_id=child_request.session_id,
                operation_id=child_request.operation_id,
                content="Private child output",
            ),
        ),
    )

    class InspectProvider:
        async def complete(self, context):
            observed.append(context)
            assert context.parent is None and context.children == ()
            return ModelCallFinishedEvent(
                session_id=context.session_id,
                operation_id=context.operation.operation_id,
                content="Done",
            )

    async def inspect(context, call_next):
        observed.append(context)
        assert context.parent is None and context.children == ()
        return await call_next(context)

    handler = build_operation_handler(
        provider=InspectProvider(),
        tools=ToolRegistry(),
        tool_executions=SqliteRuntimeStore(tmp_path / "runtime.db"),
        model_call_wrappers=(inspect,),
    )
    context = replace(
        invocation(model, session),
        parent=parent,
        children=(child,),
        run_id="run",
        event_id="request",
        attempt_id="attempt",
        agent_name="profile",
    )
    await handler(context)
    assert len(observed) == 2
    for downstream in observed:
        assert downstream.operation == model
        assert downstream.model_request == context.model_request
        assert (
            downstream.run_id,
            downstream.event_id,
            downstream.attempt_id,
            downstream.agent_name,
        ) == (
            "run",
            "request",
            "attempt",
            "profile",
        )
    assert context.parent == parent and context.children == (child,)


@pytest.mark.parametrize("kind", ["model", "tool"])
@pytest.mark.parametrize(
    "change", ["operation", "session", "run_id", "event_id", "attempt_id", "agent_name"]
)
async def test_call_wrappers_cannot_replace_operation_or_session(
    tmp_path: Path, kind: str, change: str
) -> None:
    trace = []

    async def rewrite(context, call_next):
        if change == "operation":
            context = replace(
                context,
                operation=context.operation.model_copy(update={"operation_id": "substituted"}),
            )
        elif change == "session":
            context = replace(context, session_id="different-session")
        else:
            context = replace(context, **{change: "substituted"})
        return await call_next(context)

    handler = build_operation_handler(
        provider=TracingProvider(trace),
        tools=ToolRegistry(built_in_tools(enabled=("echo",))),
        tool_executions=SqliteRuntimeStore(tmp_path / "runtime.db"),
        **{f"{kind}_call_wrappers": (rewrite,)},
    )
    operation = (
        model_call_request(operation_id="expected")
        if kind == "model"
        else tool_call_request(
            operation_id="expected",
            name="model" if kind == "model" else "echo",
            arguments={"text": "hello"} if kind == "tool" else {},
        )
    )
    with pytest.raises(ValueError, match="invocation input"):
        await execute_call(handler, invocation(operation, _session()))
    assert trace == []


async def _stored_session(store: SqliteRuntimeStore) -> AgentSession:
    await store.initialize()
    session = _session()
    await store.create_session(
        event=SessionStartedEvent(session_id=session.session_id, config=session.config, metadata={})
    )
    assert await store.acquire_run(
        session_id=session.session_id,
        owner="test-run",
        lease_seconds=60,
    )
    assert not hasattr(session, "run_owner")
    return session


def _session() -> AgentSession:
    return AgentSession.from_history(
        (
            SessionStartedEvent(
                session_id="session-1", config=AgentSessionConfig(max_operations_per_run=32)
            ),
        )
    )
