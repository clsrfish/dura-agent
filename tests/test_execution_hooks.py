from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.core.events import ReasoningEvent, ToolCallFinishedEvent
from dura_agent.core.hooks.call import CallContext
from dura_agent.core.hooks.model_call import (
    ModelCallHandler,
    ModelCallObserver,
)
from dura_agent.core.hooks.tool_call import (
    ToolCallHandler,
    ToolCallObserver,
)
from dura_agent.core.messages import ModelMessage
from dura_agent.core.operations import Operation
from dura_agent.core.pipeline import LifecycleObserver
from dura_agent.core.ports.model import ModelProvider, ModelResponse
from dura_agent.core.ports.tools import ToolExecutionClaim
from dura_agent.core.session import AgentSession, AgentSessionConfig, AgentSessionRecord
from dura_agent.core.tools import ToolDefinition, ToolRegistry
from dura_agent.extensions.builtin.tools import built_in_tools
from dura_agent.runtime.execution.handler import build_operation_handler


class StubProvider(ModelProvider):
    async def complete(
        self,
        messages: Sequence[ModelMessage],
        tools: Sequence[ToolDefinition],
    ) -> ModelResponse:
        del messages, tools
        return ModelResponse(content="base")


class TracingProvider(ModelProvider):
    def __init__(self, trace: list[str]) -> None:
        self._trace = trace

    async def complete(
        self,
        messages: Sequence[ModelMessage],
        tools: Sequence[ToolDefinition],
    ) -> ModelResponse:
        del messages, tools
        self._trace.append("model")
        return ModelResponse(content="done")


class FailingProvider(ModelProvider):
    async def complete(
        self,
        messages: Sequence[ModelMessage],
        tools: Sequence[ToolDefinition],
    ) -> ModelResponse:
        del messages, tools
        raise LookupError("model unavailable")


class ReplaceModelContentWrapper:
    async def __call__(
        self,
        context: CallContext,
        call_next: ModelCallHandler,
    ) -> ReasoningEvent:
        event = await call_next(context)
        return event.model_copy(update={"content": "extended"})


async def test_model_wrappers_use_onion_order(tmp_path: Path) -> None:
    trace: list[str] = []
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    await store.initialize()

    async def outer(
        context: CallContext,
        call_next: ModelCallHandler,
    ) -> ReasoningEvent:
        trace.append("outer_before")
        result = await call_next(context)
        trace.append("outer_after")
        return result

    async def inner(
        context: CallContext,
        call_next: ModelCallHandler,
    ) -> ReasoningEvent:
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

    await handler(Operation(kind="model", name="model"), _session())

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

    event = await handler(Operation(kind="model", name="model"), _session())
    assert isinstance(event, ReasoningEvent)
    assert event.content == "extended"


async def test_lifecycle_observer_is_adapted_to_wrapper(tmp_path: Path) -> None:
    trace: list[str] = []
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    await store.initialize()

    async def started(context: CallContext) -> None:
        del context
        trace.append("started")

    async def completed(
        context: CallContext,
        result: ReasoningEvent,
    ) -> None:
        del context
        trace.append(f"completed:{result.content}")

    observer: ModelCallObserver = LifecycleObserver(
        started=started,
        completed=completed,
    )
    handler = build_operation_handler(
        provider=TracingProvider(trace),
        tools=ToolRegistry(),
        tool_executions=store,
        model_call_observers=(observer,),
    )

    await handler(Operation(kind="model", name="model"), _session())

    assert trace == ["started", "model", "completed:done"]


async def test_lifecycle_observer_wraps_control_retries(tmp_path: Path) -> None:
    trace: list[str] = []
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    await store.initialize()

    async def started(context: CallContext) -> None:
        del context
        trace.append("started")

    async def completed(
        context: CallContext,
        result: ReasoningEvent,
    ) -> None:
        del context, result
        trace.append("completed")

    async def retry(
        context: CallContext,
        call_next: ModelCallHandler,
    ) -> ReasoningEvent:
        trace.append("attempt")
        await call_next(context)
        trace.append("attempt")
        return await call_next(context)

    observer: ModelCallObserver = LifecycleObserver(
        started=started,
        completed=completed,
    )
    handler = build_operation_handler(
        provider=TracingProvider(trace),
        tools=ToolRegistry(),
        tool_executions=store,
        model_call_observers=(observer,),
        model_call_wrappers=(retry,),
    )

    await handler(Operation(kind="model", name="model"), _session())

    assert trace == [
        "started",
        "attempt",
        "model",
        "attempt",
        "model",
        "completed",
    ]


async def test_lifecycle_observer_failure_does_not_block_call(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    await store.initialize()

    async def started(context: CallContext) -> None:
        del context
        raise RuntimeError("telemetry unavailable")

    observer: ModelCallObserver = LifecycleObserver(started=started)
    handler = build_operation_handler(
        provider=StubProvider(),
        tools=ToolRegistry(),
        tool_executions=store,
        model_call_observers=(observer,),
    )

    with caplog.at_level("ERROR", logger="dura_agent.core.pipeline"):
        event = await handler(Operation(kind="model", name="model"), _session())

    assert isinstance(event, ReasoningEvent)
    assert event.content == "base"
    assert "lifecycle observer callback failed during started" in caplog.text


async def test_lifecycle_observer_sees_call_failure(tmp_path: Path) -> None:
    failures: list[str] = []
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    await store.initialize()

    async def failed(
        context: CallContext,
        error: Exception,
    ) -> None:
        del context
        failures.append(str(error))

    observer: ModelCallObserver = LifecycleObserver(failed=failed)
    handler = build_operation_handler(
        provider=FailingProvider(),
        tools=ToolRegistry(),
        tool_executions=store,
        model_call_observers=(observer,),
    )

    with pytest.raises(LookupError, match="model unavailable"):
        await handler(Operation(kind="model", name="model"), _session())

    assert failures == ["model unavailable"]


async def test_tool_extensions_run_for_each_call(tmp_path: Path) -> None:
    trace: list[str] = []
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    session = await _stored_session(store)

    async def started(context: CallContext) -> None:
        trace.append(f"started:{context.operation.operation_id}")

    async def completed(
        context: CallContext,
        result: ToolCallFinishedEvent,
    ) -> None:
        del result
        trace.append(f"completed:{context.operation.operation_id}")

    async def trace_call(
        context: CallContext,
        call_next: ToolCallHandler,
    ) -> ToolCallFinishedEvent:
        trace.append(f"before:{context.operation.operation_id}")
        result = await call_next(context)
        trace.append(f"after:{context.operation.operation_id}")
        return result

    observer: ToolCallObserver = LifecycleObserver(
        started=started,
        completed=completed,
    )
    handler = build_operation_handler(
        provider=StubProvider(),
        tools=ToolRegistry(built_in_tools(enabled=("echo",))),
        tool_executions=store,
        tool_call_observers=(observer,),
        tool_call_wrappers=(trace_call,),
    )

    events = [
        await handler(
            Operation(operation_id=identifier, kind="tool", name="echo", arguments={"text": text}),
            session,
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
        call_next: ToolCallHandler,
    ) -> ToolCallFinishedEvent:
        del context, call_next
        return ToolCallFinishedEvent(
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
        await handler(
            Operation(operation_id="expected-call", kind="tool", name="missing"),
            session,
        )


async def test_shared_context_and_operation_reach_tool_ledger_without_conversion(
    tmp_path: Path,
) -> None:
    claimed: list[Operation] = []
    contexts: list[CallContext] = []

    class RecordingStore(SqliteRuntimeStore):
        async def claim_tool_call(
            self,
            *,
            session_id: str,
            agent_id: str,
            operation: Operation,
            owner: str,
        ) -> ToolExecutionClaim:
            claimed.append(operation.model_copy(deep=True))
            return await super().claim_tool_call(
                session_id=session_id,
                agent_id=agent_id,
                operation=operation,
                owner=owner,
            )

    async def started(context: CallContext) -> None:
        contexts.append(context)

    store = RecordingStore(tmp_path / "runtime.db")
    session = await _stored_session(store)
    handler = build_operation_handler(
        provider=StubProvider(),
        tools=ToolRegistry(built_in_tools(enabled=("echo",))),
        tool_executions=store,
        model_call_observers=(LifecycleObserver(started=started),),
        tool_call_observers=(LifecycleObserver(started=started),),
    )
    model_operation = Operation(kind="model", name="model")
    tool_operation = Operation(
        operation_id="echo-call", kind="tool", name="echo", arguments={"text": "hello"}
    )
    await handler(model_operation, session)
    result = await handler(tool_operation, session)
    assert isinstance(result, ToolCallFinishedEvent)
    assert result.tool_call_id == tool_operation.operation_id
    assert result.result == "hello"
    assert claimed == [tool_operation]
    assert claimed[0].fingerprint == tool_operation.fingerprint
    assert [context.operation for context in contexts] == [model_operation, tool_operation]
    assert all(type(context) is CallContext and context.session is session for context in contexts)
    assert contexts[1].operation is not tool_operation


@pytest.mark.parametrize("kind", ["model", "tool"])
@pytest.mark.parametrize("change", ["operation", "session"])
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
        else:
            context = replace(context, session=_session())
        return await call_next(context)

    handler = build_operation_handler(
        provider=TracingProvider(trace),
        tools=ToolRegistry(built_in_tools(enabled=("echo",))),
        tool_executions=SqliteRuntimeStore(tmp_path / "runtime.db"),
        **{f"{kind}_call_wrappers": (rewrite,)},
    )
    operation = Operation(
        operation_id="expected", kind=kind, name="model" if kind == "model" else "echo"
    )
    with pytest.raises(ValueError, match=r"persisted operation|execution session"):
        await handler(operation, _session())
    assert trace == []


async def _stored_session(store: SqliteRuntimeStore) -> AgentSession:
    await store.initialize()
    session = _session()
    await store.create_session(
        session_id=session.session_id,
        agent_id=session.agent_id,
        config=session.record.config,
        metadata={},
    )
    assert await store.acquire_run(
        session_id=session.session_id,
        agent_id=session.agent_id,
        owner="test-run",
        lease_seconds=60,
    )
    session.run_owner = "test-run"
    return session


def _session() -> AgentSession:
    now = datetime.now(UTC)
    return AgentSession(
        record=AgentSessionRecord(
            session_id="session-1",
            agent_id="agent-1",
            created_at=now,
            updated_at=now,
            config=AgentSessionConfig(max_operations_per_run=32),
        ),
    )
