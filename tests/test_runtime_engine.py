import asyncio
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from execution_helpers import (
    completed_model_events,
    consume_tool,
    model_call_request,
    model_result,
    tool_call_request,
)
from pydantic import JsonValue
from tool_arguments import AddArguments, EmptyArguments

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.core.execution import (
    CallContext,
    Interceptor,
    ModelProvider,
    ModelRequest,
    OperationHandler,
    RunContext,
)
from dura_agent.core.session.agent_session import AgentSession
from dura_agent.core.session.events import (
    ModelCallFinishedEvent,
    SessionStartedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    UserMessageEvent,
)
from dura_agent.core.session.models import (
    AgentSessionConfig,
    ExtensionBinding,
    SessionBinding,
)
from dura_agent.core.storage import RunLeaseLostError
from dura_agent.core.tools import BoundTool, ToolDispatch, ToolExecutionError, ToolRegistry
from dura_agent.core.tools.contracts import ToolCall
from dura_agent.core.tools.function import FunctionTool
from dura_agent.extensions.builtin.hitl import ApprovalConfig, ApprovalInterceptor
from dura_agent.extensions.builtin.tool_budget import (
    ToolCallBudgetConfig,
    ToolCallBudgetInterceptor,
)
from dura_agent.extensions.builtin.tools import built_in_tools
from dura_agent.runtime import AgentRuntime
from dura_agent.runtime.execution.handler import build_operation_handler


class StubProvider(ModelProvider):
    def __init__(self, responses: Sequence[ModelCallFinishedEvent]) -> None:
        self._responses = list(responses)
        self.requests: list[ModelRequest] = []

    async def complete(self, context: CallContext) -> ModelCallFinishedEvent:
        request = context.model_request
        assert request is not None
        self.requests.append(request)
        if not self._responses:
            raise AssertionError("unexpected model request")
        return self._responses.pop(0).model_copy(
            update={
                "session_id": context.session_id,
                "operation_id": context.operation.operation_id,
            }
        )


class FailingHeartbeatStore(SqliteRuntimeStore):
    def __init__(self, database: Path) -> None:
        super().__init__(database)
        self.renew_attempted = asyncio.Event()

    async def renew_run(
        self,
        *,
        session_id: str,
        owner: str,
        lease_seconds: int,
    ) -> bool:
        del session_id, owner, lease_seconds
        self.renew_attempted.set()
        raise RuntimeError("heartbeat storage failure")


class BlockingAcquireStore(SqliteRuntimeStore):
    def __init__(self, database: Path) -> None:
        super().__init__(database)
        self.acquire_committed = asyncio.Event()
        self.allow_acquire_return = asyncio.Event()
        self._block_next_acquire = True

    async def acquire_run(
        self,
        *,
        session_id: str,
        owner: str,
        lease_seconds: int,
    ) -> bool:
        acquired = await super().acquire_run(
            session_id=session_id,
            owner=owner,
            lease_seconds=lease_seconds,
        )
        if self._block_next_acquire:
            self._block_next_acquire = False
            self.acquire_committed.set()
            await self.allow_acquire_return.wait()
        return acquired


class FailingReleaseStore(SqliteRuntimeStore):
    async def release_run(
        self,
        *,
        session_id: str,
        owner: str,
    ) -> None:
        await super().release_run(
            session_id=session_id,
            owner=owner,
        )
        raise RuntimeError("release storage failure")


def test_session_decides_next_operation_from_history() -> None:
    empty = _session()
    with_message = AgentSession(
        history=[
            SessionStartedEvent(
                session_id="session-1", config=AgentSessionConfig(max_operations_per_run=32)
            ),
            UserMessageEvent(session_id="session-1", content="hello"),
        ],
    )
    call = ToolCall(tool_call_id="call-1", name="test", arguments={})
    with_tool = AgentSession.from_history(with_message.history)
    with_tool = with_tool.apply(*completed_model_events("session-1", tool_calls=(call,)))

    assert empty.next_operation() is None
    model = with_message.next_operation()
    assert model is not None and model.kind == "model"
    requested = with_tool.next_operation()
    assert requested.kind == "tool"
    assert requested.session_id == with_tool.session_id
    assert requested.operation_id == call.tool_call_id
    assert requested.name == call.name and requested.arguments == call.arguments


def test_next_operation_reuses_active_identity_and_detaches_input() -> None:
    call = ToolCall(tool_call_id="first", name="echo", arguments={"nested": {"text": "original"}})
    session = _session()
    session = session.apply(
        UserMessageEvent(session_id="session-1", content="Run"),
        *completed_model_events("session-1", tool_calls=(call,)),
    )
    proposed = session.next_operation()
    assert proposed is not None
    nested = proposed.arguments["nested"]
    assert isinstance(nested, dict)
    nested["text"] = "changed"
    operation = session.next_operation()
    assert operation is not None and operation.arguments == {"nested": {"text": "original"}}
    session = session.apply(operation)
    restored = AgentSession.from_history(session.history)
    active = restored.next_operation()
    assert active == operation
    active.arguments.clear()
    assert restored.next_operation() == operation


async def test_single_operation_handler_resumes_remaining_batch_after_restart(
    tmp_path: Path,
) -> None:
    dispatched = []
    calls = tuple(
        ToolCall(tool_call_id=identifier, name="echo", arguments={"text": identifier})
        for identifier in ("first", "second")
    )

    async def execute(context):
        operation = context.call.operation
        assert context.event_id and context.attempt_id and context.run_id
        assert not hasattr(context, "session")
        dispatched.append((operation.kind, operation.operation_id))
        if operation.kind == "model":
            return ModelCallFinishedEvent(
                session_id="session-1",
                operation_id=operation.operation_id,
                content="",
                tool_calls=()
                if any(
                    isinstance(event, ModelCallFinishedEvent)
                    for event in context.call.model_request.events
                )
                else calls,
            )
        return ToolCallDispatchedEvent(
            session_id="session-1",
            tool_call_id=operation.operation_id,
            tool_name=operation.name,
            tool_version="1",
            operation_fingerprint=operation.fingerprint,
            request=ToolDispatch(arguments=operation.arguments),
        )

    async def consume(event, context):
        return ToolCallFinishedEvent(
            session_id=event.session_id,
            tool_call_id=event.tool_call_id,
            request_id=event.request.request_id,
            outcome="succeeded",
            result=event.request.arguments,
        )

    database = tmp_path / "runtime.db"

    def assemble():
        return AgentRuntime(
            store=SqliteRuntimeStore(database),
            operation_handler=OperationHandler(execute=execute, consume_tool_call=consume),
            default_session_config=AgentSessionConfig(max_operations_per_run=2),
        )

    runtime = assemble()
    await runtime.initialize()
    key = {"session_id": "session-1"}
    await runtime.submit_message(**key, content="Run")
    assert await runtime.run(**key) is None
    assert [kind for kind, _ in dispatched] == ["model", "tool"]
    runtime = assemble()
    session = await runtime.restore(**key)
    next_operation = session.next_operation()
    assert next_operation is not None and next_operation.operation_id == "second"
    await runtime.run(**key)
    assert (await runtime.restore(**key)).next_operation() is None
    assert [kind for kind, _ in dispatched] == ["model", "tool", "tool", "model"]
    assert [identifier for kind, identifier in dispatched if kind == "tool"] == ["first", "second"]
    results = [
        item.event
        for item in await runtime.history(**key)
        if isinstance(item.event, ToolCallFinishedEvent)
    ]
    assert [result.tool_call_id for result in results] == ["first", "second"]


def test_session_rejects_duplicate_tool_call_id() -> None:
    call = ToolCall(tool_call_id="call-1", name="test", arguments={})
    session = AgentSession(
        history=[
            SessionStartedEvent(
                session_id="session-1", config=AgentSessionConfig(max_operations_per_run=32)
            ),
            UserMessageEvent(session_id="session-1", content="hello"),
        ],
    )
    session = session.apply(*completed_model_events("session-1", tool_calls=(call,)))

    with pytest.raises(ValueError, match="duplicate tool_call_id"):
        session.apply(*completed_model_events("session-1", tool_calls=(call,)))


async def test_runtime_orchestrates_direct_answer(tmp_path: Path) -> None:
    provider = StubProvider([model_result(content="Hello.")])
    runtime = await _runtime(tmp_path, provider=provider, tools=ToolRegistry())
    await runtime.submit_message(
        session_id="session-1",
        content="Hi",
    )

    assert await runtime.run(session_id="session-1") is None
    session = await runtime.restore(session_id="session-1")
    assert session.next_operation() is None
    assert isinstance(session.last_event, ModelCallFinishedEvent)
    assert session.last_event.content == "Hello."
    assert await runtime.run(session_id="session-1") is None
    assert (await runtime.restore(session_id="session-1")).history == session.history
    assert len(provider.requests) == 1
    (event,) = provider.requests[0].events
    assert isinstance(event, UserMessageEvent) and event.content == "Hi"


async def test_run_pipeline_wraps_only_an_acquired_run(tmp_path: Path) -> None:
    trace: list[str] = []
    store = SqliteRuntimeStore(tmp_path / "runtime.db")

    async def instrument(context: RunContext, call_next):
        trace.append(f"started:{context.session_id}")
        acquired = await store.acquire_run(
            session_id=context.session_id,
            owner="competing-run",
            lease_seconds=60,
        )
        assert not acquired
        assert await call_next(context) is None
        trace.append(f"returned:{context.session_id}")

    runtime = AgentRuntime(
        store=store,
        operation_handler=build_operation_handler(
            provider=StubProvider([model_result(content="done")]),
            tools=ToolRegistry(),
            tool_executions=store,
        ),
        run_wrappers=(instrument,),
    )
    await runtime.initialize()
    await runtime.submit_message(
        session_id="session-1",
        content="hello",
    )

    assert await runtime.run(session_id="session-1") is None
    acquired_after = await store.acquire_run(
        session_id="session-1",
        owner="after-run",
        lease_seconds=60,
    )
    if acquired_after:
        await store.release_run(
            session_id="session-1",
            owner="after-run",
        )

    assert acquired_after
    assert trace == [
        "started:session-1",
        "returned:session-1",
    ]


@pytest.mark.parametrize("mutate", [False, True])
@pytest.mark.parametrize(
    "changes",
    [
        {"run_id": "another-run"},
        {"session_id": "another-session"},
        {"agent_name": "another-agent"},
        {"start_event_index": 10},
    ],
)
async def test_run_wrapper_cannot_change_invocation_input(tmp_path: Path, changes, mutate) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    provider = StubProvider([])

    async def redirect(context: RunContext, call_next):
        if mutate:
            for name, value in changes.items():
                object.__setattr__(context, name, value)
        else:
            context = replace(context, **changes)
        await call_next(context)

    runtime = AgentRuntime(
        store=store,
        operation_handler=build_operation_handler(
            provider=provider, tools=ToolRegistry(), tool_executions=store
        ),
        run_wrappers=(redirect,),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session-1", content="hello")
    history = await runtime.history(session_id="session-1")
    with pytest.raises(ValueError, match="run wrappers cannot change invocation input"):
        await runtime.run(session_id="session-1")
    assert not provider.requests
    assert await runtime.history(session_id="session-1") == history
    assert await store.acquire_run(session_id="session-1", owner="next-run", lease_seconds=60)
    await store.release_run(session_id="session-1", owner="next-run")


async def test_heartbeat_failure_releases_run_lease(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    trace: list[str] = []
    store = FailingHeartbeatStore(tmp_path / "runtime.db")

    class BlockingProvider(ModelProvider):
        async def complete(self, context: CallContext) -> ModelCallFinishedEvent:

            await store.renew_attempted.wait()
            return ModelCallFinishedEvent(
                session_id=context.session_id,
                operation_id=context.operation.operation_id,
                content="done",
            )

    async def instrument(context: RunContext, call_next):
        try:
            await call_next(context)
        except Exception as error:
            trace.append(type(error).__name__)
            raise
        trace.append("completed")

    runtime = AgentRuntime(
        store=store,
        operation_handler=build_operation_handler(
            provider=BlockingProvider(),
            tools=ToolRegistry(),
            tool_executions=store,
        ),
        run_wrappers=(instrument,),
        run_lease_seconds=1,
    )
    await runtime.initialize()
    await runtime.submit_message(
        session_id="session-1",
        content="hello",
    )

    with (
        caplog.at_level("ERROR", logger="dura_agent.runtime.engine"),
        pytest.raises(RunLeaseLostError),
    ):
        await runtime.run(session_id="session-1")

    acquired = await store.acquire_run(
        session_id="session-1",
        owner="next-run",
        lease_seconds=60,
    )
    assert acquired
    assert "run lease heartbeat failed" in caplog.text
    assert trace == ["RunLeaseLostError"]
    await store.release_run(
        session_id="session-1",
        owner="next-run",
    )


async def test_cancellation_after_acquire_commit_releases_run(
    tmp_path: Path,
) -> None:
    store = BlockingAcquireStore(tmp_path / "runtime.db")
    runtime = AgentRuntime(
        store=store,
        operation_handler=build_operation_handler(
            provider=StubProvider([model_result(content="unused")]),
            tools=ToolRegistry(),
            tool_executions=store,
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(
        session_id="session-1",
        content="hello",
    )

    running = asyncio.create_task(runtime.run(session_id="session-1"))
    await store.acquire_committed.wait()
    running.cancel()
    store.allow_acquire_return.set()

    with pytest.raises(asyncio.CancelledError):
        await running

    acquired = await store.acquire_run(
        session_id="session-1",
        owner="next-run",
        lease_seconds=60,
    )
    assert acquired
    await store.release_run(
        session_id="session-1",
        owner="next-run",
    )


async def test_release_failure_does_not_mask_action_failure(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = FailingReleaseStore(tmp_path / "runtime.db")

    class FailingProvider(ModelProvider):
        async def complete(self, context: CallContext) -> ModelCallFinishedEvent:

            raise LookupError("model failure")

    runtime = AgentRuntime(
        store=store,
        operation_handler=build_operation_handler(
            provider=FailingProvider(),
            tools=ToolRegistry(),
            tool_executions=store,
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(
        session_id="session-1",
        content="hello",
    )

    with (
        caplog.at_level("ERROR", logger="dura_agent.runtime.engine"),
        pytest.raises(LookupError, match="model failure"),
    ):
        await runtime.run(session_id="session-1")

    assert "preserving primary error" in caplog.text


async def test_runtime_persists_tool_result_before_next_reasoning(
    tmp_path: Path,
) -> None:
    invocations = 0

    def add(arguments: AddArguments) -> JsonValue:
        nonlocal invocations
        invocations += 1
        return arguments.left + arguments.right

    call = ToolCall(
        tool_call_id="tool-call-1",
        name="add",
        arguments={"left": 2, "right": 3},
    )
    provider = StubProvider(
        [
            model_result(content="", tool_calls=(call,)),
            model_result(content="The answer is 5."),
        ]
    )
    tools = ToolRegistry(
        [
            BoundTool.from_tool(
                FunctionTool(
                    name="add",
                    description="Add two integers.",
                    arguments_type=AddArguments,
                    function=add,
                )
            )
        ]
    )
    runtime = await _runtime(tmp_path, provider=provider, tools=tools)
    await runtime.submit_message(
        session_id="session-1",
        content="What is 2 + 3?",
    )

    await runtime.run(session_id="session-1")
    history = await runtime.history(session_id="session-1")

    assert invocations == 1
    assert isinstance(provider.requests[1].events[-1], ToolCallFinishedEvent)
    assert [record.event.event_type for record in history] == [
        "session_started",
        "user_message",
        "model_call_requested",
        "model_call_finished",
        "tool_call_requested",
        "tool_call_dispatched",
        "tool_call_finished",
        "model_call_requested",
        "model_call_finished",
    ]


async def test_run_stops_only_at_action_boundary(tmp_path: Path) -> None:
    call = ToolCall(tool_call_id="tool-call-1", name="test", arguments={})
    provider = StubProvider([model_result(content="", tool_calls=(call,))])
    runtime = await _runtime(
        tmp_path,
        provider=provider,
        tools=ToolRegistry(),
        max_operations_per_run=1,
    )
    await runtime.submit_message(
        session_id="session-1",
        content="Use a tool.",
    )

    await runtime.run(session_id="session-1")
    session = await runtime.restore(session_id="session-1")

    assert len(provider.requests) == 1
    assert isinstance(session.last_event, ModelCallFinishedEvent)
    operation = session.next_operation()
    assert operation is not None and operation.kind == "tool"


async def test_session_max_operations_overrides_runtime_default(tmp_path: Path) -> None:
    call = ToolCall(tool_call_id="tool-call-1", name="test", arguments={})
    provider = StubProvider([model_result(content="", tool_calls=(call,))])
    runtime = await _runtime(
        tmp_path,
        provider=provider,
        tools=ToolRegistry(),
        max_operations_per_run=5,
    )
    await runtime.create_session(
        session_id="session-1",
        config=AgentSessionConfig(max_operations_per_run=1),
    )
    await runtime.submit_message(
        session_id="session-1",
        content="Use a tool.",
    )

    await runtime.run(session_id="session-1")
    session = await runtime.restore(session_id="session-1")
    assert len(provider.requests) == 1
    assert isinstance(session.last_event, ModelCallFinishedEvent)
    operation = session.next_operation()
    assert operation is not None and operation.operation_id == call.tool_call_id


async def test_session_config_survives_runtime_default_change(
    tmp_path: Path,
) -> None:
    database = tmp_path / "runtime.db"
    first_store = SqliteRuntimeStore(database)
    first_runtime = AgentRuntime(
        store=first_store,
        operation_handler=build_operation_handler(
            provider=StubProvider([]),
            tools=ToolRegistry(),
            tool_executions=first_store,
        ),
        default_session_config=AgentSessionConfig(max_operations_per_run=5),
    )
    await first_runtime.initialize()
    await first_runtime.submit_message(
        session_id="session-1",
        content="queued",
    )

    restarted_store = SqliteRuntimeStore(database)
    restarted_runtime = AgentRuntime(
        store=restarted_store,
        operation_handler=build_operation_handler(
            provider=StubProvider([]),
            tools=ToolRegistry(),
            tool_executions=restarted_store,
        ),
        default_session_config=AgentSessionConfig(max_operations_per_run=9),
    )
    await restarted_runtime.initialize()

    restored = await restarted_runtime.restore(
        session_id="session-1",
    )

    assert restored.max_operations_per_run == 5


async def test_queued_message_is_not_promoted_before_pending_tool(
    tmp_path: Path,
) -> None:
    call = ToolCall(tool_call_id="tool-call-1", name="test", arguments={})
    provider = StubProvider([model_result(content="", tool_calls=(call,))])
    runtime = await _runtime(
        tmp_path,
        provider=provider,
        tools=ToolRegistry(
            [
                BoundTool.from_tool(
                    FunctionTool(
                        name="test",
                        description="Test tool.",
                        arguments_type=EmptyArguments,
                        function=lambda arguments: "done",
                    )
                )
            ]
        ),
        max_operations_per_run=1,
    )
    await runtime.submit_message(
        session_id="session-1",
        content="first",
    )
    await runtime.run(session_id="session-1")
    await runtime.submit_message(
        session_id="session-1",
        content="queued",
    )

    await runtime.run(session_id="session-1")
    history = await runtime.history(session_id="session-1")

    user_messages = [
        record.event for record in history if isinstance(record.event, UserMessageEvent)
    ]
    assert [event.content for event in user_messages] == ["first"]
    assert isinstance(history[-1].event, ToolCallFinishedEvent)


async def test_known_tool_failure_is_persisted_as_failed(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    await store.initialize()
    session = _session()
    await store.create_session(
        event=SessionStartedEvent(session_id=session.session_id, config=session.config, metadata={})
    )
    await _acquire_run(store, session)

    def fail(arguments: EmptyArguments) -> JsonValue:
        del arguments
        raise ToolExecutionError("tool rejected the request")

    result = await consume_tool(
        tool_call_request(
            session_id=session.session_id, operation_id="tool-call-1", name="fail", arguments={}
        ),
        session_id=session.session_id,
        owner="test-run",
        tools=ToolRegistry(
            [
                BoundTool.from_tool(
                    FunctionTool(
                        name="fail",
                        description="Always fails.",
                        arguments_type=EmptyArguments,
                        function=fail,
                    )
                )
            ]
        ),
        tool_executions=store,
    )

    assert isinstance(result, ToolCallFinishedEvent)
    assert result.outcome == "failed"
    assert result.result == "tool rejected the request"


async def test_tool_execution_requires_a_run_owner_before_backend_access(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "uninitialized.db")
    with pytest.raises(ValueError, match="lease owner"):
        await consume_tool(
            tool_call_request(
                session_id=_session().session_id,
                operation_id="call",
                name="echo",
                arguments={"text": "hello"},
            ),
            session_id=_session().session_id,
            owner="",
            tools=ToolRegistry(built_in_tools(enabled=("echo",))),
            tool_executions=store,
        )
    assert not (tmp_path / "uninitialized.db").exists()


async def test_tool_execution_rejects_model_operations_before_backend_access(
    tmp_path: Path,
) -> None:
    from dura_agent.core.tools import ToolDispatch
    from dura_agent.runtime.execution.tool_call import perform_tool_call

    database = tmp_path / "uninitialized.db"
    operation = model_call_request(session_id=_session().session_id)
    dispatched = ToolCallDispatchedEvent(
        session_id=operation.session_id,
        tool_call_id=operation.operation_id,
        tool_name="echo",
        tool_version="1",
        operation_fingerprint=operation.fingerprint,
        request=ToolDispatch(arguments={"text": "hello"}),
    )
    with pytest.raises(ValueError, match="requires a tool operation"):
        await perform_tool_call(
            dispatched,
            operation=operation,
            owner="test-run",
            tools=ToolRegistry(built_in_tools(enabled=("echo",))),
            tool_executions=SqliteRuntimeStore(database),
        )
    assert not database.exists()


async def test_tool_budget_counts_durable_results_and_resets_between_runs(tmp_path: Path) -> None:
    provider = StubProvider(
        [
            model_result(
                content="",
                tool_calls=(
                    ToolCall(tool_call_id="first", name="echo", arguments={"text": "one"}),
                    ToolCall(tool_call_id="second", name="echo", arguments={"text": "two"}),
                ),
            ),
            model_result(content="done"),
            model_result(
                content="",
                tool_calls=(
                    ToolCall(tool_call_id="third", name="echo", arguments={"text": "three"}),
                ),
            ),
            model_result(content="done again"),
        ]
    )
    runtime = await _runtime(
        tmp_path,
        provider=provider,
        tools=ToolRegistry(built_in_tools(enabled=("echo",))),
        interceptors=(ToolCallBudgetInterceptor(config=ToolCallBudgetConfig(limit=1)),),
    )
    for message in ("first run", "second run"):
        await runtime.submit_message(session_id="session-1", content=message)
        await runtime.run(session_id="session-1")
        assert (await runtime.restore(session_id="session-1")).next_operation() is None
    results = [
        envelope.event
        for envelope in await runtime.history(session_id="session-1")
        if isinstance(envelope.event, ToolCallFinishedEvent)
    ]
    assert [(result.outcome, result.result) for result in results] == [
        ("succeeded", "one"),
        ("failed", "tool call budget exceeded: limit=1, used=1"),
        ("succeeded", "three"),
    ]


async def test_permission_interceptor_preserves_other_tool_calls(tmp_path: Path) -> None:
    runtime = await _runtime(
        tmp_path,
        provider=StubProvider(
            [
                model_result(
                    content="",
                    tool_calls=(
                        ToolCall(tool_call_id="blocked", name="blocked", arguments={}),
                        ToolCall(tool_call_id="allowed", name="echo", arguments={"text": "ok"}),
                    ),
                ),
                model_result(content="done"),
            ]
        ),
        tools=ToolRegistry(built_in_tools(enabled=("echo",))),
        interceptors=(ApprovalInterceptor(config=ApprovalConfig(denied_tools=("blocked",))),),
    )
    await runtime.submit_message(session_id="session-1", content="run")
    await runtime.run(session_id="session-1")
    assert (await runtime.restore(session_id="session-1")).next_operation() is None
    results = [
        envelope.event
        for envelope in await runtime.history(session_id="session-1")
        if isinstance(envelope.event, ToolCallFinishedEvent)
    ]
    assert [(result.outcome, result.result) for result in results] == [
        ("failed", "tool is denied: blocked"),
        ("succeeded", "ok"),
    ]


@pytest.mark.parametrize(
    "field",
    [
        "profile_name",
        "config",
        "tools",
        "extensions",
    ],
)
async def test_runtime_requires_matching_typed_binding(tmp_path: Path, field: str) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = AgentRuntime(
        store=store,
        operation_handler=build_operation_handler(
            provider=StubProvider([]), tools=ToolRegistry(), tool_executions=store
        ),
    )
    await runtime.initialize()
    differences = {
        "profile_name": "other",
        "config": AgentSessionConfig(max_operations_per_run=8),
        "tools": tuple(tool.definition for tool in built_in_tools(enabled=("echo",))),
        "extensions": (ExtensionBinding(id="retry", version="1", points=("model_call",)),),
    }
    await store.create_session(
        event=SessionStartedEvent(
            session_id="unbound",
            config=AgentSessionConfig(max_operations_per_run=8 if field == "config" else 32),
            binding=SessionBinding(**{field: differences[field]}),
        )
    )
    await store.enqueue(
        session_id="unbound",
        event=UserMessageEvent(session_id="unbound", content="hello"),
    )
    with pytest.raises(ValueError, match="execution binding"):
        await runtime.restore(session_id="unbound")
    history = await runtime.history(session_id="unbound")
    await runtime.run_ready()
    assert await runtime.history(session_id="unbound") == history


async def test_runtime_pins_call_extension_bindings(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    handler = build_operation_handler(
        provider=StubProvider([]), tools=ToolRegistry(), tool_executions=store
    )
    original = AgentRuntime(
        store=store,
        operation_handler=handler,
        session_binding=SessionBinding(
            extensions=(ExtensionBinding(id="retry", version="1", points=("model_call",)),)
        ),
    )
    await original.initialize()
    await original.submit_message(session_id="session-1", content="hello")
    changed = AgentRuntime(
        store=store,
        operation_handler=handler,
        session_binding=SessionBinding(
            extensions=(ExtensionBinding(id="retry", version="2", points=("model_call",)),)
        ),
    )
    with pytest.raises(ValueError, match="execution binding"):
        await changed.restore(session_id="session-1")
    history = await original.history(session_id="session-1")
    await changed.run_ready()
    assert await original.history(session_id="session-1") == history
    restored = await original.restore(session_id="session-1")
    assert restored.binding.extensions == (
        ExtensionBinding(id="retry", version="1", points=("model_call",)),
    )


async def test_builtin_argument_error_is_persisted_as_failed(
    tmp_path: Path,
) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    await store.initialize()
    session = _session()
    await store.create_session(
        event=SessionStartedEvent(session_id=session.session_id, config=session.config, metadata={})
    )
    await _acquire_run(store, session)

    result = await consume_tool(
        tool_call_request(
            session_id=session.session_id, operation_id="tool-call-1", name="echo", arguments={}
        ),
        session_id=session.session_id,
        owner="test-run",
        tools=ToolRegistry(built_in_tools(enabled=("echo",))),
        tool_executions=store,
    )

    assert result.outcome == "failed"
    assert isinstance(result.result, str)
    assert "invalid echo arguments" in result.result
    assert "Field required" in result.result


async def test_concurrent_run_is_rejected_before_tool_recovery(
    tmp_path: Path,
) -> None:
    tool_started = asyncio.Event()
    allow_tool_to_finish = asyncio.Event()

    async def blocking_tool(arguments: EmptyArguments) -> JsonValue:
        del arguments
        tool_started.set()
        await allow_tool_to_finish.wait()
        return "done"

    call = ToolCall(tool_call_id="tool-call-1", name="blocking", arguments={})
    provider = StubProvider(
        [
            model_result(content="", tool_calls=(call,)),
            model_result(content="done"),
        ]
    )
    runtime = await _runtime(
        tmp_path,
        provider=provider,
        tools=ToolRegistry(
            [
                BoundTool.from_tool(
                    FunctionTool(
                        name="blocking",
                        description="Blocks until released.",
                        arguments_type=EmptyArguments,
                        function=blocking_tool,
                    )
                )
            ]
        ),
        run_lease_seconds=1,
    )
    await runtime.submit_message(
        session_id="session-1",
        content="run the tool",
    )

    first_run = asyncio.create_task(runtime.run(session_id="session-1"))
    await tool_started.wait()
    await asyncio.sleep(1.2)
    history = await runtime.history(session_id="session-1")
    assert await runtime.run(session_id="session-1") is None
    assert await runtime.history(session_id="session-1") == history
    assert not first_run.done()
    allow_tool_to_finish.set()
    assert await first_run is None
    session = await runtime.restore(session_id="session-1")
    assert session.next_operation() is None
    assert len(provider.requests) == 2
    assert sum(isinstance(event, ToolCallFinishedEvent) for event in session.history) == 1


async def test_execution_recovers_uncertain_tool_without_runtime(
    tmp_path: Path,
) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    await store.initialize()
    session = _session()
    call = tool_call_request(
        session_id=session.session_id, operation_id="tool-call-1", name="side_effect", arguments={}
    )
    await store.create_session(
        event=SessionStartedEvent(session_id=session.session_id, config=session.config, metadata={})
    )
    await _acquire_run(store, session)
    await store.claim_tool_call(
        session_id=session.session_id,
        operation=call,
        owner="test-run",
    )
    invocations = 0

    def side_effect(arguments: EmptyArguments) -> JsonValue:
        nonlocal invocations
        del arguments
        invocations += 1
        return "done"

    result = await consume_tool(
        call,
        session_id=session.session_id,
        owner="test-run",
        tools=ToolRegistry(
            [
                BoundTool.from_tool(
                    FunctionTool(
                        name="side_effect",
                        description="Perform a side effect.",
                        arguments_type=EmptyArguments,
                        function=side_effect,
                    )
                )
            ]
        ),
        tool_executions=store,
    )

    assert invocations == 0
    assert isinstance(result, ToolCallFinishedEvent)
    assert result.outcome == "unknown"


async def _acquire_run(store: SqliteRuntimeStore, session: AgentSession) -> None:
    assert await store.acquire_run(
        session_id=session.session_id,
        owner="test-run",
        lease_seconds=60,
    )
    assert not hasattr(session, "run_owner")


async def _runtime(
    tmp_path: Path,
    *,
    provider: ModelProvider,
    tools: ToolRegistry,
    max_operations_per_run: int = 32,
    run_lease_seconds: int = 3600,
    interceptors: Sequence[Interceptor] = (),
) -> AgentRuntime:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = AgentRuntime(
        store=store,
        operation_handler=build_operation_handler(
            provider=provider,
            tools=tools,
            tool_executions=store,
        ),
        default_session_config=AgentSessionConfig(max_operations_per_run=max_operations_per_run),
        run_lease_seconds=run_lease_seconds,
        tool_call_interceptors=interceptors,
    )
    await runtime.initialize()
    return runtime


def _session() -> AgentSession:
    return AgentSession.from_history(
        (
            SessionStartedEvent(
                session_id="session-1", config=AgentSessionConfig(max_operations_per_run=32)
            ),
        )
    )
