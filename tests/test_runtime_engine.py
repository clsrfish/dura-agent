import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
from execution_helpers import consume_tool
from pydantic import JsonValue
from tool_arguments import AddArguments, EmptyArguments

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.core.events import (
    Event,
    OperationCompletedEvent,
    OperationRequestedEvent,
    ReasoningEvent,
    SessionStartedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    UserMessageEvent,
)
from dura_agent.core.execution import (
    Interceptor,
    LifecycleObserver,
    OperationHandler,
    RunContext,
    RunObserver,
)
from dura_agent.core.model import (
    ModelMessage,
    ModelProvider,
    ModelRequest,
    ModelResponse,
    ToolModelMessage,
    UserModelMessage,
)
from dura_agent.core.operations import Operation
from dura_agent.core.session import AgentSessionRecord
from dura_agent.core.session.models import (
    AgentSessionConfig,
    ExtensionBinding,
    RunOutcome,
    RunState,
    SessionBinding,
)
from dura_agent.core.session.state import AgentSession
from dura_agent.core.storage import EventEnvelope, RunLeaseLostError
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
    def __init__(self, responses: Sequence[ModelResponse]) -> None:
        self._responses = list(responses)
        self.requests: list[list[ModelMessage]] = []

    async def complete(self, request: ModelRequest) -> ModelResponse:
        messages = request.messages
        tools = request.tools
        del tools
        self.requests.append(list(messages))
        if not self._responses:
            raise AssertionError("unexpected model request")
        return self._responses.pop(0)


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
    empty = AgentSession(
        record=_session_record(),
    )
    with_message = AgentSession(
        record=_session_record(),
        history=[
            _record(
                0,
                SessionStartedEvent(
                    session_id="session-1", config=AgentSessionConfig(max_operations_per_run=32)
                ),
            ),
            _record(1, UserMessageEvent(session_id="session-1", content="hello")),
        ],
    )
    call = ToolCall(tool_call_id="call-1", name="test", arguments={})
    with_tool = AgentSession(
        record=_session_record(),
        history=[
            _record(
                0,
                SessionStartedEvent(
                    session_id="session-1", config=AgentSessionConfig(max_operations_per_run=32)
                ),
            ),
            _record(1, UserMessageEvent(session_id="session-1", content="hello")),
            _record(
                2,
                ReasoningEvent(session_id="session-1", content="", tool_calls=(call,)),
            ),
        ],
    )

    assert empty.next_operation() is None
    model = with_message.next_operation()
    assert model is not None and model.kind == "model"
    assert with_tool.next_operation() == Operation(
        operation_id=call.tool_call_id, kind="tool", name=call.name, arguments=call.arguments
    )


def test_next_operation_reuses_active_identity_and_detaches_input() -> None:
    call = ToolCall(tool_call_id="first", name="echo", arguments={"nested": {"text": "original"}})
    session = AgentSession(
        record=_session_record(),
        history=[
            _record(0, UserMessageEvent(session_id="session-1", content="Run")),
            _record(
                1,
                ReasoningEvent(session_id="session-1", content="", tool_calls=(call,)),
            ),
        ],
    )
    proposed = session.next_operation()
    assert proposed is not None
    nested = proposed.arguments["nested"]
    assert isinstance(nested, dict)
    nested["text"] = "changed"
    operation = session.next_operation()
    assert operation is not None and operation.arguments == {"nested": {"text": "original"}}
    session.apply(
        _record(
            2,
            OperationRequestedEvent(
                session_id="session-1",
                operation_id=operation.operation_id,
                operation=operation,
            ),
        )
    )
    restored = AgentSession(record=session.record, history=session.history)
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
            return ReasoningEvent(
                session_id="session-1",
                content="",
                tool_calls=()
                if any(
                    message.role == "assistant" for message in context.call.model_request.messages
                )
                else calls,
            )
        return ToolCallDispatchedEvent(
            session_id="session-1",
            tool_call_id=operation.operation_id,
            operation_id=operation.operation_id,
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
            actor_id="test",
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
    first = await runtime.run(**key)
    assert first.state == RunState.OPERATION_LIMIT and first.operations_completed == 2
    runtime = assemble()
    session = await runtime.restore(**key)
    next_operation = session.next_operation()
    assert next_operation is not None and next_operation.operation_id == "second"
    second = await runtime.run(**key)
    assert second.state == RunState.COMPLETED and second.operations_completed == 2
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
        record=_session_record(),
        history=[
            _record(
                0,
                SessionStartedEvent(
                    session_id="session-1", config=AgentSessionConfig(max_operations_per_run=32)
                ),
            ),
            _record(1, UserMessageEvent(session_id="session-1", content="hello")),
            _record(
                2,
                ReasoningEvent(session_id="session-1", content="", tool_calls=(call,)),
            ),
        ],
    )

    with pytest.raises(ValueError, match="duplicate tool_call_id"):
        session.validate_events(
            (ReasoningEvent(session_id="session-1", content="", tool_calls=(call,)),)
        )


async def test_runtime_orchestrates_direct_answer(tmp_path: Path) -> None:
    provider = StubProvider([ModelResponse(content="Hello.")])
    runtime = await _runtime(tmp_path, provider=provider, tools=ToolRegistry())
    await runtime.submit_message(
        session_id="session-1",
        content="Hi",
    )

    completed = await runtime.run(session_id="session-1")
    duplicate = await runtime.run(session_id="session-1")

    assert completed.state == RunState.COMPLETED
    assert completed.operations_completed == 1
    assert duplicate.state == RunState.IDLE
    assert duplicate.operations_completed == 0
    assert provider.requests == [[UserModelMessage(content="Hi")]]


async def test_run_pipeline_observes_only_an_acquired_run(tmp_path: Path) -> None:
    trace: list[str] = []
    store = SqliteRuntimeStore(tmp_path / "runtime.db")

    async def started(context: RunContext) -> None:
        trace.append(f"started:{context.session_id}")
        acquired = await store.acquire_run(
            session_id=context.session_id,
            owner="competing-run",
            lease_seconds=60,
        )
        assert not acquired

    async def completed(context: RunContext, outcome: RunOutcome) -> None:
        del context
        trace.append(f"completed:{outcome.state}")

    observer: RunObserver = LifecycleObserver(
        started=started,
        completed=completed,
    )
    runtime = AgentRuntime(
        store=store,
        operation_handler=build_operation_handler(
            provider=StubProvider([ModelResponse(content="done")]),
            tools=ToolRegistry(),
            tool_executions=store,
        ),
        run_observers=(observer,),
    )
    await runtime.initialize()
    await runtime.submit_message(
        session_id="session-1",
        content="hello",
    )

    outcome = await runtime.run(session_id="session-1")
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

    assert outcome.state == RunState.COMPLETED
    assert acquired_after
    assert trace == [
        "started:session-1",
        "completed:completed",
    ]


async def test_heartbeat_failure_releases_run_lease(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    trace: list[str] = []
    store = FailingHeartbeatStore(tmp_path / "runtime.db")

    class BlockingProvider(ModelProvider):
        async def complete(self, request: ModelRequest) -> ModelResponse:
            messages = request.messages
            tools = request.tools
            del messages, tools
            await store.renew_attempted.wait()
            return ModelResponse(content="done")

    async def completed(context: RunContext, outcome: RunOutcome) -> None:
        del context, outcome
        trace.append("completed")

    async def failed(context: RunContext, error: Exception) -> None:
        del context
        trace.append(type(error).__name__)

    observer: RunObserver = LifecycleObserver(
        completed=completed,
        failed=failed,
    )
    runtime = AgentRuntime(
        store=store,
        operation_handler=build_operation_handler(
            provider=BlockingProvider(),
            tools=ToolRegistry(),
            tool_executions=store,
        ),
        run_observers=(observer,),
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
            provider=StubProvider([ModelResponse(content="unused")]),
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
        async def complete(self, request: ModelRequest) -> ModelResponse:
            messages = request.messages
            tools = request.tools
            del messages, tools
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
            ModelResponse(content="", tool_calls=(call,)),
            ModelResponse(content="The answer is 5."),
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

    result = await runtime.run(session_id="session-1")
    history = await runtime.history(session_id="session-1")

    assert result.state == RunState.COMPLETED
    assert result.operations_completed == 3
    assert invocations == 1
    assert isinstance(provider.requests[1][-1], ToolModelMessage)
    assert [record.event.event_type for record in history] == [
        "session_started",
        "user_message",
        "operation_requested",
        "operation_started",
        "reasoning",
        "operation_completed",
        "operation_requested",
        "operation_started",
        "tool_call_dispatched",
        "tool_call_finished",
        "operation_completed",
        "operation_requested",
        "operation_started",
        "reasoning",
        "operation_completed",
    ]


async def test_run_stops_only_at_action_boundary(tmp_path: Path) -> None:
    call = ToolCall(tool_call_id="tool-call-1", name="test", arguments={})
    provider = StubProvider([ModelResponse(content="", tool_calls=(call,))])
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

    outcome = await runtime.run(session_id="session-1")
    session = await runtime.restore(session_id="session-1")

    assert outcome.state == RunState.OPERATION_LIMIT
    assert outcome.operations_completed == 1
    operation = session.next_operation()
    assert operation is not None and operation.kind == "tool"


async def test_session_max_operations_overrides_runtime_default(tmp_path: Path) -> None:
    call = ToolCall(tool_call_id="tool-call-1", name="test", arguments={})
    provider = StubProvider([ModelResponse(content="", tool_calls=(call,))])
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

    outcome = await runtime.run(session_id="session-1")
    assert outcome.state == RunState.OPERATION_LIMIT
    assert outcome.operations_completed == 1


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
    provider = StubProvider([ModelResponse(content="", tool_calls=(call,))])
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
    assert isinstance(history[-2].event, ToolCallFinishedEvent)
    assert isinstance(history[-1].event, OperationCompletedEvent)


async def test_known_tool_failure_is_persisted_as_failed(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    await store.initialize()
    session = _session()
    await store.create_session(
        event=SessionStartedEvent(
            session_id=session.session_id, config=session.record.config, metadata={}
        )
    )
    await _acquire_run(store, session)

    def fail(arguments: EmptyArguments) -> JsonValue:
        del arguments
        raise ToolExecutionError("tool rejected the request")

    result = await consume_tool(
        Operation(
            kind="tool",
            operation_id="tool-call-1",
            name="fail",
            arguments={},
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
            Operation(kind="tool", operation_id="call", name="echo", arguments={"text": "hello"}),
            session_id=_session().session_id,
            owner="",
            tools=ToolRegistry(built_in_tools(enabled=("echo",))),
            tool_executions=store,
        )
    assert not (tmp_path / "uninitialized.db").exists()


async def test_tool_execution_rejects_model_operations_before_backend_access(
    tmp_path: Path,
) -> None:
    database = tmp_path / "uninitialized.db"
    with pytest.raises(ValueError, match="requires a tool operation"):
        await consume_tool(
            Operation(kind="model", name="echo", arguments={"text": "hello"}),
            session_id=_session().session_id,
            owner="test-run",
            tools=ToolRegistry(built_in_tools(enabled=("echo",))),
            tool_executions=SqliteRuntimeStore(database),
        )
    assert not database.exists()


async def test_tool_budget_counts_durable_results_and_resets_between_runs(tmp_path: Path) -> None:
    provider = StubProvider(
        [
            ModelResponse(
                content="",
                tool_calls=(
                    ToolCall(tool_call_id="first", name="echo", arguments={"text": "one"}),
                    ToolCall(tool_call_id="second", name="echo", arguments={"text": "two"}),
                ),
            ),
            ModelResponse(content="done"),
            ModelResponse(
                content="",
                tool_calls=(
                    ToolCall(tool_call_id="third", name="echo", arguments={"text": "three"}),
                ),
            ),
            ModelResponse(content="done again"),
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
        outcome = await runtime.run(session_id="session-1")
        assert outcome.state == RunState.COMPLETED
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
                ModelResponse(
                    content="",
                    tool_calls=(
                        ToolCall(tool_call_id="blocked", name="blocked", arguments={}),
                        ToolCall(tool_call_id="allowed", name="echo", arguments={"text": "ok"}),
                    ),
                ),
                ModelResponse(content="done"),
            ]
        ),
        tools=ToolRegistry(built_in_tools(enabled=("echo",))),
        interceptors=(ApprovalInterceptor(config=ApprovalConfig(denied_tools=("blocked",))),),
    )
    await runtime.submit_message(session_id="session-1", content="run")
    outcome = await runtime.run(session_id="session-1")
    assert outcome.state == RunState.COMPLETED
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
    assert await runtime.run_ready() == []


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
    assert await changed.run_ready() == []
    restored = await original.restore(session_id="session-1")
    assert restored.record.binding.extensions == (
        ExtensionBinding(id="retry", version="1", points=("model_call",)),
    )


async def test_builtin_argument_error_is_persisted_as_failed(
    tmp_path: Path,
) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    await store.initialize()
    session = _session()
    await store.create_session(
        event=SessionStartedEvent(
            session_id=session.session_id, config=session.record.config, metadata={}
        )
    )
    await _acquire_run(store, session)

    result = await consume_tool(
        Operation(
            kind="tool",
            operation_id="tool-call-1",
            name="echo",
            arguments={},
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
            ModelResponse(content="", tool_calls=(call,)),
            ModelResponse(content="done"),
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
    concurrent = await runtime.run(session_id="session-1")
    allow_tool_to_finish.set()
    completed = await first_run

    assert concurrent.state == RunState.BUSY
    assert completed.state == RunState.COMPLETED


async def test_execution_recovers_uncertain_tool_without_runtime(
    tmp_path: Path,
) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    await store.initialize()
    call = Operation(operation_id="tool-call-1", kind="tool", name="side_effect", arguments={})
    session = _session()
    await store.create_session(
        event=SessionStartedEvent(
            session_id=session.session_id, config=session.record.config, metadata={}
        )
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


def _record(index: int, event: Event) -> EventEnvelope:
    return EventEnvelope(
        event_index=index,
        recorded_at=datetime.now(UTC),
        event=event,
    )


def _session_record() -> AgentSessionRecord:
    now = datetime.now(UTC)
    return AgentSessionRecord(
        session_id="session-1",
        created_at=now,
        updated_at=now,
        config=AgentSessionConfig(max_operations_per_run=32),
    )


def _session() -> AgentSession:
    return AgentSession(record=_session_record())
