import asyncio
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from test_event_runtime import KEY, Provider
from test_reply_atomicity import advance_store_clock
from tool_arguments import EmptyArguments

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime, create_runtime_for_profile
from dura_agent.core.approval import ApprovalResponse
from dura_agent.core.events import (
    ApprovalExpiredEvent,
    ApprovalRequestedEvent,
    ApprovalResolvedEvent,
    OperationCompletedEvent,
    OperationStartedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
)
from dura_agent.core.execution import LifecycleObserver
from dura_agent.core.model import ModelRequest, ModelResponse, ToolModelMessage
from dura_agent.core.profile import AgentProfile, ExtensionSpec
from dura_agent.core.session.models import RunState
from dura_agent.core.tools import BoundTool, ToolDefinition, ToolExecutionError
from dura_agent.core.tools.contracts import ToolCall, ToolDispatch
from dura_agent.extensions import Extension
from dura_agent.extensions.builtin import default_extension_registry
from dura_agent.extensions.builtin.hitl import (
    ApprovalConfig,
    AskUserTool,
    HitlConfig,
    InputConfig,
    hitl_extension,
)
from dura_agent.extensions.builtin.hitl.tool import AskUserArguments
from dura_agent.extensions.contracts import CallContributions


def question() -> ModelResponse:
    return ModelResponse(
        content="",
        tool_calls=(
            ToolCall(
                tool_call_id="question",
                name="ask_user",
                arguments={
                    "prompt": "Select a region",
                    "input_schema": {
                        "type": "object",
                        "properties": {"region": {"enum": ["east", "west"]}},
                        "required": ["region"],
                        "additionalProperties": False,
                    },
                },
            ),
        ),
    )


def assemble(store, provider, config, *, declarative=False):
    if declarative:
        return create_runtime_for_profile(
            store=store,
            tool_executions=store,
            provider=provider,
            profile=AgentProfile(
                name="assistant",
                relative_path="assistant.agent.md",
                system_prompt="Help",
                extensions=(
                    ExtensionSpec(id="hitl", version="1", config=config.model_dump(mode="json")),
                ),
            ),
        )
    return create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(hitl_extension(config),),
    )


async def pending(runtime):
    session = await runtime.restore(**KEY)
    assert session.active_operation is not None
    assert session.active_operation.waiting is not None
    return session.active_operation.waiting


@pytest.mark.parametrize("declarative", [False, True])
@pytest.mark.parametrize("approval", [False, True])
async def test_input_tool_resumes_as_tool_result_after_restart(
    tmp_path: Path, declarative: bool, approval: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    invocations = []
    invoke = AskUserTool.prepare

    async def counted(self, arguments):
        invocations.append(arguments)
        return await invoke(self, arguments)

    monkeypatch.setattr(AskUserTool, "prepare", counted)
    config = HitlConfig(
        approval=ApprovalConfig(approval_tools=["ask_user"], allowed_actors=["operator"])
        if approval
        else None,
        input=InputConfig(allowed_actors=["operator"]),
    )
    database = tmp_path / "runtime.db"
    provider = Provider(question())
    runtime = assemble(SqliteRuntimeStore(database), provider, config, declarative=declarative)
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Help")
    assert (await runtime.run(**KEY)).state == RunState.WAITING
    assert len(provider.requests) == 1
    if approval:
        request = await pending(runtime)
        assert isinstance(request, ApprovalRequestedEvent)
        assert request.interceptor_id == "hitl.approval"
        assert invocations == []
        runtime = assemble(
            SqliteRuntimeStore(database), Provider(), config, declarative=declarative
        )
        await runtime.submit_approval(
            **KEY,
            response=ApprovalResponse(
                request_id=request.request.request_id, actor_id="operator", approved=True
            ),
        )
        assert (await runtime.run(**KEY)).state == RunState.WAITING

    request = await pending(runtime)
    assert isinstance(request, ToolCallDispatchedEvent)
    assert request.tool_name == "ask_user"
    assert invocations == [AskUserArguments.model_validate(question().tool_calls[0].arguments)]
    assert await runtime.run_ready() == []
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT count(*) FROM tool_executions").fetchone() == (0,)

    provider = Provider(ModelResponse(content="Done"))
    runtime = assemble(SqliteRuntimeStore(database), provider, config, declarative=declarative)
    for actor, value, message in (
        ("stranger", {"region": "east"}, "actor"),
        ("operator", {}, "schema"),
        ("operator", {"region": "north"}, "schema"),
    ):
        with pytest.raises(ValueError, match=message):
            await runtime.submit_tool_result(
                **KEY,
                request_id=request.request.request_id,
                actor_id=actor,
                result=value,
                tool_call_id=request.tool_call_id,
            )
    response = dict(
        request_id=request.request.request_id,
        actor_id="operator",
        result={"region": "east"},
        tool_call_id=request.tool_call_id,
    )
    assert (await runtime.submit_tool_result(**KEY, **response)).created
    assert not (await runtime.submit_tool_result(**KEY, **response)).created
    assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    assert len(invocations) == 1
    assert not (await runtime.submit_tool_result(**KEY, **response)).created
    messages = provider.requests[0]
    assert [message.role for message in messages] == (
        ["system", "user", "assistant", "tool"] if declarative else ["user", "assistant", "tool"]
    )
    assert isinstance(messages[-1], ToolModelMessage)
    assert messages[-1].result == {"region": "east"}
    history = await runtime.history(**KEY)
    assert sum(isinstance(item.event, ToolCallDispatchedEvent) for item in history) == 1
    assert sum(isinstance(item.event, ApprovalRequestedEvent) for item in history) == approval
    assert sum(isinstance(item.event, ApprovalResolvedEvent) for item in history) == approval
    results = [item.event for item in history if isinstance(item.event, ToolCallFinishedEvent)]
    assert len(results) == 1 and results[0].tool_call_id == "question"
    session = await runtime.restore(**KEY)
    assert session.operations["question"].operation.arguments == question().tool_calls[0].arguments


@pytest.mark.parametrize("deny", [True, False])
async def test_rejected_approval_never_requests_user_input(tmp_path: Path, deny: bool) -> None:
    config = HitlConfig(
        approval=ApprovalConfig(
            denied_tools=["ask_user"] if deny else [],
            approval_tools=["ask_user"],
            allowed_actors=["operator"],
        ),
        input=InputConfig(),
    )
    runtime = assemble(
        SqliteRuntimeStore(tmp_path / "runtime.db"),
        Provider(question(), ModelResponse(content="Rejected")),
        config,
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Help")
    result = await runtime.run(**KEY)
    if not deny:
        assert result.state == RunState.WAITING
        request = await pending(runtime)
        await runtime.submit_approval(
            **KEY,
            response=ApprovalResponse(
                request_id=request.request.request_id, actor_id="operator", approved=False
            ),
        )
        result = await runtime.run(**KEY)
    assert result.state == RunState.COMPLETED
    history = await runtime.history(**KEY)
    assert not any(isinstance(item.event, ToolCallDispatchedEvent) for item in history)
    assert (
        next(
            item.event for item in history if isinstance(item.event, ToolCallFinishedEvent)
        ).outcome
        == "failed"
    )


@pytest.mark.parametrize("accepted", [False, True])
async def test_input_tool_expiry_uses_atomic_reply_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, accepted: bool
) -> None:
    config = HitlConfig(input=InputConfig(timeout_seconds=60))
    database = tmp_path / "runtime.db"
    runtime = assemble(SqliteRuntimeStore(database), Provider(question()), config)
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Help")
    assert (await runtime.run(**KEY)).state == RunState.WAITING
    request = await pending(runtime)
    response = dict(
        request_id=request.request.request_id,
        actor_id="operator",
        result={"region": "east"},
        tool_call_id=request.tool_call_id,
    )
    if accepted:
        await runtime.submit_tool_result(**KEY, **response)
    assert request.request.expires_at is not None
    advance_store_clock(monkeypatch, request.request.expires_at + timedelta(seconds=1))
    runtime = assemble(
        SqliteRuntimeStore(database), Provider(ModelResponse(content="Done")), config
    )
    assert (await runtime.run_ready())[0].outcome.state == RunState.COMPLETED
    history = await runtime.history(**KEY)
    assert not any(isinstance(item.event, ApprovalExpiredEvent) for item in history)
    result = next(item.event for item in history if isinstance(item.event, ToolCallFinishedEvent))
    assert result.outcome == ("succeeded" if accepted else "failed")
    if accepted:
        assert not (await runtime.submit_tool_result(**KEY, **response)).created
    else:
        assert result.result == "tool call expired"
        with pytest.raises(ValueError, match="no longer pending"):
            await runtime.submit_tool_result(**KEY, **response)


@pytest.mark.parametrize("phase", ["before_request", "after_request", "after_result"])
async def test_input_tool_recovers_across_persistence_interruption(
    tmp_path: Path, phase: str
) -> None:
    class InterruptedStore(SqliteRuntimeStore):
        interrupted = False

        async def append(self, **kwargs):
            events = kwargs["events"]
            trigger = any(
                isinstance(event, ToolCallDispatchedEvent)
                if phase != "after_result"
                else isinstance(event, OperationCompletedEvent) and event.operation_id == "question"
                for event in events
            )
            if trigger and not self.interrupted:
                self.interrupted = True
                if phase == "after_request":
                    await super().append(**kwargs)
                raise asyncio.CancelledError()
            return await super().append(**kwargs)

    database = tmp_path / "runtime.db"
    config = HitlConfig(input=InputConfig())
    runtime = assemble(InterruptedStore(database), Provider(question()), config)
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Help")
    if phase == "after_result":
        assert (await runtime.run(**KEY)).state == RunState.WAITING
        request = await pending(runtime)
        await runtime.submit_tool_result(
            **KEY,
            request_id=request.request.request_id,
            actor_id="operator",
            result={"region": "east"},
            tool_call_id=request.tool_call_id,
        )
    with pytest.raises(asyncio.CancelledError):
        await runtime.run(**KEY)
    provider = Provider(ModelResponse(content="Done"))
    runtime = assemble(SqliteRuntimeStore(database), provider, config)
    if phase != "after_result":
        assert (await runtime.run(**KEY)).state == RunState.WAITING
        request = await pending(runtime)
        await runtime.submit_tool_result(
            **KEY,
            request_id=request.request.request_id,
            actor_id="operator",
            result={"region": "east"},
            tool_call_id=request.tool_call_id,
        )
    assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    events = [item.event for item in await runtime.history(**KEY)]
    assert sum(isinstance(event, ToolCallDispatchedEvent) for event in events) == 1
    assert sum(isinstance(event, ToolCallFinishedEvent) for event in events) == 1
    if phase == "after_result":
        assert (
            sum(
                isinstance(event, OperationStartedEvent) and event.operation_id == "question"
                for event in events
            )
            == 1
        )
    assert not any(
        isinstance(event, OperationCompletedEvent) and event.outcome == "unknown"
        for event in events
    )


@pytest.mark.parametrize(
    "replacement", [InputConfig(allowed_actors=["other"]), InputConfig(timeout_seconds=5)]
)
async def test_input_policy_changes_reject_session_restore(tmp_path: Path, replacement) -> None:
    database = tmp_path / "runtime.db"
    runtime = assemble(
        SqliteRuntimeStore(database), Provider(question()), HitlConfig(input=InputConfig())
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Help")
    await runtime.run(**KEY)
    changed = assemble(SqliteRuntimeStore(database), Provider(), HitlConfig(input=replacement))
    with pytest.raises(ValueError, match="execution binding"):
        await changed.restore(**KEY)


def test_hitl_owns_approval_and_input_tool_factory() -> None:
    registry = default_extension_registry()
    extension = registry.resolve(ExtensionSpec(id="hitl", version="1", config={"input": {}}))
    assert extension.id == "hitl"
    assert extension.tool_call.interceptors == ()
    assert isinstance(extension.tools[0], BoundTool)
    assert extension.tools[0].definition.input_schema == AskUserArguments.model_json_schema()
    for removed in ("human_input", "permissions"):
        with pytest.raises(LookupError, match="unregistered"):
            registry.resolve(ExtensionSpec(id=removed, version="1"))
    with pytest.raises(ValueError, match="requires"):
        HitlConfig()


@pytest.mark.parametrize(
    "config",
    [
        {"operation_names": ["model"]},
        {"prompt": "Reply"},
        {"input_schema": {}},
        {"allowed_actors": [""]},
        {"allowed_actors": [1]},
        {"timeout_seconds": 0},
        {"timeout_seconds": True},
        {"unexpected": True},
    ],
)
def test_hitl_factory_rejects_invalid_configuration(config) -> None:
    with pytest.raises(ValueError):
        default_extension_registry().resolve(
            ExtensionSpec(id="hitl", version="1", config={"input": config})
        )


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"prompt": ""},
        {"prompt": " "},
        {"prompt": 3},
        {"prompt": "Reply", "input_schema": {"type": "not-a-type"}},
        {"prompt": "Reply", "allowed_actors": ["attacker"]},
        {"prompt": "Reply", "timeout_seconds": 0},
    ],
)
async def test_input_tool_reports_invalid_model_arguments(arguments) -> None:
    with pytest.raises(ToolExecutionError, match="invalid ask_user"):
        await hitl_extension(HitlConfig(input=InputConfig())).tools[0].prepare(arguments)


async def test_input_tool_defaults_and_configured_expiration() -> None:
    before = datetime.now(UTC)
    request = (
        await hitl_extension(HitlConfig(input=InputConfig(timeout_seconds=60)))
        .tools[0]
        .prepare({"prompt": "Reply"})
    )
    assert request.result_schema == {"type": "string"}
    assert request.arguments == {"prompt": "Reply", "input_schema": {"type": "string"}}
    assert request.allowed_actors == ()
    assert request.expires_at is not None and request.expires_at >= before + timedelta(seconds=60)


async def test_custom_input_tool_and_call_observers_share_the_generic_path(tmp_path: Path) -> None:
    observed = []
    invocations = []

    class CustomInputTool:
        arguments_type = EmptyArguments

        definition = ToolDefinition(
            name="collect_details",
            description="Collect details",
            input_schema=EmptyArguments.model_json_schema(),
        )

        async def prepare(self, arguments: EmptyArguments):
            invocations.append(arguments)
            return ToolDispatch(
                arguments={"prompt": "How many?"}, result_schema={"type": "integer"}
            )

    async def completed(context, result):
        observed.append(result)

    class Model(Provider):
        async def complete(self, request: ModelRequest):
            tools = request.tools
            assert [tool.name for tool in tools] == ["collect_details"]
            return await super().complete(request)

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    provider = Model(
        ModelResponse(
            content="",
            tool_calls=(ToolCall(tool_call_id="details", name="collect_details", arguments={}),),
        ),
        ModelResponse(content="Done"),
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(
            Extension(
                id="custom",
                version="1",
                tools=(
                    BoundTool(
                        definition=CustomInputTool.definition,
                        arguments_type=EmptyArguments,
                        prepare=CustomInputTool().prepare,
                    ),
                ),
                tool_call=CallContributions(observers=(LifecycleObserver(completed=completed),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Help")
    assert (await runtime.run(**KEY)).state == RunState.WAITING
    assert invocations == [EmptyArguments()]
    assert observed == []
    request = await pending(runtime)
    await runtime.submit_tool_result(
        **KEY,
        request_id=request.request.request_id,
        actor_id="operator",
        result=3,
        tool_call_id=request.tool_call_id,
    )
    assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    assert invocations == [EmptyArguments()]
    assert observed == []
    history = await runtime.history(**KEY)
    result = next(item.event for item in history if isinstance(item.event, ToolCallFinishedEvent))
    assert result.result == 3


async def test_invalid_input_tool_arguments_are_failed_results_not_blocked_waits(
    tmp_path: Path,
) -> None:
    provider = Provider(
        ModelResponse(
            content="",
            tool_calls=(ToolCall(tool_call_id="invalid", name="ask_user", arguments={}),),
        ),
        ModelResponse(content="Done"),
    )
    runtime = assemble(
        SqliteRuntimeStore(tmp_path / "runtime.db"), provider, HitlConfig(input=InputConfig())
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Help")
    assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    history = await runtime.history(**KEY)
    assert not any(isinstance(item.event, ApprovalRequestedEvent) for item in history)
    result = next(item.event for item in history if isinstance(item.event, ToolCallFinishedEvent))
    assert result.outcome == "failed"
    assert "invalid ask_user arguments" in result.result


async def test_client_results_cannot_cross_approval_and_tool_requests(tmp_path: Path) -> None:
    config = HitlConfig(
        approval=ApprovalConfig(approval_tools=["ask_user"], allowed_actors=["operator"]),
        input=InputConfig(),
    )
    runtime = assemble(SqliteRuntimeStore(tmp_path / "runtime.db"), Provider(question()), config)
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Help")
    await runtime.run(**KEY)
    approval = await pending(runtime)
    with pytest.raises(ValueError, match="result type"):
        await runtime.submit_tool_result(
            **KEY,
            tool_call_id="question",
            request_id=approval.request.request_id,
            actor_id="operator",
            result={"region": "east"},
        )
    await runtime.submit_approval(
        **KEY,
        response=ApprovalResponse(
            request_id=approval.request.request_id, actor_id="operator", approved=True
        ),
    )
    await runtime.run(**KEY)
    request = await pending(runtime)
    with pytest.raises(ValueError, match="result type"):
        await runtime.submit_approval(
            **KEY,
            response=ApprovalResponse(
                request_id=request.request.request_id, actor_id="operator", approved=True
            ),
        )
    with pytest.raises(ValueError, match="different tool call"):
        await runtime.submit_tool_result(
            **KEY,
            tool_call_id="another",
            request_id=request.request.request_id,
            actor_id="operator",
            result={"region": "east"},
        )
    await runtime.create_session(session_id="other")
    with pytest.raises(LookupError, match="unknown request"):
        await runtime.submit_tool_result(
            session_id="other",
            tool_call_id="question",
            request_id=request.request.request_id,
            actor_id="operator",
            result={"region": "east"},
        )


async def test_client_cannot_finish_a_regular_tool_call(tmp_path: Path) -> None:
    from test_event_runtime import requested_call

    runtime = assemble(
        SqliteRuntimeStore(tmp_path / "runtime.db"),
        Provider(requested_call("call")),
        HitlConfig(input=InputConfig()),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Help")
    with pytest.raises(LookupError, match="unknown request"):
        await runtime.submit_tool_result(
            **KEY,
            tool_call_id="call",
            request_id="invented",
            actor_id="operator",
            result="fake",
        )


async def test_tool_receipt_is_stamped_and_duplicate_results_are_exact(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = assemble(
        store, Provider(question(), ModelResponse(content="Done")), HitlConfig(input=InputConfig())
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Help")
    await runtime.run(**KEY)
    request = await pending(runtime)
    before = datetime.now(UTC)
    receipt = await store.enqueue(
        **KEY,
        event=ToolCallFinishedEvent(
            session_id="session",
            tool_call_id="question",
            outcome="succeeded",
            request_id=request.request.request_id,
            actor_id="operator",
            result={"region": "east"},
            operation_id="forged",
            causation_id="forged",
            correlation_id="forged",
            received_at=before - timedelta(days=1),
        ),
    )
    assert receipt.event.received_at >= before
    assert receipt.event.operation_id == request.operation_id
    assert receipt.event.causation_id == request.event_id
    assert receipt.event.correlation_id == request.correlation_id
    session = await runtime.restore(**KEY)
    for update in (
        {"request_id": "another"},
        {"operation_id": "another"},
        {"received_at": None},
        {"result": {"region": "invalid"}},
    ):
        with pytest.raises(ValueError):
            session.validate_events((receipt.event.model_copy(update=update),))
    await runtime.run(**KEY)
    for update in (
        {"result": {"region": "west"}},
        {"actor_id": "another"},
        {"tool_call_id": "another"},
    ):
        with pytest.raises(ValueError, match="different response"):
            await store.enqueue(**KEY, event=receipt.event.model_copy(update=update))
    assert not (await store.enqueue(**KEY, event=receipt.event)).created


@pytest.mark.parametrize("original,conflict", [(True, 1), (1, 1.0)])
async def test_tool_reply_deduplication_uses_exact_json(tmp_path, original, conflict) -> None:
    provider = Provider(
        ModelResponse(
            content="",
            tool_calls=(
                ToolCall(
                    tool_call_id="question",
                    name="ask_user",
                    arguments={"prompt": "Value?", "input_schema": {}},
                ),
            ),
        )
    )
    runtime = assemble(
        SqliteRuntimeStore(tmp_path / "runtime.db"), provider, HitlConfig(input=InputConfig())
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Help")
    await runtime.run(**KEY)
    request = await pending(runtime)
    submission = dict(
        tool_call_id="question", request_id=request.request.request_id, actor_id="operator"
    )
    receipts = await asyncio.gather(
        *(runtime.submit_tool_result(**KEY, **submission, result=original) for _ in range(2))
    )
    assert sum(receipt.created for receipt in receipts) == 1
    assert receipts[0].event == receipts[1].event
    with pytest.raises(ValueError, match="different response"):
        await runtime.submit_tool_result(**KEY, **submission, result=conflict)


async def test_tool_expiration_wins_against_delayed_client_submission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    enqueuing, resume = asyncio.Event(), asyncio.Event()

    class DelayedStore(SqliteRuntimeStore):
        async def enqueue(self, **kwargs):
            if isinstance(kwargs["event"], ToolCallFinishedEvent):
                enqueuing.set()
                await resume.wait()
            return await super().enqueue(**kwargs)

    store = DelayedStore(tmp_path / "runtime.db")
    runtime = assemble(
        store,
        Provider(question(), ModelResponse(content="Done")),
        HitlConfig(input=InputConfig(timeout_seconds=60)),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Help")
    await runtime.run(**KEY)
    request = await pending(runtime)
    submit = asyncio.create_task(
        runtime.submit_tool_result(
            **KEY,
            tool_call_id="question",
            request_id=request.request.request_id,
            actor_id="operator",
            result={"region": "east"},
        )
    )
    try:
        await asyncio.wait_for(enqueuing.wait(), 2)
        advance_store_clock(monkeypatch, request.request.expires_at + timedelta(seconds=1))
        assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    finally:
        resume.set()
    with pytest.raises(ValueError, match="no longer pending"):
        await submit
    assert await store.read_response(**KEY, request_id=request.request.request_id) is None
    results = [
        e.event for e in await runtime.history(**KEY) if isinstance(e.event, ToolCallFinishedEvent)
    ]
    assert len(results) == 1 and results[0].outcome == "failed"


@pytest.mark.parametrize("accepted", [False, True])
async def test_input_settlement_failure_preserves_committed_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    accepted: bool,
) -> None:
    class FailingSettlement:
        id, version, binding, phases = "settlement", "1", {}, ("after",)

        async def intercept(self, context):
            raise RuntimeError("settlement unavailable")

    calls = []
    invoke = AskUserTool.prepare

    async def counted(self, arguments):
        calls.append(arguments)
        return await invoke(self, arguments)

    monkeypatch.setattr(AskUserTool, "prepare", counted)
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    extensions = (
        hitl_extension(HitlConfig(input=InputConfig(timeout_seconds=60))),
        Extension(
            id="settlement",
            version="1",
            tool_call=CallContributions(interceptors=(FailingSettlement(),)),
        ),
    )

    def assemble(provider):
        return create_runtime(
            store=store, tool_executions=store, provider=provider, extensions=extensions
        )

    runtime = assemble(Provider(question()))
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Help")
    await runtime.run(**KEY)
    request = await pending(runtime)
    if accepted:
        await runtime.submit_tool_result(
            **KEY,
            tool_call_id="question",
            request_id=request.request.request_id,
            actor_id="operator",
            result={"region": "east"},
        )
    else:
        advance_store_clock(monkeypatch, request.request.expires_at + timedelta(seconds=1))
    with pytest.raises(RuntimeError, match="settlement unavailable"):
        await runtime.run(**KEY)
    runtime = assemble(Provider(ModelResponse(content="Done")))
    session = await runtime.restore(**KEY)
    assert session.active_operation.blocked
    saved = session.active_operation.tool_result
    assert saved.outcome == ("succeeded" if accepted else "failed")
    assert session.active_operation.completed.details == {"committed_result_id": saved.event_id}
    with pytest.raises(ValueError, match="cannot replace"):
        await runtime.resolve_operation(
            **KEY,
            operation_id="question",
            actor_id="operator",
            reason="Repair",
            outcome=saved.outcome,
            result="different",
        )
    await runtime.resolve_operation(
        **KEY,
        operation_id="question",
        actor_id="operator",
        reason="Settlement handled",
        outcome=saved.outcome,
        result=saved.result,
    )
    assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    assert len(calls) == 1
    results = [
        e.event for e in await runtime.history(**KEY) if isinstance(e.event, ToolCallFinishedEvent)
    ]
    assert results == [saved]
