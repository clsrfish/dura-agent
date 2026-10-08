import asyncio
import sqlite3
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import JsonValue

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.adapters.sqlite.schema import SCHEMA_SQL
from dura_agent.composition import create_runtime, create_runtime_for_profile
from dura_agent.core.events import (
    Event,
    InputReceivedEvent,
    InputRequestedEvent,
    OperationCompletedEvent,
    OperationRequestedEvent,
    ToolCall,
    ToolCallFinishedEvent,
)
from dura_agent.core.hooks.call import CallContext
from dura_agent.core.hooks.event_commit import EventCommitExtensionPoint
from dura_agent.core.hooks.tool_call import ToolCallExtensionPoint, ToolCallHandler
from dura_agent.core.interaction import InputRequest, InputResponse, validate_response
from dura_agent.core.interception import Continue, InterceptorContext, Suspend
from dura_agent.core.messages import ModelMessage
from dura_agent.core.operations import Operation
from dura_agent.core.ports.model import ModelResponse
from dura_agent.core.ports.runtime import RunLeaseLostError
from dura_agent.core.runs import RunState
from dura_agent.core.session import AgentSessionConfig, EventEnvelope
from dura_agent.core.tools import ToolDefinition
from dura_agent.core.tools.function import FunctionTool
from dura_agent.extensions.builtin.hitl import HitlConfig, InputConfig, hitl_extension
from dura_agent.extensions.contracts import Extension
from dura_agent.profiles import AgentProfile

KEY = {"session_id": "session", "agent_id": "agent"}


class Provider:
    def __init__(self, *responses: ModelResponse) -> None:
        self.responses = iter(responses)
        self.requests: list[Sequence[ModelMessage]] = []

    async def complete(
        self, messages: Sequence[ModelMessage], tools: Sequence[ToolDefinition]
    ) -> ModelResponse:
        self.requests.append(messages)
        return next(self.responses)


class Approval:
    id = "approval"
    version = "1"

    @property
    def binding(self) -> dict[str, JsonValue]:
        return {"actors": ["alice"]}

    async def intercept(self, context: InterceptorContext) -> Continue | Suspend:
        if context.operation.kind != "tool":
            return Continue()
        if context.response is not None:
            assert context.request is not None
            validate_response(context.request, context.response)
            return Continue()
        return Suspend(
            request=InputRequest(
                kind="approval",
                prompt="Approve this tool?",
                input_schema={"type": "boolean"},
                allowed_actors=["alice"],
            )
        )


def requested_call(*ids: str) -> ModelResponse:
    return ModelResponse(
        content="",
        tool_calls=tuple(ToolCall(tool_call_id=id, name="effect", arguments={}) for id in ids),
    )


def effect_tool(calls: list[str]) -> FunctionTool:
    def effect(arguments: dict[str, JsonValue]) -> JsonValue:
        calls.append("effect")
        return {"done": True}

    return FunctionTool(
        ToolDefinition(name="effect", description="An effect.", input_schema={"type": "object"}),
        effect,
    )


async def test_approval_restart_duplicate_reply_and_causal_history(tmp_path: Path) -> None:
    database = tmp_path / "runtime.db"
    first_store = SqliteRuntimeStore(database)
    calls: list[str] = []
    runtime = create_runtime(
        repository=first_store,
        provider=Provider(requested_call("call")),
        tool_executions=first_store,
        extensions=(
            Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),
            Extension(
                id="approval",
                version="1",
                tool_call=ToolCallExtensionPoint(interceptors=(Approval(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Do work")
    outcome = await runtime.run(**KEY)
    assert outcome.state == RunState.WAITING
    assert calls == []
    assert await first_store.ready_sessions() == []
    history = await runtime.history(**KEY)
    request = next(item.event for item in history if isinstance(item.event, InputRequestedEvent))
    assert request.operation_id == "call"

    # A fresh adapter/runtime recovers without retaining the original coroutine.
    store = SqliteRuntimeStore(database)
    observed: list[EventEnvelope] = []

    async def observe(envelope: EventEnvelope) -> None:
        observed.append(envelope)

    resumed = create_runtime(
        repository=store,
        provider=Provider(ModelResponse(content="Done")),
        tool_executions=store,
        extensions=(
            Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),
            Extension(
                id="approval",
                version="1",
                event_commit=EventCommitExtensionPoint(observers=(observe,)),
                tool_call=ToolCallExtensionPoint(interceptors=(Approval(),)),
            ),
        ),
    )
    await resumed.initialize()
    await resumed.restore(**KEY)
    assert observed == []
    with pytest.raises(ValueError):
        await resumed.submit_response(
            **KEY,
            response=InputResponse(
                request_id=request.request.request_id, actor_id="mallory", value=True
            ),
        )
    reply = InputResponse(request_id=request.request.request_id, actor_id="alice", value=True)
    submitted = await resumed.submit_response(**KEY, response=reply)
    duplicate = await resumed.submit_response(**KEY, response=reply)
    assert submitted.created and not duplicate.created
    assert await store.ready_sessions() == [("session", "agent")]
    outcomes = await resumed.run_ready()
    assert [item.outcome.state for item in outcomes] == [RunState.COMPLETED]
    assert calls == ["effect"]
    assert not (await resumed.submit_response(**KEY, response=reply)).created
    assert (await resumed.run(**KEY)).state == RunState.IDLE
    history = await resumed.history(**KEY)
    assert sum(isinstance(item.event, InputRequestedEvent) for item in history) == 1
    assert sum(isinstance(item.event, InputReceivedEvent) for item in history) == 1
    event_ids = {item.event.event_id for item in history}
    for item in history:
        if item.event.causation_id is not None:
            assert item.event.causation_id in event_ids
    assert all(
        item.event.event_id not in {h.event.event_id for h in observed} for item in history[:3]
    )


async def test_result_ledger_recovers_after_event_append_interruption(tmp_path: Path) -> None:
    class InterruptedStore(SqliteRuntimeStore):
        interrupted = False

        async def append(
            self,
            *,
            session_id: str,
            agent_id: str,
            owner: str,
            lease_seconds: int,
            expected_next_index: int,
            events: Sequence[Event],
        ) -> list[EventEnvelope]:
            if not self.interrupted and any(isinstance(e, ToolCallFinishedEvent) for e in events):
                self.interrupted = True
                raise asyncio.CancelledError()
            return await super().append(
                session_id=session_id,
                agent_id=agent_id,
                owner=owner,
                lease_seconds=lease_seconds,
                expected_next_index=expected_next_index,
                events=events,
            )

    database = tmp_path / "runtime.db"
    store = InterruptedStore(database)
    calls: list[str] = []
    runtime = create_runtime(
        repository=store,
        tool_executions=store,
        provider=Provider(requested_call("call")),
        extensions=(Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    with pytest.raises(asyncio.CancelledError):
        await runtime.run(**KEY)
    restarted_store = SqliteRuntimeStore(database)
    restarted = create_runtime(
        repository=restarted_store,
        tool_executions=restarted_store,
        provider=Provider(ModelResponse(content="Done")),
        extensions=(Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),),
    )
    assert (await restarted.run(**KEY)).state == RunState.COMPLETED
    assert calls == ["effect"]


async def test_uncertain_tool_blocks_until_explicit_reconciliation(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    calls: list[str] = []
    runtime = create_runtime(
        repository=store,
        tool_executions=store,
        provider=Provider(requested_call("call"), ModelResponse(content="Done")),
        extensions=(Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    assert await store.acquire_run(**KEY, owner="interrupted", lease_seconds=60)
    await store.claim_tool_call(
        **KEY,
        owner="interrupted",
        operation=Operation(kind="tool", operation_id="call", name="effect", arguments={}),
    )
    await store.release_run(**KEY, owner="interrupted")
    assert (await runtime.run(**KEY)).state == RunState.BLOCKED
    assert calls == []
    assert await runtime.run_ready() == []
    await runtime.resolve_operation(
        **KEY,
        operation_id="call",
        actor_id="operator",
        reason="Confirmed in external system",
        outcome="succeeded",
        result={"done": True},
    )
    assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    assert calls == []


async def test_truncated_model_is_not_completed(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        repository=store,
        tool_executions=store,
        provider=Provider(ModelResponse(content="unfinished", stop_reason="max_tokens")),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    assert (await runtime.run(**KEY)).state == RunState.BLOCKED
    history = await runtime.history(**KEY)
    completion = history[-1].event
    assert isinstance(completion, OperationCompletedEvent)
    assert completion.error == "model response truncated: max_tokens"


async def test_truncated_tool_arguments_never_become_executable(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    calls: list[str] = []
    runtime = create_runtime(
        repository=store,
        tool_executions=store,
        extensions=(Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),),
        provider=Provider(
            requested_call("partial").model_copy(update={"stop_reason": "max_tokens"})
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    assert (await runtime.run(**KEY)).state == RunState.BLOCKED
    session = await runtime.restore(**KEY)
    active = session.active_operation
    assert active is not None
    assert session.pending_tool_calls() == ()
    assert active.completed is not None and active.completed.details is not None
    await runtime.resolve_operation(
        **KEY,
        operation_id=active.operation.operation_id,
        actor_id="operator",
        reason="Use corrected final answer instead of incomplete tool call",
        outcome="succeeded",
        result="Corrected final answer",
    )
    assert (await runtime.run(**KEY)).state == RunState.IDLE
    assert calls == []


async def test_lease_loss_does_not_dispatch_next_tool(tmp_path: Path) -> None:
    class LostStore(SqliteRuntimeStore):
        async def renew_run(
            self, *, session_id: str, agent_id: str, owner: str, lease_seconds: int
        ) -> bool:
            return False

    calls: list[str] = []
    cancelled = asyncio.Event()

    async def effect(arguments: dict[str, JsonValue]) -> JsonValue:
        calls.append("started")
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
        return None

    store = LostStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        repository=store,
        tool_executions=store,
        provider=Provider(requested_call("one", "two")),
        extensions=(
            Extension(
                id="test_tools",
                version="1",
                tools=(
                    FunctionTool(
                        ToolDefinition(name="effect", description="Effect", input_schema={}), effect
                    ),
                ),
            ),
        ),
        run_lease_seconds=1,
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    with pytest.raises(RunLeaseLostError):
        await runtime.run(**KEY)
    assert cancelled.is_set()
    assert calls == ["started"]
    history = await runtime.history(**KEY)
    assert not any(
        isinstance(item.event, OperationRequestedEvent) and item.event.operation_id == "two"
        for item in history
    )


async def test_telemetry_failure_cannot_undo_committed_history(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def broken_observer(envelope: EventEnvelope) -> None:
        raise RuntimeError("export unavailable")

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        repository=store,
        tool_executions=store,
        provider=Provider(ModelResponse(content="Done")),
        extensions=(
            Extension(
                id="broken",
                version="1",
                event_commit=EventCommitExtensionPoint(observers=(broken_observer,)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    assert "event observer failed" in caplog.text
    assert (await runtime.restore(**KEY)).next_operation() is None


async def test_input_response_deduplication_is_transactional(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        repository=store,
        tool_executions=store,
        provider=Provider(requested_call("call")),
        extensions=(
            Extension(
                id="approval",
                version="1",
                tool_call=ToolCallExtensionPoint(interceptors=(Approval(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    assert (await runtime.run(**KEY)).state == RunState.WAITING
    session = await runtime.restore(**KEY)
    active = session.active_operation
    assert active is not None and active.waiting is not None
    reply = InputResponse(
        request_id=active.waiting.request.request_id, actor_id="alice", value=True
    )
    results = await asyncio.gather(
        *(runtime.submit_response(**KEY, response=reply) for _ in range(8))
    )
    assert sum(result.created for result in results) == 1
    assert len({result.event.event_id for result in results}) == 1
    with pytest.raises(ValueError, match="different response"):
        await runtime.submit_response(**KEY, response=reply.model_copy(update={"value": False}))


async def test_tool_claim_is_fenced_and_current_schema_reopens(tmp_path: Path) -> None:
    database = tmp_path / "runtime.db"
    store = SqliteRuntimeStore(database)
    await store.initialize()
    await store.initialize()
    runtime = create_runtime(
        repository=store,
        tool_executions=store,
        provider=Provider(),
    )
    await runtime.create_session(**KEY)
    assert await store.acquire_run(**KEY, owner="current", lease_seconds=60)
    with pytest.raises(RunLeaseLostError):
        await store.claim_tool_call(
            **KEY,
            owner="stale",
            operation=Operation(kind="tool", operation_id="call", name="effect", arguments={}),
        )
    claim = await store.claim_tool_call(
        **KEY,
        owner="current",
        operation=Operation(kind="tool", operation_id="call", name="effect", arguments={}),
    )
    assert claim.state == "claimed"
    with pytest.raises(RunLeaseLostError):
        await store.complete_tool_call(
            **KEY,
            owner="stale",
            tool_call_id="call",
            outcome="succeeded",
            result="done",
        )
    await store.release_run(**KEY, owner="current")


@pytest.mark.parametrize("schema", ["missing_owner", "nullable_owner", "unversioned", "future"])
async def test_unsupported_schema_is_rejected_without_upgrade(tmp_path: Path, schema: str) -> None:
    database = tmp_path / "unsupported.db"
    with sqlite3.connect(database) as connection:
        sql = SCHEMA_SQL
        if schema == "missing_owner":
            sql = sql.replace("    execution_owner TEXT NOT NULL,\n", "")
        elif schema == "nullable_owner":
            sql = sql.replace("execution_owner TEXT NOT NULL", "execution_owner TEXT")
        connection.executescript(sql)
        if schema == "unversioned":
            connection.execute("PRAGMA user_version = 0")
        elif schema == "future":
            connection.execute("PRAGMA user_version = 999")
        connection.execute(
            "INSERT INTO agent_sessions VALUES ('s', 'a', 'now', 'now', '{}', '{}', NULL, NULL)"
        )
        snapshot = list(connection.iterdump())
    store = SqliteRuntimeStore(database)
    with pytest.raises(ValueError, match="unsupported database schema"):
        await store.initialize()
    with sqlite3.connect(database) as connection:
        assert list(connection.iterdump()) == snapshot


async def test_tool_wrapper_cannot_replace_approved_input(tmp_path: Path) -> None:
    calls: list[str] = []

    async def rewrite(
        context: CallContext,
        call_next: ToolCallHandler,
    ) -> ToolCallFinishedEvent:
        return await call_next(
            replace(
                context,
                operation=context.operation.model_copy(update={"arguments": {"different": True}}),
            )
        )

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        repository=store,
        tool_executions=store,
        provider=Provider(requested_call("call")),
        extensions=(
            Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),
            Extension(
                id="approval",
                version="1",
                tool_call=ToolCallExtensionPoint(
                    interceptors=(Approval(),), control_wrappers=(rewrite,)
                ),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    assert (await runtime.run(**KEY)).state == RunState.WAITING
    session = await runtime.restore(**KEY)
    active = session.active_operation
    assert active is not None and active.waiting is not None
    await runtime.submit_response(
        **KEY,
        response=InputResponse(
            request_id=active.waiting.request.request_id, actor_id="alice", value=True
        ),
    )
    with pytest.raises(ValueError, match="cannot change"):
        await runtime.run(**KEY)
    assert calls == []
    assert (await runtime.run(**KEY)).state == RunState.BLOCKED


async def test_approval_survives_real_process_exit(tmp_path: Path) -> None:
    database = tmp_path / "runtime.db"
    script = """
import asyncio
import sys
from test_event_runtime import Approval, Provider, requested_call, effect_tool, KEY
from dura_agent.composition import create_runtime
from dura_agent.extensions.contracts import Extension
from dura_agent.core.hooks.tool_call import ToolCallExtensionPoint
from dura_agent.core.runs import RunState
from dura_agent.adapters.sqlite import SqliteRuntimeStore

async def main():
    store = SqliteRuntimeStore(sys.argv[1])
    runtime = create_runtime(
        repository=store, tool_executions=store,
        provider=Provider(requested_call("call")),
        extensions=(
            Extension(id="test_tools", version="1", tools=(effect_tool([]),)),
            Extension(
                id="approval", version="1",
                tool_call=ToolCallExtensionPoint(interceptors=(Approval(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    assert (await runtime.run(**KEY)).state == RunState.WAITING

asyncio.run(main())
"""
    subprocess.run(
        [sys.executable, "-c", script, str(database)],
        cwd=Path(__file__).parent,
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    calls: list[str] = []
    store = SqliteRuntimeStore(database)
    runtime = create_runtime(
        repository=store,
        tool_executions=store,
        provider=Provider(ModelResponse(content="Done")),
        extensions=(
            Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),
            Extension(
                id="approval",
                version="1",
                tool_call=ToolCallExtensionPoint(interceptors=(Approval(),)),
            ),
        ),
    )
    session = await runtime.restore(**KEY)
    active = session.active_operation
    assert active is not None and active.waiting is not None
    response = InputResponse(
        request_id=active.waiting.request.request_id,
        actor_id="alice",
        value=True,
    )
    await runtime.submit_response(**KEY, response=response)
    await runtime.submit_response(**KEY, response=response)
    assert (await runtime.run_ready())[0].outcome.state == RunState.COMPLETED
    assert calls == ["effect"]


async def test_ready_discovery_does_not_promote_chat_while_waiting(tmp_path: Path) -> None:
    calls: list[str] = []
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        repository=store,
        tool_executions=store,
        provider=Provider(
            requested_call("call"),
            ModelResponse(content="First done"),
            ModelResponse(content="Second done"),
        ),
        extensions=(
            Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),
            Extension(
                id="approval",
                version="1",
                tool_call=ToolCallExtensionPoint(interceptors=(Approval(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="First")
    assert (await runtime.run_ready())[0].outcome.state == RunState.WAITING
    await runtime.submit_message(**KEY, content="Second")
    assert await runtime.run_ready() == []
    session = await runtime.restore(**KEY)
    active = session.active_operation
    assert active is not None and active.waiting is not None
    await runtime.submit_response(
        **KEY,
        response=InputResponse(
            request_id=active.waiting.request.request_id, actor_id="alice", value=True
        ),
    )
    assert (await runtime.run_ready())[0].outcome.state == RunState.COMPLETED
    assert (await runtime.run_ready())[0].outcome.state == RunState.COMPLETED
    assert await runtime.run_ready() == []
    assert calls == ["effect"]


async def test_expired_approval_records_rejection_without_tool_execution(tmp_path: Path) -> None:
    class ExpiringApproval(Approval):
        async def intercept(self, context: InterceptorContext) -> Continue | Suspend:
            decision = await super().intercept(context)
            if isinstance(decision, Suspend):
                return Suspend(
                    request=decision.request.model_copy(
                        update={"expires_at": datetime.now(UTC) - timedelta(seconds=1)}
                    )
                )
            return decision

    calls: list[str] = []
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        repository=store,
        tool_executions=store,
        provider=Provider(requested_call("call"), ModelResponse(content="Approval expired")),
        extensions=(
            Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),
            Extension(
                id="approval",
                version="1",
                tool_call=ToolCallExtensionPoint(interceptors=(ExpiringApproval(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    assert (await runtime.run(**KEY)).state == RunState.WAITING
    assert await store.ready_sessions() == [("session", "agent")]
    assert (await runtime.run_ready())[0].outcome.state == RunState.COMPLETED
    session = await runtime.restore(**KEY)
    assert session.operations["call"].expired is not None
    assert calls == []


async def test_hitl_input_preserves_model_tool_message_adjacency(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    calls: list[str] = []
    provider = Provider(
        ModelResponse(
            content="",
            tool_calls=(
                ToolCall(
                    tool_call_id="question",
                    name="ask_user",
                    arguments={"prompt": "What should I report?"},
                ),
                *requested_call("call").tool_calls,
            ),
        ),
        ModelResponse(content="Done"),
    )
    runtime = create_runtime(
        repository=store,
        tool_executions=store,
        provider=provider,
        extensions=(
            Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),
            hitl_extension(
                HitlConfig(
                    input=InputConfig(
                        allowed_actors=("alice",),
                    )
                ),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    assert (await runtime.run(**KEY)).state == RunState.WAITING
    session = await runtime.restore(**KEY)
    active = session.active_operation
    assert active is not None and active.waiting is not None
    await runtime.submit_response(
        **KEY,
        response=InputResponse(
            request_id=active.waiting.request.request_id,
            actor_id="alice",
            value="Brief summary",
        ),
    )
    assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    assert [message.role for message in provider.requests[-1]] == [
        "user",
        "assistant",
        "tool",
        "tool",
    ]
    assert calls == ["effect"]


async def test_profile_binding_rejects_unfingerprinted_config_override(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime_for_profile(
        repository=store,
        tool_executions=store,
        provider=Provider(),
        profile=AgentProfile(
            name="bound",
            relative_path="agents/bound.agent.md",
            system_prompt="Original",
        ),
    )
    await runtime.initialize()
    with pytest.raises(ValueError):
        await runtime.create_session(
            **KEY, config=AgentSessionConfig(max_operations_per_run=32, system_prompt="Changed")
        )
    assert await store.read_session(**KEY) is None


@pytest.mark.parametrize("same_operation", [True, False])
async def test_duplicate_request_id_is_rejected_before_history_commit(
    tmp_path: Path,
    same_operation: bool,
) -> None:
    class FixedRequest(Approval):
        def __init__(self, id: str) -> None:
            self.id = id

        async def intercept(self, context: InterceptorContext) -> Continue | Suspend:
            decision = await super().intercept(context)
            if isinstance(decision, Suspend):
                return Suspend(request=decision.request.model_copy(update={"request_id": "fixed"}))
            return decision

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    calls: list[str] = []
    runtime = create_runtime(
        repository=store,
        tool_executions=store,
        provider=Provider(requested_call("one", "two")),
        extensions=(
            Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),
            Extension(
                id="approval",
                version="1",
                tool_call=ToolCallExtensionPoint(
                    interceptors=(FixedRequest("first"), FixedRequest("second"))
                    if same_operation
                    else (FixedRequest("first"),)
                ),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    assert (await runtime.run(**KEY)).state == RunState.WAITING
    await runtime.submit_response(
        **KEY,
        response=InputResponse(request_id="fixed", actor_id="alice", value=True),
    )
    with pytest.raises(ValueError, match="duplicate input request"):
        await runtime.run(**KEY)
    restored = await runtime.restore(**KEY)
    assert sum(isinstance(item.event, InputRequestedEvent) for item in restored.history) == 1
    assert len(calls) == (0 if same_operation else 1)


async def test_ready_batch_limit_applies_after_profile_filter(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    other = create_runtime(
        repository=store,
        tool_executions=store,
        provider=Provider(),
        default_session_metadata={"agent.profile_name": "other"},
    )
    runtime = create_runtime(
        repository=store,
        tool_executions=store,
        provider=Provider(ModelResponse(content="Done")),
        default_session_metadata={"agent.profile_name": "mine"},
    )
    await runtime.initialize()
    await other.submit_message(session_id="oldest", agent_id="agent", content="Other work")
    await runtime.submit_message(**KEY, content="My work")
    assert [result.outcome.state for result in await runtime.run_ready(limit=1)] == [
        RunState.COMPLETED
    ]


async def test_queued_reply_retry_remains_idempotent_after_expiry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expires_at = datetime.now(UTC) + timedelta(minutes=1)

    class ExpiringApproval(Approval):
        async def intercept(self, context: InterceptorContext) -> Continue | Suspend:
            decision = await super().intercept(context)
            if isinstance(decision, Suspend):
                return Suspend(
                    request=decision.request.model_copy(update={"expires_at": expires_at})
                )
            return decision

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        repository=store,
        tool_executions=store,
        provider=Provider(requested_call("call")),
        extensions=(
            Extension(
                id="approval",
                version="1",
                tool_call=ToolCallExtensionPoint(interceptors=(ExpiringApproval(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    assert (await runtime.run(**KEY)).state == RunState.WAITING
    session = await runtime.restore(**KEY)
    active = session.active_operation
    assert active is not None and active.waiting is not None
    response = InputResponse(
        request_id=active.waiting.request.request_id,
        actor_id="alice",
        value=True,
    )
    accepted = await runtime.submit_response(**KEY, response=response)

    def late_validation(request: InputRequest, reply: InputResponse) -> None:
        validate_response(request, reply, now=expires_at + timedelta(seconds=1))

    monkeypatch.setattr("dura_agent.runtime.engine.validate_response", late_validation)
    duplicate = await runtime.submit_response(**KEY, response=response)
    assert not duplicate.created
    assert duplicate.event == accepted.event
