import asyncio
import sqlite3
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import ClassVar

import pytest
from execution_helpers import (
    completed_model_events,
    confirmation_operation,
    confirmation_tool,
    model_result,
    submit_confirmation,
    tool_call_request,
    wait_for_child,
)
from pydantic import JsonValue
from tool_arguments import EmptyArguments

from dura_agent.adapters.sqlite import ConcurrencyError, SqliteRuntimeStore
from dura_agent.adapters.sqlite.schema import SCHEMA_SQL
from dura_agent.composition import create_runtime, create_runtime_for_profile
from dura_agent.core.execution import (
    CallContext,
    Continue,
    InterceptionPhase,
    InterceptorContext,
    ModelRequest,
    Reject,
    Wait,
)
from dura_agent.core.pipeline import PipelineHandler
from dura_agent.core.profile import AgentProfile
from dura_agent.core.session import AgentSessionConfig
from dura_agent.core.session.events import (
    CallAwaitingEvent,
    CallRequestedEvent,
    Event,
    ExtensionEvent,
    ModelCallFinishedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    UserMessageEvent,
)
from dura_agent.core.storage import EventEnvelope, RunLeaseLostError
from dura_agent.core.tools import BoundTool
from dura_agent.core.tools.contracts import ToolCall
from dura_agent.core.tools.function import FunctionTool
from dura_agent.extensions.builtin.hitl import HitlConfig, InputConfig, hitl_extension
from dura_agent.extensions.contracts import CallContributions, Extension

KEY = {"session_id": "session"}


class Provider:
    def __init__(self, *responses: ModelCallFinishedEvent) -> None:
        self.responses = iter(responses)
        self.requests: list[ModelRequest] = []

    async def complete(self, context: CallContext) -> ModelCallFinishedEvent:
        request = context.model_request
        assert request is not None
        self.requests.append(request)
        return next(self.responses).model_copy(
            update={
                "session_id": context.session_id,
                "operation_id": context.operation.operation_id,
            }
        )


class Approval:
    phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

    id = "approval"
    version = "1"

    @property
    def binding(self) -> dict[str, JsonValue]:
        return {}

    async def intercept(self, context: InterceptorContext) -> Continue | Reject | Wait:
        if context.operation.kind != "tool" or context.operation.name == "ask_user":
            return Continue()
        if context.child("confirmation") is not None:
            result = context.child("confirmation").result
            return (
                Continue()
                if result.outcome == "succeeded" and result.result["approved"]
                else Reject(reason="permission denied")
            )
        return wait_for_child(
            key="confirmation", operation=confirmation_operation("Approve this tool?")
        )


def requested_call(*ids: str) -> ModelCallFinishedEvent:
    return model_result(
        content="",
        tool_calls=tuple(ToolCall(tool_call_id=id, name="effect", arguments={}) for id in ids),
    )


def effect_tool(calls: list[str]) -> FunctionTool:
    def effect(arguments: EmptyArguments) -> JsonValue:
        calls.append("effect")
        return {"done": True}

    return BoundTool.from_tool(
        FunctionTool(
            name="effect", description="An effect.", arguments_type=EmptyArguments, function=effect
        )
    )


async def test_approval_restart_duplicate_reply_and_causal_history(tmp_path: Path) -> None:
    database = tmp_path / "runtime.db"
    first_store = SqliteRuntimeStore(database)
    calls: list[str] = []
    runtime = create_runtime(
        store=first_store,
        provider=Provider(requested_call("call")),
        tool_executions=first_store,
        extensions=(
            Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),
            Extension(
                id="approval",
                version="1",
                tool_call=CallContributions(interceptors=(Approval(),)),
                tools=(confirmation_tool(),),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Do work")
    await runtime.run(**KEY)
    assert calls == []
    assert await first_store.ready_sessions() == []
    history = await runtime.history(**KEY)
    request = next(
        item.event for item in history if isinstance(item.event, ToolCallDispatchedEvent)
    )
    assert request.operation_id != "call"
    session = await runtime.restore(**KEY)
    assert (
        session.operations[request.operation_id].requested.parent_event_id
        == session.operations["call"].requested.event_id
    )

    # A fresh adapter/runtime recovers without retaining the original coroutine.
    store = SqliteRuntimeStore(database)
    observed: list[EventEnvelope] = []

    async def observe(envelope: EventEnvelope, call_next) -> None:
        observed.append(envelope)
        await call_next(envelope)

    resumed = create_runtime(
        store=store,
        provider=Provider(model_result(content="Done")),
        tool_executions=store,
        extensions=(
            Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),
            Extension(
                id="approval",
                version="1",
                event_commit=(observe,),
                tool_call=CallContributions(interceptors=(Approval(),)),
                tools=(confirmation_tool(),),
            ),
        ),
    )
    await resumed.initialize()
    await resumed.restore(**KEY)
    assert observed == []
    with pytest.raises(ValueError, match="schema"):
        await resumed.submit_tool_result(
            **KEY,
            request_id=request.request.request_id,
            tool_call_id=request.tool_call_id,
            result={"approved": "yes"},
        )
    reply = dict(request_id=request.request.request_id, approved=True)
    submitted = await submit_confirmation(resumed, **KEY, **reply)
    duplicate = await submit_confirmation(resumed, **KEY, **reply)
    assert submitted.created and not duplicate.created
    assert await store.ready_sessions() == ["session"]
    await resumed.run_ready()
    assert (await resumed.restore(**KEY)).next_operation() is None
    assert calls == ["effect"]
    assert not (await submit_confirmation(resumed, **KEY, **reply)).created
    before = await resumed.history(**KEY)
    await resumed.run(**KEY)
    assert await resumed.history(**KEY) == before
    history = await resumed.history(**KEY)
    assert sum(isinstance(item.event, ToolCallDispatchedEvent) for item in history) == 2
    assert sum(isinstance(item.event, ToolCallFinishedEvent) for item in history) == 2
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
            owner: str,
            lease_seconds: int,
            expected_next_index: int,
            events: Sequence[Event],
            consume_result: str | None = None,
        ) -> list[EventEnvelope]:
            if not self.interrupted and any(
                isinstance(e, ToolCallFinishedEvent) and e.operation_id == "call" for e in events
            ):
                self.interrupted = True
                raise asyncio.CancelledError()
            return await super().append(
                session_id=session_id,
                owner=owner,
                lease_seconds=lease_seconds,
                expected_next_index=expected_next_index,
                events=events,
                consume_result=consume_result,
            )

    database = tmp_path / "runtime.db"
    store = InterruptedStore(database)
    calls: list[str] = []
    runtime = create_runtime(
        store=store,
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
        store=restarted_store,
        tool_executions=restarted_store,
        provider=Provider(model_result(content="Done")),
        extensions=(Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),),
    )
    await restarted.run(**KEY)
    assert (await restarted.restore(**KEY)).next_operation() is None
    assert calls == ["effect"]


@pytest.mark.parametrize(
    "phase", ["after_staging", "before_finished", "during_transaction", "after_finished"]
)
async def test_model_result_survives_every_finished_commit_boundary(tmp_path, phase):
    class InterruptedStore(SqliteRuntimeStore):
        interrupted = False

        async def stage_result(self, **kwargs):
            result = await super().stage_result(**kwargs)
            if phase == "after_staging" and not self.interrupted:
                self.interrupted = True
                raise asyncio.CancelledError
            return result

        async def append(self, **kwargs):
            finishing = any(isinstance(event, ModelCallFinishedEvent) for event in kwargs["events"])
            if finishing and not self.interrupted and phase == "before_finished":
                self.interrupted = True
                raise asyncio.CancelledError
            result = await super().append(**kwargs)
            if finishing and not self.interrupted and phase == "after_finished":
                self.interrupted = True
                raise asyncio.CancelledError
            return result

        async def _insert_event(self, connection, **kwargs):
            result = await super()._insert_event(connection, **kwargs)
            event = kwargs["event"]
            if (
                phase == "during_transaction"
                and isinstance(event, ExtensionEvent)
                and event.phase == "completion"
                and not self.interrupted
            ):
                self.interrupted = True
                raise asyncio.CancelledError
            return result

    class Usage:
        id, version, binding, phases = "usage", "1", {}, ("after",)

        async def intercept(self, context):
            return Continue(events=(context.event("usage", context.result.input_tokens),))

    database = tmp_path / "runtime.db"
    response = model_result(content="done", input_tokens=4, response_id="original")
    provider = Provider(response)

    def assemble(store, model):
        return create_runtime(
            store=store,
            tool_executions=store,
            provider=model,
            extensions=(
                Extension(
                    id="usage",
                    version="1",
                    model_call=CallContributions(interceptors=(Usage(),)),
                ),
            ),
        )

    runtime = assemble(InterruptedStore(database), provider)
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    with pytest.raises(asyncio.CancelledError):
        await runtime.run(**KEY)
    store = SqliteRuntimeStore(database)
    history = await store.read_history(**KEY)
    committed = phase == "after_finished"
    assert any(isinstance(item.event, ModelCallFinishedEvent) for item in history) == committed
    assert any(isinstance(item.event, ExtensionEvent) for item in history) == committed
    with sqlite3.connect(database) as connection:
        (consumed,) = connection.execute(
            """SELECT consumed_event_index FROM inbox_events
               WHERE json_extract(event_json, '$.event_type') = 'model_call_finished'"""
        ).fetchone()
    assert (consumed is not None) == committed
    resumed_provider = Provider()
    resumed = assemble(store, resumed_provider)
    await resumed.run(**KEY)
    if committed:
        assert await resumed.history(**KEY) == history
    assert len(provider.requests) == 1 and not resumed_provider.requests
    session = await resumed.restore(**KEY)
    assert session.next_operation() is None
    results = [event for event in session.history if isinstance(event, ModelCallFinishedEvent)]
    (operation,) = session.operations.values()
    assert results == [
        response.model_copy(
            update={
                "operation_id": operation.requested.operation_id,
                "causation_id": operation.requested.event_id,
                "correlation_id": operation.requested.correlation_id,
            }
        )
    ]
    assert len(session.extension_events) == 1
    assert session.extension_events[0].value == 4
    assert not any(event.event_type.startswith("operation_") for event in session.history)
    await store.rebuild_scheduling_projection()
    assert await store.ready_sessions() == []


@pytest.mark.parametrize("committed", [False, True], ids=["before-commit", "after-commit"])
async def test_staging_error_preserves_any_committed_model_result(tmp_path, committed):
    class FailingStore(SqliteRuntimeStore):
        candidate = None

        async def stage_result(self, **kwargs):
            if committed:
                self.candidate = await super().stage_result(**kwargs)
            raise RuntimeError("staging unavailable")

    database = tmp_path / "runtime.db"
    store = FailingStore(database)
    response = model_result(content="done", input_tokens=4, response_id="original")
    provider = Provider(response)
    runtime = create_runtime(store=store, tool_executions=store, provider=provider)
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    with pytest.raises(RuntimeError, match="staging unavailable"):
        await runtime.run(**KEY)
    session = await runtime.restore(**KEY)
    (operation,) = session.operations.values()
    if committed:
        assert operation.blocked and not operation.finished
        assert operation.failure.dependencies[0] == operation.requested.event_id
        assert operation.failure.details == {"pending_result_id": store.candidate.event_id}
        await runtime.run(**KEY)
        assert (await runtime.restore(**KEY)).history == session.history
        await runtime.resolve_operation(
            **KEY,
            operation_id=operation.requested.operation_id,
            outcome="succeeded",
            result=response.content,
        )
        restored = await runtime.restore(**KEY)
        assert restored.operations[operation.requested.operation_id].model_result == store.candidate
        assert store.candidate == response.model_copy(
            update={
                "operation_id": operation.requested.operation_id,
                "causation_id": operation.requested.event_id,
                "correlation_id": operation.requested.correlation_id,
            }
        )
        with sqlite3.connect(database) as connection:
            (consumed,) = connection.execute(
                """SELECT consumed_event_index FROM inbox_events
                   WHERE json_extract(event_json, '$.event_id') = ?""",
                (store.candidate.event_id,),
            ).fetchone()
        assert consumed is not None
    else:
        assert operation.finished and operation.outcome == "failed"
        assert operation.model_result.content is None
        assert operation.model_result.error == "RuntimeError: staging unavailable"
    history = await runtime.history(**KEY)
    await runtime.run(**KEY)
    assert await runtime.history(**KEY) == history
    assert len(provider.requests) == 1
    await store.rebuild_scheduling_projection()
    assert await store.ready_sessions() == []


@pytest.mark.parametrize(
    "bad_commit,error_type",
    [
        ("missing_result", ValueError),
        ("altered_result", ValueError),
        ("missing_receipt", ValueError),
        ("stale_owner", RunLeaseLostError),
        ("wrong_index", ConcurrencyError),
    ],
)
async def test_result_acknowledgement_and_final_facts_are_atomic(tmp_path, bad_commit, error_type):
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(store=store, tool_executions=store, provider=Provider())
    await runtime.initialize()
    await runtime.create_session(**KEY)
    requested, result = completed_model_events("session", content="original")
    assert await store.acquire_run(**KEY, owner="worker", lease_seconds=60)
    await store.append(
        **KEY,
        owner="worker",
        lease_seconds=60,
        expected_next_index=1,
        events=[requested],
    )
    with pytest.raises(RunLeaseLostError):
        await store.stage_result(**KEY, owner="stale", lease_seconds=60, event=result)
    await store.stage_result(**KEY, owner="worker", lease_seconds=60, event=result)
    original = await store.read_history(**KEY)
    facts: list[Event] = [
        ExtensionEvent(
            **KEY,
            operation_id=result.operation_id,
            source_id="usage",
            source_version="1",
            hook="model_call",
            phase="completion",
            name="usage",
            value=1,
        )
    ]
    if bad_commit != "missing_result":
        facts.append(
            result.model_copy(update={"content": "altered"})
            if bad_commit == "altered_result"
            else result
        )
    with pytest.raises(error_type):
        await store.append(
            **KEY,
            owner="stale" if bad_commit == "stale_owner" else "worker",
            lease_seconds=60,
            expected_next_index=3 if bad_commit == "wrong_index" else 2,
            events=facts,
            consume_result="missing" if bad_commit == "missing_receipt" else result.event_id,
        )
    assert await store.read_history(**KEY) == original
    assert (
        await store.pending_result(
            **KEY, owner="worker", lease_seconds=60, operation_id=result.operation_id
        )
        == result
    )
    await store.append(
        **KEY,
        owner="worker",
        lease_seconds=60,
        expected_next_index=2,
        events=[facts[0], result],
        consume_result=result.event_id,
    )
    assert [item.event for item in (await store.read_history(**KEY))[2:]] == [facts[0], result]
    assert (
        await store.pending_result(
            **KEY, owner="worker", lease_seconds=60, operation_id=result.operation_id
        )
        is None
    )
    await store.release_run(**KEY, owner="worker")


async def test_uncertain_tool_blocks_until_explicit_reconciliation(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    calls: list[str] = []
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(requested_call("call"), model_result(content="Done")),
        extensions=(Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    assert await store.acquire_run(**KEY, owner="interrupted", lease_seconds=60)
    await store.claim_tool_call(
        **KEY,
        owner="interrupted",
        operation=tool_call_request(
            session_id=KEY["session_id"], operation_id="call", name="effect", arguments={}
        ),
    )
    await store.release_run(**KEY, owner="interrupted")
    await runtime.run(**KEY)
    session = await runtime.restore(**KEY)
    assert session.active_operation.blocked
    assert calls == []
    await runtime.run_ready()
    assert (await runtime.restore(**KEY)).history == session.history
    await runtime.resolve_operation(
        **KEY,
        operation_id="call",
        outcome="succeeded",
        result={"done": True},
    )
    await runtime.run(**KEY)
    assert (await runtime.restore(**KEY)).next_operation() is None
    assert calls == []


async def test_truncated_model_is_not_completed(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(model_result(content="unfinished", stop_reason="max_tokens")),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    assert (await runtime.restore(**KEY)).active_operation.blocked
    history = await runtime.history(**KEY)
    completion = history[-1].event
    assert isinstance(completion, CallAwaitingEvent)
    assert completion.error == "model response truncated: max_tokens"


async def test_truncated_tool_arguments_never_become_executable(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    calls: list[str] = []
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),),
        provider=Provider(
            requested_call("partial").model_copy(update={"stop_reason": "max_tokens"})
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    session = await runtime.restore(**KEY)
    active = session.active_operation
    assert active is not None
    assert active.blocked
    assert session.pending_tool_calls() == ()
    assert active.failure is not None and active.failure.details is not None
    await runtime.resolve_operation(
        **KEY,
        operation_id=active.requested.operation_id,
        outcome="succeeded",
        result="Corrected final answer",
    )
    history = await runtime.history(**KEY)
    await runtime.run(**KEY)
    assert await runtime.history(**KEY) == history
    assert calls == []


async def test_lease_loss_does_not_dispatch_next_tool(tmp_path: Path) -> None:
    class LostStore(SqliteRuntimeStore):
        async def renew_run(self, *, session_id: str, owner: str, lease_seconds: int) -> bool:
            return False

    calls: list[str] = []
    cancelled = asyncio.Event()

    async def effect(arguments: EmptyArguments) -> JsonValue:
        calls.append("started")
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
        return None

    store = LostStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(requested_call("one", "two")),
        extensions=(
            Extension(
                id="test_tools",
                version="1",
                tools=(
                    BoundTool.from_tool(
                        FunctionTool(
                            name="effect",
                            description="Effect",
                            arguments_type=EmptyArguments,
                            function=effect,
                        )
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
        isinstance(item.event, CallRequestedEvent) and item.event.operation_id == "two"
        for item in history
    )


async def test_telemetry_failure_cannot_undo_committed_history(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def broken_wrapper(envelope: EventEnvelope, call_next) -> None:
        raise RuntimeError("export unavailable")

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(model_result(content="Done")),
        extensions=(
            Extension(
                id="broken",
                version="1",
                event_commit=(broken_wrapper,),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    assert "committed event pipeline failed" in caplog.text
    assert (await runtime.restore(**KEY)).next_operation() is None


async def test_input_response_deduplication_is_transactional(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(requested_call("call")),
        extensions=(
            Extension(
                id="approval",
                version="1",
                tool_call=CallContributions(interceptors=(Approval(),)),
                tools=(confirmation_tool(),),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    session = await runtime.restore(**KEY)
    active = session.active_operation
    assert active is not None and active.waiting is not None
    reply = dict(request_id=active.waiting.request.request_id, approved=True)
    results = await asyncio.gather(
        *(submit_confirmation(runtime, **KEY, **reply) for _ in range(8))
    )
    assert sum(result.created for result in results) == 1
    assert len({result.event.event_id for result in results}) == 1
    with pytest.raises(ValueError, match="different response"):
        await submit_confirmation(runtime, **KEY, **{**reply, "approved": False})


async def test_tool_claim_is_fenced_and_current_schema_reopens(tmp_path: Path) -> None:
    database = tmp_path / "runtime.db"
    store = SqliteRuntimeStore(database)
    await store.initialize()
    await store.initialize()
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(),
    )
    await runtime.create_session(**KEY)
    assert await store.acquire_run(**KEY, owner="current", lease_seconds=60)
    with pytest.raises(RunLeaseLostError):
        await store.claim_tool_call(
            **KEY,
            owner="stale",
            operation=tool_call_request(
                session_id=KEY["session_id"], operation_id="call", name="effect", arguments={}
            ),
        )
    claim = await store.claim_tool_call(
        **KEY,
        owner="current",
        operation=tool_call_request(
            session_id=KEY["session_id"], operation_id="call", name="effect", arguments={}
        ),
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


@pytest.mark.parametrize("schema", ["missing_owner", "nullable_owner", "missing_table"])
async def test_invalid_schema_is_rejected_without_modifying_data(
    tmp_path: Path, schema: str
) -> None:
    database = tmp_path / "unsupported.db"
    with sqlite3.connect(database) as connection:
        sql = SCHEMA_SQL
        if schema == "missing_owner":
            sql = sql.replace("    execution_owner TEXT NOT NULL,\n", "")
        elif schema == "nullable_owner":
            sql = sql.replace("execution_owner TEXT NOT NULL", "execution_owner TEXT")
        connection.executescript(sql)
        if schema == "missing_table":
            connection.execute("DROP TABLE tool_executions")
        connection.execute(
            "INSERT INTO agent_sessions VALUES ('s', 'now', 'now', '{}', '{}', '{}', NULL, NULL)"
        )
        snapshot = list(connection.iterdump())
    store = SqliteRuntimeStore(database)
    with pytest.raises(ValueError, match=r"(invalid|incomplete) database schema"):
        await store.initialize()
    with sqlite3.connect(database) as connection:
        assert list(connection.iterdump()) == snapshot


async def test_tool_wrapper_cannot_replace_approved_input(tmp_path: Path) -> None:
    calls: list[str] = []

    async def rewrite(
        context: CallContext,
        call_next: PipelineHandler[CallContext, ToolCallFinishedEvent],
    ) -> ToolCallFinishedEvent:
        return await call_next(
            replace(
                context,
                operation=context.operation.model_copy(update={"arguments": {"different": True}}),
            )
        )

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(requested_call("call")),
        extensions=(
            Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),
            Extension(
                id="approval",
                version="1",
                tool_call=CallContributions(interceptors=(Approval(),), wrappers=(rewrite,)),
                tools=(confirmation_tool(),),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    session = await runtime.restore(**KEY)
    active = session.active_operation
    assert active is not None and active.waiting is not None
    await submit_confirmation(
        runtime, **KEY, **dict(request_id=active.waiting.request.request_id, approved=True)
    )
    with pytest.raises(ValueError, match="cannot change"):
        await runtime.run(**KEY)
    assert calls == []
    await runtime.run(**KEY)
    assert (await runtime.restore(**KEY)).active_operation.blocked


async def test_approval_survives_real_process_exit(tmp_path: Path) -> None:
    database = tmp_path / "runtime.db"
    script = """
import asyncio
import sys
from test_event_runtime import Approval, Provider, requested_call, effect_tool, KEY
from execution_helpers import confirmation_tool
from dura_agent.composition import create_runtime
from dura_agent.extensions.contracts import Extension
from dura_agent.extensions.contracts import CallContributions
from dura_agent.adapters.sqlite import SqliteRuntimeStore

async def main():
    store = SqliteRuntimeStore(sys.argv[1])
    runtime = create_runtime(
        store=store, tool_executions=store,
        provider=Provider(requested_call("call")),
        extensions=(
            Extension(id="test_tools", version="1", tools=(effect_tool([]),)),
            Extension(
                id="approval", version="1",
                tool_call=CallContributions(interceptors=(Approval(),)),
                tools=(confirmation_tool(),),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    assert (await runtime.restore(**KEY)).active_operation.waiting is not None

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
        store=store,
        tool_executions=store,
        provider=Provider(model_result(content="Done")),
        extensions=(
            Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),
            Extension(
                id="approval",
                version="1",
                tool_call=CallContributions(interceptors=(Approval(),)),
                tools=(confirmation_tool(),),
            ),
        ),
    )
    session = await runtime.restore(**KEY)
    active = session.active_operation
    assert active is not None and active.waiting is not None
    response = dict(request_id=active.waiting.request.request_id, approved=True)
    await submit_confirmation(runtime, **KEY, **response)
    await submit_confirmation(runtime, **KEY, **response)
    await runtime.run_ready()
    assert (await runtime.restore(**KEY)).next_operation() is None
    assert calls == ["effect"]


async def test_ready_discovery_does_not_promote_chat_while_waiting(tmp_path: Path) -> None:
    calls: list[str] = []
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(
            requested_call("call"),
            model_result(content="First done"),
            model_result(content="Second done"),
        ),
        extensions=(
            Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),
            Extension(
                id="approval",
                version="1",
                tool_call=CallContributions(interceptors=(Approval(),)),
                tools=(confirmation_tool(),),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="First")
    await runtime.run_ready()
    history = await runtime.history(**KEY)
    await runtime.submit_message(**KEY, content="Second")
    await runtime.run_ready()
    assert await runtime.history(**KEY) == history
    session = await runtime.restore(**KEY)
    active = session.active_operation
    assert active is not None and active.waiting is not None
    await submit_confirmation(
        runtime, **KEY, **dict(request_id=active.waiting.request.request_id, approved=True)
    )
    await runtime.run_ready()
    session = await runtime.restore(**KEY)
    assert session.next_operation() is None
    assert isinstance(session.last_event, ModelCallFinishedEvent)
    assert session.last_event.content == "First done"
    assert await store.ready_sessions() == ["session"]
    await runtime.run_ready()
    session = await runtime.restore(**KEY)
    assert session.next_operation() is None
    assert isinstance(session.last_event, ModelCallFinishedEvent)
    assert session.last_event.content == "Second done"
    assert await store.ready_sessions() == []
    await runtime.run_ready()
    assert (await runtime.restore(**KEY)).history == session.history
    assert calls == ["effect"]


async def test_expired_approval_records_rejection_without_tool_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_reply_atomicity import advance_store_clock

    expires_at = datetime.now(UTC) + timedelta(minutes=1)

    class ExpiringApproval(Approval):
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

        async def intercept(self, context: InterceptorContext) -> Continue | Wait:
            decision = await super().intercept(context)
            if isinstance(decision, Wait):
                return wait_for_child(
                    key="confirmation", operation=confirmation_operation("Continue?")
                )
            return decision

    calls: list[str] = []
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(requested_call("call"), model_result(content="Approval expired")),
        extensions=(
            Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),
            Extension(
                id="approval",
                version="1",
                tool_call=CallContributions(interceptors=(ExpiringApproval(),)),
                tools=(confirmation_tool(expires_at),),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    advance_store_clock(monkeypatch, expires_at + timedelta(seconds=1))
    assert await store.ready_sessions() == ["session"]
    await runtime.run_ready()
    assert (await runtime.restore(**KEY)).next_operation() is None
    session = await runtime.restore(**KEY)
    rejected = session.operations["call"]
    assert rejected.outcome == "failed" and rejected.tool_result.outcome == "failed"
    assert rejected.dispatch is None
    assert calls == []


@pytest.mark.parametrize("interleaved_input", [False, True])
async def test_hitl_input_preserves_complete_model_tool_facts(
    tmp_path: Path, interleaved_input: bool
) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    calls: list[str] = []
    provider = Provider(
        model_result(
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
        model_result(content="Done"),
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(
            Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),
            hitl_extension(HitlConfig(input=InputConfig())),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    session = await runtime.restore(**KEY)
    active = session.active_operation
    assert active is not None and active.waiting is not None
    if interleaved_input:
        assert await store.acquire_run(**KEY, owner="writer", lease_seconds=60)
        await store.append(
            **KEY,
            owner="writer",
            lease_seconds=60,
            expected_next_index=session.next_event_index,
            events=(UserMessageEvent(**KEY, content="Additional instructions"),),
        )
        await store.release_run(**KEY, owner="writer")
    await runtime.submit_tool_result(
        **KEY,
        tool_call_id="question",
        request_id=active.waiting.request.request_id,
        result="Brief summary",
    )
    await runtime.run(**KEY)
    assert (await runtime.restore(**KEY)).next_operation() is None
    assert [event.event_type for event in provider.requests[-1].events] == [
        "user_message",
        "model_call_finished",
        *(["user_message"] if interleaved_input else []),
        "tool_call_finished",
        "tool_call_finished",
    ]
    assert calls == ["effect"]


async def test_profile_binding_rejects_unfingerprinted_config_override(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime_for_profile(
        store=store,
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
    assert await store.read_session_start(**KEY) is None


@pytest.mark.parametrize("same_operation", [True, False])
async def test_duplicate_request_id_is_rejected_before_history_commit(
    tmp_path: Path,
    same_operation: bool,
) -> None:
    class FixedRequest(Approval):
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

        def __init__(self, id: str) -> None:
            self.id = id

        async def intercept(self, context: InterceptorContext) -> Continue | Wait:
            decision = await super().intercept(context)
            if isinstance(decision, Wait):
                return wait_for_child(
                    key="confirmation", operation=confirmation_operation("Continue?")
                )
            return decision

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    calls: list[str] = []
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(requested_call("one", "two")),
        extensions=(
            Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),
            Extension(
                id="approval",
                version="1",
                tool_call=CallContributions(
                    interceptors=(FixedRequest("first"), FixedRequest("second"))
                    if same_operation
                    else (FixedRequest("first"),)
                ),
                tools=(confirmation_tool(request_id="fixed"),),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    await submit_confirmation(runtime, **KEY, **dict(request_id="fixed", approved=True))
    with pytest.raises(ValueError, match="duplicate request"):
        await runtime.run(**KEY)
    restored = await runtime.restore(**KEY)
    assert (
        sum(
            isinstance(event, ToolCallDispatchedEvent) and event.tool_name == "ask_user"
            for event in restored.history
        )
        == 1
    )
    assert len(calls) == (0 if same_operation else 1)


async def test_ready_batch_limit_applies_after_profile_filter(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    other = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(),
        default_session_metadata={"agent.profile_name": "other"},
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(model_result(content="Done")),
        default_session_metadata={"agent.profile_name": "mine"},
    )
    await runtime.initialize()
    await other.submit_message(session_id="oldest", content="Other work")
    await runtime.submit_message(**KEY, content="My work")
    await runtime.run_ready(limit=1)
    session = await runtime.restore(session_id="oldest")
    assert session.next_operation() is None
    assert isinstance(session.last_event, ModelCallFinishedEvent)
    assert session.last_event.content == "Done"
    assert await store.ready_sessions() == ["session"]


async def test_queued_reply_retry_remains_idempotent_after_expiry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expires_at = datetime.now(UTC) + timedelta(minutes=1)

    class ExpiringApproval(Approval):
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

        async def intercept(self, context: InterceptorContext) -> Continue | Wait:
            decision = await super().intercept(context)
            if isinstance(decision, Wait):
                return wait_for_child(
                    key="confirmation", operation=confirmation_operation("Continue?")
                )
            return decision

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(requested_call("call")),
        extensions=(
            Extension(
                id="approval",
                version="1",
                tool_call=CallContributions(interceptors=(ExpiringApproval(),)),
                tools=(confirmation_tool(expires_at),),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    session = await runtime.restore(**KEY)
    active = session.active_operation
    assert active is not None and active.waiting is not None
    response = dict(request_id=active.waiting.request.request_id, approved=True)
    accepted = await submit_confirmation(runtime, **KEY, **response)

    from test_reply_atomicity import advance_store_clock

    advance_store_clock(monkeypatch, expires_at + timedelta(seconds=1))
    duplicate = await submit_confirmation(runtime, **KEY, **response)
    assert not duplicate.created
    assert duplicate.event == accepted.event
