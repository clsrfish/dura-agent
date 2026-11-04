from datetime import UTC, datetime, timedelta

import pytest

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.execution import Continue
from dura_agent.core.session.agent_session import AgentSession
from dura_agent.core.session.events import (
    ModelCallFinishedEvent,
    ModelCallRequestedEvent,
    SessionStartedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    ToolCallRequestedEvent,
)
from dura_agent.core.session.models import AgentSessionConfig
from dura_agent.core.tools import ToolCall, ToolDispatch
from dura_agent.extensions import CallContributions, Extension


async def pending_call(store, kind, *, expires_at=None):
    await store.initialize()
    creation = SessionStartedEvent(
        session_id="session", config=AgentSessionConfig(max_operations_per_run=10)
    )
    await store.create_session(event=creation)
    assert await store.acquire_run(session_id="session", owner="writer", lease_seconds=60)
    request = (
        ModelCallRequestedEvent(session_id="session", operation_id="call")
        if kind == "model"
        else ToolCallRequestedEvent(session_id="session", operation_id="call", name="echo")
    )
    facts = (
        (request,)
        if kind == "model"
        else (
            ModelCallRequestedEvent(session_id="session", operation_id="model"),
            ModelCallFinishedEvent(
                session_id="session",
                operation_id="model",
                content="",
                tool_calls=(ToolCall(tool_call_id="call", name="echo", arguments={}),),
            ),
            request,
            ToolCallDispatchedEvent(
                session_id="session",
                tool_call_id=request.operation_id,
                tool_name="echo",
                tool_version="1",
                operation_fingerprint=request.fingerprint,
                request=ToolDispatch(
                    request_id="dispatch",
                    arguments={},
                    result_schema={"type": "integer"},
                    expires_at=expires_at,
                ),
            ),
        )
    )
    await store.append(
        session_id="session",
        owner="writer",
        lease_seconds=60,
        expected_next_index=1,
        events=facts,
    )
    candidate = (
        ModelCallFinishedEvent(session_id="session", operation_id="call", content="Done")
        if kind == "model"
        else ToolCallFinishedEvent(
            session_id="session",
            tool_call_id="call",
            request_id="dispatch",
            received_at=datetime.now(UTC),
            outcome="succeeded",
            result=1,
        )
    )
    return candidate


@pytest.mark.parametrize("kind", ["model", "tool"])
@pytest.mark.parametrize(
    "fault", ["wrong-kind", "wrong-call", "foreign", "event-id", "dependency", "payload"]
)
async def test_invalid_staged_result_is_rejected_without_poisoning_recovery(tmp_path, kind, fault):
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    candidate = await pending_call(store, kind)
    before = await store.read_history(session_id="session")
    if fault == "wrong-kind":
        invalid = (
            ToolCallFinishedEvent(
                session_id="session", tool_call_id="call", outcome="failed", result="Wrong"
            )
            if kind == "model"
            else ModelCallFinishedEvent(session_id="session", operation_id="call", content="Wrong")
        )
    else:
        invalid = candidate.model_copy(
            update={
                "wrong-call": {"operation_id" if kind == "model" else "tool_call_id": "wrong"},
                "foreign": {"session_id": "foreign"},
                "event-id": {"event_id": before[0].event.event_id},
                "dependency": {"dependencies": ("missing",)},
                "payload": {"content": None} if kind == "model" else {"result": "not-an-integer"},
            }[fault]
        )
    with pytest.raises(ValueError):
        await store.stage_result(
            session_id="session", owner="writer", lease_seconds=60, event=invalid
        )
    assert (
        await store.pending_result(
            session_id="session", owner="writer", lease_seconds=60, operation_id="call"
        )
        is None
    )
    assert await store.read_history(session_id="session") == before
    saved = await store.stage_result(
        session_id="session", owner="writer", lease_seconds=60, event=candidate
    )
    assert saved == candidate
    assert (
        await store.stage_result(
            session_id="session", owner="writer", lease_seconds=60, event=candidate
        )
        == saved
    )
    await store.append(
        session_id="session",
        owner="writer",
        lease_seconds=60,
        expected_next_index=len(before),
        events=(candidate,),
        consume_result=candidate.event_id,
    )
    await store.release_run(session_id="session", owner="writer")
    restored = AgentSession.from_history(
        row.event for row in await store.read_history(session_id="session")
    )
    assert restored.calls["call"].result == candidate


@pytest.mark.parametrize("fault", ["request", "receipt-time", "expired"])
async def test_staged_tool_results_require_a_matching_valid_receipt(tmp_path, fault):
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    deadline = datetime.now(UTC) + timedelta(minutes=5)
    candidate = await pending_call(store, "tool", expires_at=deadline)
    invalid = candidate.model_copy(
        update={
            "request": {"request_id": "wrong"},
            "receipt-time": {"received_at": None},
            "expired": {"received_at": deadline},
        }[fault]
    )
    with pytest.raises(ValueError, match="expired" if fault == "expired" else "pending dispatch"):
        await store.stage_result(
            session_id="session", owner="writer", lease_seconds=60, event=invalid
        )
    await store.release_run(session_id="session", owner="writer")


@pytest.mark.parametrize("outcome", ["succeeded", "unknown"])
async def test_unknown_receipts_are_stageable_but_not_final_facts(tmp_path, outcome):
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    candidate = (await pending_call(store, "tool")).model_copy(update={"outcome": outcome})
    assert (
        await store.stage_result(
            session_id="session", owner="writer", lease_seconds=60, event=candidate
        )
        == candidate
    )
    session = AgentSession.from_history(
        row.event for row in await store.read_history(session_id="session")
    )
    if outcome == "unknown":
        with pytest.raises(ValueError, match="uncertain receipt"):
            session.apply(candidate)
    else:
        assert session.apply(candidate).calls["call"].finished
    await store.release_run(session_id="session", owner="writer")


async def test_staged_model_output_cannot_reuse_reserved_tool_call_identities(tmp_path):
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    candidate = await pending_call(store, "model")
    invalid = candidate.model_copy(
        update={
            "tool_calls": (
                ToolCall(tool_call_id="duplicate", name="echo", arguments={}),
                ToolCall(tool_call_id="duplicate", name="echo", arguments={}),
            )
        }
    )
    with pytest.raises(ValueError, match="duplicate tool_call_id"):
        await store.stage_result(
            session_id="session", owner="writer", lease_seconds=60, event=invalid
        )
    assert (
        await store.pending_result(
            session_id="session", owner="writer", lease_seconds=60, operation_id="call"
        )
        is None
    )
    await store.stage_result(
        session_id="session", owner="writer", lease_seconds=60, event=candidate
    )
    await store.release_run(session_id="session", owner="writer")


@pytest.mark.parametrize("failure", ["before", "after", "readback", "mismatch"])
async def test_final_commit_errors_are_not_execution_failures(tmp_path, failure, caplog):
    published, attempts = [], []

    class Store(SqliteRuntimeStore):
        interrupted = False

        async def append(self, **kwargs):
            finalizing = any(
                isinstance(event, ModelCallFinishedEvent) for event in kwargs["events"]
            )
            if finalizing:
                attempts.append(tuple(event.event_type for event in kwargs["events"]))
            if finalizing and not self.interrupted:
                self.interrupted = True
                if failure in ("after", "mismatch"):
                    await super().append(**kwargs)
                raise OSError("append acknowledgement lost")
            return await super().append(**kwargs)

        async def read_history(self, **kwargs):
            if failure == "readback" and self.interrupted and kwargs.get("index", 0):
                raise RuntimeError("readback unavailable")
            rows = await super().read_history(**kwargs)
            if failure == "mismatch" and self.interrupted and kwargs.get("index", 0):
                return [
                    row.model_copy(
                        update={"event": row.event.model_copy(update={"content": "Different"})}
                    )
                    if isinstance(row.event, ModelCallFinishedEvent)
                    else row
                    for row in rows
                ]
            return rows

    class Provider:
        calls = 0

        async def complete(self, context):
            self.calls += 1
            return ModelCallFinishedEvent(
                session_id=context.session_id,
                operation_id=context.operation.operation_id,
                content="Done",
                input_tokens=3,
                response_id="original",
            )

    class Settlement:
        id, version, binding, phases = "settlement", "1", {}, ("after",)

        async def intercept(self, context):
            return Continue(events=(context.event("settled", {"units": 3}),))

    async def observe(envelope, call_next):
        published.append(envelope.event)
        await call_next(envelope)

    store, provider = Store(tmp_path / "runtime.db"), Provider()
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(
            Extension(
                id="settlement",
                version="1",
                model_call=CallContributions(interceptors=(Settlement(),)),
            ),
            Extension(id="observe", version="1", event_commit=(observe,)),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    if failure == "after":
        await runtime.run(session_id="session")
        assert "complete event batch is committed" in caplog.text
    else:
        with pytest.raises(OSError, match="append acknowledgement lost"):
            await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    call = next(iter(session.calls.values()))
    assert call.waits == ()
    assert len(attempts) == 1
    if failure in ("before", "readback"):
        assert not call.finished and not call.blocked
        assert session.extension_events == []
        assert "settled" not in [getattr(event, "name", "") for event in published]
        await runtime.run(session_id="session")
    elif failure == "mismatch":
        assert call.result.content == "Done"
        assert not any(isinstance(event, ModelCallFinishedEvent) for event in published)
    else:
        assert call.result.content == "Done" and call.result.input_tokens == 3
        assert call.result.response_id == "original"
        assert tuple(published) == session.history
    restored = await runtime.restore(session_id="session")
    assert restored.next_call() is None and provider.calls == 1
    if failure != "mismatch":
        assert len(restored.extension_events) == 1
        assert sum(isinstance(event, ModelCallFinishedEvent) for event in published) == 1


@pytest.mark.parametrize("committed", [False, True])
async def test_tool_final_commit_recovery_never_reexecutes_effects(tmp_path, committed):
    from test_event_runtime import Provider, effect_tool, model_result, requested_call

    effects = []

    class Store(SqliteRuntimeStore):
        interrupted = False

        async def append(self, **kwargs):
            finalizing = any(isinstance(event, ToolCallFinishedEvent) for event in kwargs["events"])
            if finalizing and not self.interrupted:
                self.interrupted = True
                if committed:
                    await super().append(**kwargs)
                raise OSError("tool commit acknowledgement lost")
            return await super().append(**kwargs)

    store = Store(tmp_path / "runtime.db")
    provider = Provider(requested_call("call"), model_result(content="Done"))
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(Extension(id="tools", version="1", tools=(effect_tool(effects),)),),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    if committed:
        await runtime.run(session_id="session")
    else:
        with pytest.raises(OSError, match="tool commit acknowledgement lost"):
            await runtime.run(session_id="session")
        call = (await runtime.restore(session_id="session")).active_call
        assert call.requested.operation_id == "call" and not call.blocked
        assert call.waits == ()
        await runtime.run(session_id="session")
    restored = await runtime.restore(session_id="session")
    assert restored.next_call() is None and effects == ["effect"]
    assert restored.calls["call"].result.outcome == "succeeded"
    assert (
        len([event for event in restored.history if isinstance(event, ToolCallFinishedEvent)]) == 1
    )
