import asyncio
import sqlite3
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from execution_helpers import confirmation_tool, model_result
from test_event_runtime import KEY, Provider, effect_tool, requested_call
from test_sqlite_scheduling import forbid_replay

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.session.events import ToolCallDispatchedEvent, ToolCallFinishedEvent
from dura_agent.extensions import Extension
from dura_agent.extensions.builtin.hitl import ApprovalConfig, ApprovalInterceptor
from dura_agent.extensions.contracts import CallContributions


def advance_store_clock(monkeypatch, now):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr("dura_agent.adapters.sqlite.store.datetime", Clock)


async def waiting_runtime(store, expires_at):
    calls = []
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(requested_call("call"), model_result(content="Done")),
        extensions=(
            Extension(
                id="permission",
                version="1",
                tools=(effect_tool(calls), confirmation_tool(expires_at)),
                tool_call=CallContributions(
                    interceptors=(
                        ApprovalInterceptor(config=ApprovalConfig(approval_tools=("effect",))),
                    )
                ),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    request = next(
        e.event
        for e in await runtime.history(**KEY)
        if isinstance(e.event, ToolCallDispatchedEvent)
    )
    response = dict(
        request_id=request.request.request_id,
        tool_call_id=request.tool_call_id,
        result={"approved": True},
    )
    return runtime, calls, request, response


async def test_expiration_wins_against_reply_delayed_before_enqueue(tmp_path, monkeypatch):
    enqueuing, resume = asyncio.Event(), asyncio.Event()

    class DelayedStore(SqliteRuntimeStore):
        async def enqueue(self, *, session_id, event):
            if isinstance(event, ToolCallFinishedEvent):
                enqueuing.set()
                await resume.wait()
            return await super().enqueue(session_id=session_id, event=event)

    store = DelayedStore(tmp_path / "runtime.db")
    expires_at = datetime.now(UTC) + timedelta(minutes=1)
    runtime, calls, request, response = await waiting_runtime(store, expires_at)
    submit = asyncio.create_task(runtime.submit_tool_result(**KEY, **response))
    try:
        await asyncio.wait_for(enqueuing.wait(), 2)
        advance_store_clock(monkeypatch, expires_at + timedelta(seconds=1))
        await runtime.run(**KEY)
        assert (await runtime.restore(**KEY)).next_operation() is None
    finally:
        resume.set()
    with pytest.raises(ValueError, match="different response"):
        await submit
    assert calls == []
    assert (
        await store.read_response(**KEY, request_id=response["request_id"])
    ).result == "tool call expired"
    history = await runtime.history(**KEY)
    await runtime.run_ready()
    assert await runtime.history(**KEY) == history
    session = await runtime.restore(**KEY)
    assert session.operations[request.operation_id].tool_result.result == "tool call expired"


async def test_accepted_reply_wins_when_worker_resumes_after_expiry(tmp_path, monkeypatch):
    promoting, resume = asyncio.Event(), asyncio.Event()

    class DelayedStore(SqliteRuntimeStore):
        delay = False

        async def pending_result(self, **kwargs):
            if self.delay:
                promoting.set()
                await resume.wait()
            return await super().pending_result(**kwargs)

    store = DelayedStore(tmp_path / "runtime.db")
    expires_at = datetime.now(UTC) + timedelta(minutes=1)
    runtime, calls, request, response = await waiting_runtime(store, expires_at)
    store.delay = True
    worker = asyncio.create_task(runtime.run(**KEY))
    try:
        await asyncio.wait_for(promoting.wait(), 2)
        accepted = await runtime.submit_tool_result(**KEY, **response)
        advance_store_clock(monkeypatch, expires_at + timedelta(seconds=1))
    finally:
        resume.set()
    assert await worker is None
    assert (await runtime.restore(**KEY)).next_operation() is None
    assert calls == ["effect"]
    duplicate = await runtime.submit_tool_result(**KEY, **response)
    assert not duplicate.created and duplicate.event == accepted.event
    session = await runtime.restore(**KEY)
    assert session.operations[request.operation_id].tool_result.result == {"approved": True}


async def test_store_rejects_expired_reply_even_with_forged_receipt_time(tmp_path, monkeypatch):
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    expires_at = datetime.now(UTC) + timedelta(minutes=1)
    _, _, _, response = await waiting_runtime(store, expires_at)
    advance_store_clock(monkeypatch, expires_at)
    with pytest.raises(ValueError, match="expired"):
        await store.enqueue(
            **KEY,
            event=ToolCallFinishedEvent(
                session_id="session",
                **response,
                outcome="succeeded",
                received_at=expires_at - timedelta(days=1),
            ),
        )
    assert await store.read_response(**KEY, request_id=response["request_id"]) is None


async def test_store_stamps_reply_and_rejects_conflicting_duplicates(tmp_path):
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    expires_at = datetime.now(UTC) + timedelta(minutes=1)
    _, _, request, response = await waiting_runtime(store, expires_at)
    before = datetime.now(UTC)
    event = ToolCallFinishedEvent(
        session_id="session",
        **response,
        outcome="succeeded",
        received_at=before - timedelta(days=1),
    )
    accepted = await store.enqueue(**KEY, event=event)
    assert accepted.event.received_at >= before
    assert accepted.event.operation_id == request.operation_id
    assert accepted.event.causation_id == request.event_id
    with pytest.raises(ValueError, match="different response"):
        await store.enqueue(**KEY, event=event.model_copy(update={"result": {"approved": False}}))
    duplicate = await store.enqueue(
        **KEY, event=event.model_copy(update={"received_at": expires_at})
    )
    assert not duplicate.created and duplicate.event == accepted.event


@pytest.mark.parametrize("reply", [True, False])
async def test_reply_and_expiration_transactions_never_restore_history(
    tmp_path, monkeypatch, reply
):
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    expires_at = datetime.now(UTC) + timedelta(minutes=1)
    _, _, request, response = await waiting_runtime(store, expires_at)
    await store.rebuild_scheduling_projection()
    read = forbid_replay(monkeypatch, store)
    assert await store.ready_sessions(limit=1) == []
    if reply:
        event = ToolCallFinishedEvent(session_id="session", **response, outcome="succeeded")
        result = await store.enqueue(**KEY, event=event)
        duplicate = await store.enqueue(**KEY, event=event)
        assert not duplicate.created and duplicate.event == result.event
        assert await store.ready_sessions(limit=1) == ["session"]
        await store.rebuild_scheduling_projection()
    advance_store_clock(monkeypatch, expires_at + timedelta(seconds=1))
    assert await store.acquire_run(**KEY, owner="worker", lease_seconds=60)
    event = await store.pending_result(
        **KEY, owner="worker", lease_seconds=60, operation_id=request.operation_id
    )
    assert event is not None and isinstance(event, ToolCallFinishedEvent)
    assert event.outcome == ("succeeded" if reply else "failed")
    if reply:
        assert event == result.event
    await store.release_run(**KEY, owner="worker")
    assert await store.ready_sessions(limit=1) == ["session"]
    assert read.await_count == 0


async def test_runtime_valid_and_duplicate_replies_never_restore_history(tmp_path, monkeypatch):
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime, _, request, response = await waiting_runtime(
        store, datetime.now(UTC) + timedelta(minutes=1)
    )
    next_index = (await runtime.restore(**KEY)).next_event_index
    read = forbid_replay(monkeypatch, store)
    restore = AsyncMock(side_effect=AssertionError("runtime.restore must not run"))
    monkeypatch.setattr(runtime, "restore", restore)
    accepted = await runtime.submit_tool_result(**KEY, **response, event_id="accepted")
    duplicate = await runtime.submit_tool_result(**KEY, **response, event_id="duplicate")
    assert accepted.created and accepted.event.event_id == "accepted"
    assert not duplicate.created and duplicate.event == accepted.event
    assert accepted.event.operation_id == request.operation_id
    assert accepted.event.causation_id == request.event_id
    assert await store.acquire_run(**KEY, owner="worker", lease_seconds=60)
    pending = await store.pending_result(
        **KEY, owner="worker", lease_seconds=60, operation_id=request.operation_id
    )
    assert pending == accepted.event
    await store.append(
        **KEY,
        owner="worker",
        lease_seconds=60,
        expected_next_index=next_index,
        events=[pending],
        consume_result=pending.event_id,
    )
    assert not (await runtime.submit_tool_result(**KEY, **response)).created
    with pytest.raises(ValueError, match="different response"):
        await runtime.submit_tool_result(**KEY, **{**response, "result": {"approved": False}})
    assert read.await_count == restore.await_count == 0


async def test_runtime_unknown_and_nonpending_replies_use_indexed_request_lookup(
    tmp_path, monkeypatch
):
    queries = []

    class TracedStore(SqliteRuntimeStore):
        @asynccontextmanager
        async def _connect(self):
            async with super()._connect() as connection:
                await connection.set_trace_callback(queries.append)
                yield connection

    database = tmp_path / "runtime.db"
    store = TracedStore(database)
    expires_at = datetime.now(UTC) + timedelta(minutes=1)
    runtime, _, _, response = await waiting_runtime(store, expires_at)
    read = forbid_replay(monkeypatch, store)
    restore = AsyncMock(side_effect=AssertionError("runtime.restore must not run"))
    monkeypatch.setattr(runtime, "restore", restore)
    queries.clear()
    with pytest.raises(LookupError, match="unknown request: unknown"):
        await runtime.submit_tool_result(**KEY, **{**response, "request_id": "unknown"})
    advance_store_clock(monkeypatch, expires_at + timedelta(seconds=1))
    assert await store.acquire_run(**KEY, owner="worker", lease_seconds=60)
    expired = await store.pending_result(
        **KEY, owner="worker", lease_seconds=60, operation_id=response["tool_call_id"]
    )
    assert expired is not None and expired.outcome == "failed"
    with pytest.raises(ValueError, match="different response"):
        await runtime.submit_tool_result(**KEY, **response)
    assert read.await_count == restore.await_count == 0
    lookups = [query for query in queries if "SELECT 1 FROM events" in query]
    assert len(lookups) == 1
    with sqlite3.connect(database) as connection:
        for query in lookups:
            plan = connection.execute("EXPLAIN QUERY PLAN " + query).fetchall()
            assert any("SEARCH" in row[3] and "events_request" in row[3] for row in plan)
