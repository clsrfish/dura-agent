import asyncio
import sqlite3
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import ClassVar
from unittest.mock import AsyncMock

import pytest
from test_event_runtime import KEY, Approval, Provider, effect_tool, requested_call
from test_sqlite_scheduling import forbid_replay

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.approval import ApprovalResponse, validate_approval
from dura_agent.core.events import (
    ApprovalExpiredEvent,
    ApprovalRequestedEvent,
    ApprovalResolvedEvent,
)
from dura_agent.core.execution import Continue, InterceptionPhase, InterceptorContext, Suspend
from dura_agent.core.model import ModelResponse
from dura_agent.core.session.models import RunState
from dura_agent.extensions import Extension
from dura_agent.extensions.contracts import CallContributions


class ExpiringApproval(Approval):
    phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

    def __init__(self, expires_at: datetime) -> None:
        self.expires_at = expires_at

    async def intercept(self, context: InterceptorContext) -> Continue | Suspend:
        if context.response is not None:
            assert context.request is not None
            validate_approval(context.request, context.response, now=context.responded_at)
            return Continue()
        decision = await super().intercept(context)
        if isinstance(decision, Suspend):
            return Suspend(
                request=decision.request.model_copy(update={"expires_at": self.expires_at})
            )
        return decision


def advance_store_clock(monkeypatch: pytest.MonkeyPatch, now: datetime) -> None:
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr("dura_agent.adapters.sqlite.store.datetime", Clock)


async def waiting_runtime(store: SqliteRuntimeStore, expires_at: datetime):
    calls: list[str] = []
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(requested_call("call"), ModelResponse(content="Done")),
        extensions=(
            Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),
            Extension(
                id="approval",
                version="1",
                tool_call=CallContributions(interceptors=(ExpiringApproval(expires_at),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    assert (await runtime.run(**KEY)).state == RunState.WAITING
    request = next(
        item.event
        for item in await runtime.history(**KEY)
        if isinstance(item.event, ApprovalRequestedEvent)
    )
    response = ApprovalResponse(
        request_id=request.request.request_id, actor_id="alice", approved=True
    )
    return runtime, calls, request, response


async def test_expiration_wins_against_reply_validated_before_enqueue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enqueuing = asyncio.Event()
    resume = asyncio.Event()

    class DelayedStore(SqliteRuntimeStore):
        async def enqueue(self, *, session_id, event):
            if isinstance(event, ApprovalResolvedEvent):
                enqueuing.set()
                await resume.wait()
            return await super().enqueue(session_id=session_id, event=event)

    store = DelayedStore(tmp_path / "runtime.db")
    expires_at = datetime.now(UTC) + timedelta(minutes=1)
    runtime, calls, _, response = await waiting_runtime(store, expires_at)
    submit = asyncio.create_task(runtime.submit_approval(**KEY, response=response))
    try:
        await asyncio.wait_for(enqueuing.wait(), 2)
        advance_store_clock(monkeypatch, expires_at + timedelta(seconds=1))
        assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    finally:
        resume.set()
    with pytest.raises(ValueError, match="no longer pending"):
        await submit
    assert calls == []
    assert await store.read_response(**KEY, request_id=response.request_id) is None
    assert await runtime.run_ready() == []
    history = await runtime.history(**KEY)
    assert any(isinstance(item.event, ApprovalExpiredEvent) for item in history)
    assert not any(isinstance(item.event, ApprovalResolvedEvent) for item in history)


async def test_accepted_reply_wins_when_worker_resumes_after_expiry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    promoting = asyncio.Event()
    resume = asyncio.Event()

    class DelayedStore(SqliteRuntimeStore):
        async def promote_next(self, **kwargs):
            if kwargs.get("request_id") is not None:
                promoting.set()
                await resume.wait()
            return await super().promote_next(**kwargs)

    store = DelayedStore(tmp_path / "runtime.db")
    expires_at = datetime.now(UTC) + timedelta(minutes=1)
    runtime, calls, _, response = await waiting_runtime(store, expires_at)
    worker = asyncio.create_task(runtime.run(**KEY))
    try:
        await asyncio.wait_for(promoting.wait(), 2)
        accepted = await runtime.submit_approval(**KEY, response=response)
        advance_store_clock(monkeypatch, expires_at + timedelta(seconds=1))
    finally:
        resume.set()
    assert (await worker).state == RunState.COMPLETED
    assert calls == ["effect"]
    duplicate = await runtime.submit_approval(**KEY, response=response)
    assert not duplicate.created and duplicate.event == accepted.event
    history = await runtime.history(**KEY)
    assert not any(isinstance(item.event, ApprovalExpiredEvent) for item in history)
    assert sum(isinstance(item.event, ApprovalResolvedEvent) for item in history) == 1


async def test_store_rejects_expired_reply_even_with_forged_receipt_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    expires_at = datetime.now(UTC) + timedelta(minutes=1)
    _, _, request, response = await waiting_runtime(store, expires_at)
    advance_store_clock(monkeypatch, expires_at)
    with pytest.raises(ValueError, match="expired"):
        await store.enqueue(
            **KEY,
            event=ApprovalResolvedEvent(
                session_id="session",
                response=response,
                operation_id=request.operation_id,
                received_at=expires_at - timedelta(days=1),
            ),
        )
    assert await store.read_response(**KEY, request_id=response.request_id) is None


async def test_store_stamps_reply_and_rejects_conflicting_duplicates(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    expires_at = datetime.now(UTC) + timedelta(minutes=1)
    _, _, request, response = await waiting_runtime(store, expires_at)
    before = datetime.now(UTC)
    accepted = await store.enqueue(
        **KEY,
        event=ApprovalResolvedEvent(
            session_id="session",
            response=response,
            operation_id="forged",
            received_at=before - timedelta(days=1),
        ),
    )
    assert isinstance(accepted.event, ApprovalResolvedEvent)
    assert accepted.event.received_at >= before
    assert accepted.event.operation_id == request.operation_id
    assert accepted.event.causation_id == request.event_id
    with pytest.raises(ValueError, match="different response"):
        await store.enqueue(
            **KEY,
            event=ApprovalResolvedEvent(
                session_id="session",
                response=response.model_copy(update={"approved": False}),
            ),
        )
    duplicate = await store.enqueue(
        **KEY,
        event=ApprovalResolvedEvent(
            session_id="session", response=response, received_at=expires_at
        ),
    )
    assert not duplicate.created and duplicate.event == accepted.event


@pytest.mark.parametrize("reply", [True, False])
async def test_reply_and_expiration_transactions_never_restore_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reply: bool
) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    expires_at = datetime.now(UTC) + timedelta(minutes=1)
    _, _, request, response = await waiting_runtime(store, expires_at)
    await store.rebuild_scheduling_projection()
    read = forbid_replay(monkeypatch, store)
    assert await store.ready_sessions(limit=1) == []
    if reply:
        result = await store.enqueue(
            **KEY,
            event=ApprovalResolvedEvent(session_id="session", response=response),
        )
        duplicate = await store.enqueue(
            **KEY,
            event=ApprovalResolvedEvent(session_id="session", response=response),
        )
        assert not duplicate.created and duplicate.event == result.event
        assert await store.ready_sessions(limit=1) == ["session"]
        await store.rebuild_scheduling_projection()
        assert await store.ready_sessions(limit=1) == ["session"]
    advance_store_clock(monkeypatch, expires_at + timedelta(seconds=1))
    assert await store.acquire_run(**KEY, owner="worker", lease_seconds=60)
    event = await store.promote_next(
        **KEY, owner="worker", lease_seconds=60, request_id=request.request.request_id
    )
    assert event is not None
    assert isinstance(event.event, ApprovalResolvedEvent if reply else ApprovalExpiredEvent)
    if reply:
        assert event.event == result.event
    await store.release_run(**KEY, owner="worker")
    assert await store.ready_sessions(limit=1) == ["session"]
    assert read.await_count == 0


async def test_runtime_valid_and_duplicate_replies_never_restore_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime, _, request, response = await waiting_runtime(
        store, datetime.now(UTC) + timedelta(minutes=1)
    )
    read = forbid_replay(monkeypatch, store)
    restore = AsyncMock(side_effect=AssertionError("runtime.restore must not run"))
    monkeypatch.setattr(runtime, "restore", restore)

    accepted = await runtime.submit_approval(**KEY, response=response, event_id="accepted")
    duplicate = await runtime.submit_approval(**KEY, response=response, event_id="duplicate")
    assert accepted.created and accepted.event.event_id == "accepted"
    assert not duplicate.created and duplicate.event == accepted.event
    assert accepted.event.operation_id == request.operation_id
    assert accepted.event.causation_id == request.event_id

    assert await store.acquire_run(**KEY, owner="worker", lease_seconds=60)
    promoted = await store.promote_next(
        **KEY, owner="worker", lease_seconds=60, request_id=response.request_id
    )
    assert promoted is not None and promoted.event == accepted.event
    repeated = await runtime.submit_approval(**KEY, response=response)
    assert not repeated.created and repeated.event == accepted.event
    with pytest.raises(ValueError, match="different response"):
        await runtime.submit_approval(
            **KEY, response=response.model_copy(update={"approved": False})
        )
    assert read.await_count == restore.await_count == 0


async def test_runtime_unknown_and_nonpending_replies_use_indexed_request_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
        await runtime.submit_approval(
            **KEY, response=response.model_copy(update={"request_id": "unknown"})
        )

    advance_store_clock(monkeypatch, expires_at + timedelta(seconds=1))
    assert await store.acquire_run(**KEY, owner="worker", lease_seconds=60)
    expired = await store.promote_next(
        **KEY, owner="worker", lease_seconds=60, request_id=response.request_id
    )
    assert expired is not None and isinstance(expired.event, ApprovalExpiredEvent)
    with pytest.raises(ValueError, match="no longer pending"):
        await runtime.submit_approval(**KEY, response=response)
    assert read.await_count == restore.await_count == 0
    lookups = [query for query in queries if "SELECT 1 FROM events" in query]
    assert len(lookups) == 2
    with sqlite3.connect(database) as connection:
        for query in lookups:
            plan = connection.execute("EXPLAIN QUERY PLAN " + query).fetchall()
            assert any("SEARCH" in row[3] and "events_request" in row[3] for row in plan)
