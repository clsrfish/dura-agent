import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from test_event_runtime import KEY, Approval, Provider, effect_tool, requested_call

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.events import (
    InputExpiredEvent,
    InputReceivedEvent,
    InputRequestedEvent,
)
from dura_agent.core.hooks.tool_call import ToolCallExtensionPoint
from dura_agent.core.interaction import InputResponse, validate_response
from dura_agent.core.interception import Continue, InterceptorContext, Suspend
from dura_agent.core.ports.model import ModelResponse
from dura_agent.core.runs import RunState
from dura_agent.extensions import Extension


class ExpiringApproval(Approval):
    def __init__(self, expires_at: datetime) -> None:
        self.expires_at = expires_at

    async def intercept(self, context: InterceptorContext) -> Continue | Suspend:
        if context.response is not None:
            assert context.request is not None
            validate_response(context.request, context.response, now=context.responded_at)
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
        repository=store,
        tool_executions=store,
        provider=Provider(requested_call("call"), ModelResponse(content="Done")),
        extensions=(
            Extension(id="test_tools", version="1", tools=(effect_tool(calls),)),
            Extension(
                id="approval",
                version="1",
                tool_call=ToolCallExtensionPoint(interceptors=(ExpiringApproval(expires_at),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    assert (await runtime.run(**KEY)).state == RunState.WAITING
    request = next(
        item.event
        for item in await runtime.history(**KEY)
        if isinstance(item.event, InputRequestedEvent)
    )
    response = InputResponse(request_id=request.request.request_id, actor_id="alice", value=True)
    return runtime, calls, request, response


async def test_expiration_wins_against_reply_validated_before_enqueue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enqueuing = asyncio.Event()
    resume = asyncio.Event()

    class DelayedStore(SqliteRuntimeStore):
        async def enqueue(self, *, session_id, agent_id, event):
            if isinstance(event, InputReceivedEvent):
                enqueuing.set()
                await resume.wait()
            return await super().enqueue(session_id=session_id, agent_id=agent_id, event=event)

    store = DelayedStore(tmp_path / "runtime.db")
    expires_at = datetime.now(UTC) + timedelta(minutes=1)
    runtime, calls, _, response = await waiting_runtime(store, expires_at)
    submit = asyncio.create_task(runtime.submit_response(**KEY, response=response))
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
    assert any(isinstance(item.event, InputExpiredEvent) for item in history)
    assert not any(isinstance(item.event, InputReceivedEvent) for item in history)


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
        accepted = await runtime.submit_response(**KEY, response=response)
        advance_store_clock(monkeypatch, expires_at + timedelta(seconds=1))
    finally:
        resume.set()
    assert (await worker).state == RunState.COMPLETED
    assert calls == ["effect"]
    duplicate = await runtime.submit_response(**KEY, response=response)
    assert not duplicate.created and duplicate.event == accepted.event
    history = await runtime.history(**KEY)
    assert not any(isinstance(item.event, InputExpiredEvent) for item in history)
    assert sum(isinstance(item.event, InputReceivedEvent) for item in history) == 1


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
            event=InputReceivedEvent(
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
        event=InputReceivedEvent(
            response=response,
            operation_id="forged",
            received_at=before - timedelta(days=1),
        ),
    )
    assert isinstance(accepted.event, InputReceivedEvent)
    assert accepted.event.received_at >= before
    assert accepted.event.operation_id == request.operation_id
    assert accepted.event.causation_id == request.event_id
    with pytest.raises(ValueError, match="different response"):
        await store.enqueue(
            **KEY,
            event=InputReceivedEvent(response=response.model_copy(update={"value": False})),
        )
    duplicate = await store.enqueue(
        **KEY, event=InputReceivedEvent(response=response, received_at=expires_at)
    )
    assert not duplicate.created and duplicate.event == accepted.event
