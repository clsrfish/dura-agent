import asyncio

import pytest

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.session.events import ModelCallFinishedEvent
from dura_agent.core.tools import ToolCall
from dura_agent.extensions import CallContributions, Extension
from dura_agent.runtime.storage import RunLeaseLostError


async def blocked_model(store, *, output=None, lease_seconds=60):
    class Provider:
        calls = 0

        async def complete(self, context):
            self.calls += 1
            return ModelCallFinishedEvent(
                session_id=context.session_id,
                operation_id=context.operation.operation_id,
                **(
                    output
                    or {
                        "content": "Received",
                        "input_tokens": 10,
                        "output_tokens": 3,
                        "response_model": "actual-model",
                        "response_id": "response",
                        "stop_reason": "stop",
                    }
                ),
            )

    class Settlement:
        id, version, binding, phases = "settlement", "1", {}, ("after",)

        async def intercept(self, context):
            raise RuntimeError("settlement unavailable")

    provider = Provider()
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        run_lease_seconds=lease_seconds,
        extensions=(
            Extension(
                id="settlement",
                version="1",
                model_call=CallContributions(interceptors=(Settlement(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    if output and output.get("stop_reason") in ("max_tokens", "length"):
        await runtime.run(session_id="session")
    else:
        with pytest.raises(RuntimeError, match="settlement unavailable"):
            await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    call = session.active_call
    async with store._connect() as connection:
        saved = await store._pending_result(connection, "session", call.requested.operation_id)
    assert saved is not None and call.blocked
    return runtime, provider, call, saved


@pytest.mark.parametrize("original", ["succeeded", "failed"])
async def test_reconciliation_cannot_replace_a_received_model_result(tmp_path, original):
    output = (
        {
            "content": "Received",
            "input_tokens": 10,
            "output_tokens": 3,
            "response_model": "actual-model",
            "response_id": "response",
            "tool_calls": (ToolCall(tool_call_id="tool", name="echo", arguments={"text": "kept"}),),
        }
        if original == "succeeded"
        else {"outcome": "failed", "error": "Provider rejected"}
    )
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime, provider, call, saved = await blocked_model(store, output=output)
    before = await runtime.history(session_id="session")
    for outcome, value in (
        ("failed" if original == "succeeded" else "succeeded", "replacement"),
        (original, "changed"),
    ):
        with pytest.raises(ValueError, match="cannot replace a received call result"):
            await runtime.resolve_operation(
                session_id="session",
                operation_id=call.requested.operation_id,
                outcome=outcome,
                result=value,
            )
        assert await runtime.history(session_id="session") == before
        async with store._connect() as connection:
            assert (
                await store._pending_result(connection, "session", call.requested.operation_id)
                == saved
            )
    await runtime.resolve_operation(
        session_id="session",
        operation_id=call.requested.operation_id,
        outcome=original,
        result=saved.content if original == "succeeded" else saved.error,
    )
    restored = await runtime.restore(session_id="session")
    assert restored.calls[call.requested.operation_id].result == saved
    assert provider.calls == 1
    async with store._connect() as connection:
        assert (
            await store._pending_result(connection, "session", call.requested.operation_id) is None
        )


@pytest.mark.parametrize("stop_reason", ["max_tokens", "length"])
@pytest.mark.parametrize("outcome", ["succeeded", "failed"])
async def test_truncated_output_still_allows_explicit_final_confirmation(
    tmp_path, stop_reason, outcome
):
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime, provider, call, _ = await blocked_model(
        store, output={"content": "Partial", "stop_reason": stop_reason}
    )
    await runtime.resolve_operation(
        session_id="session",
        operation_id=call.requested.operation_id,
        outcome=outcome,
        result="Confirmed",
    )
    result = (await runtime.restore(session_id="session")).calls[call.requested.operation_id].result
    assert result.outcome == outcome
    assert (result.content if outcome == "succeeded" else result.error) == "Confirmed"
    assert provider.calls == 1


class PausedResultStore(SqliteRuntimeStore):
    pause = False
    lose_lease = False

    def __init__(self, path):
        super().__init__(path)
        self.entered = asyncio.Event()
        self.proceed = asyncio.Event()
        self.renewed = asyncio.Event()
        self.renewals = 0

    async def pending_result(self, **kwargs):
        result = await super().pending_result(**kwargs)
        if self.pause:
            self.entered.set()
            await self.proceed.wait()
        return result

    async def renew_run(self, **kwargs):
        if self.pause:
            self.renewals += 1
            self.renewed.set()
            if self.lose_lease:
                return False
        return await super().renew_run(**kwargs)


async def test_reconciliation_renews_lease_during_slow_storage_read(tmp_path):
    store = PausedResultStore(tmp_path / "runtime.db")
    runtime, _, call, saved = await blocked_model(store, lease_seconds=1)
    store.pause = True
    task = asyncio.create_task(
        runtime.resolve_operation(
            session_id="session",
            operation_id=call.requested.operation_id,
            outcome="succeeded",
            result=saved.content,
        )
    )
    try:
        await asyncio.wait_for(store.entered.wait(), 3)
        await asyncio.wait_for(store.renewed.wait(), 3)
        await asyncio.sleep(1.2)
        assert not await store.acquire_run(session_id="session", owner="competing", lease_seconds=1)
    finally:
        store.proceed.set()
        await task
    assert store.renewals >= 2
    assert (await runtime.restore(session_id="session")).calls[
        call.requested.operation_id
    ].result == saved
    assert await store.acquire_run(session_id="session", owner="next", lease_seconds=60)
    await store.release_run(session_id="session", owner="next")


@pytest.mark.parametrize("interruption", ["cancel", "lease-loss", "heartbeat-error"])
async def test_reconciliation_cleans_heartbeat_and_preserves_pending_result(tmp_path, interruption):
    store = PausedResultStore(tmp_path / "runtime.db")
    runtime, _, call, saved = await blocked_model(store, lease_seconds=1)
    before = await runtime.history(session_id="session")
    store.pause = True
    if interruption == "lease-loss":
        store.lose_lease = True
    if interruption == "heartbeat-error":

        async def fail_renewal(**kwargs):
            store.renewals += 1
            store.renewed.set()
            raise RuntimeError("heartbeat offline")

        store.renew_run = fail_renewal
    task = asyncio.create_task(
        runtime.resolve_operation(
            session_id="session",
            operation_id=call.requested.operation_id,
            outcome="succeeded",
            result=saved.content,
        )
    )
    try:
        await asyncio.wait_for(store.entered.wait(), 3)
        if interruption == "cancel":
            task.cancel()
        else:
            await asyncio.wait_for(store.renewed.wait(), 3)
            store.proceed.set()
        with pytest.raises(
            asyncio.CancelledError if interruption == "cancel" else RunLeaseLostError
        ):
            await asyncio.wait_for(task, 3)
    finally:
        store.proceed.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert await runtime.history(session_id="session") == before
    async with store._connect() as connection:
        assert (
            await store._pending_result(connection, "session", call.requested.operation_id) == saved
        )
    count = store.renewals
    await asyncio.sleep(0.4)
    assert store.renewals == count
    assert await store.acquire_run(session_id="session", owner="next", lease_seconds=60)
    await store.release_run(session_id="session", owner="next")


@pytest.mark.parametrize("command", ["run", "resolve"])
async def test_session_commands_join_release_despite_repeated_cancellation(tmp_path, command):
    class CleanupStore(SqliteRuntimeStore):
        pause_release = False

        def __init__(self, path):
            super().__init__(path)
            self.releasing = asyncio.Event()
            self.proceed = asyncio.Event()

        async def release_run(self, **kwargs):
            if self.pause_release:
                self.releasing.set()
                await self.proceed.wait()
            await super().release_run(**kwargs)

    store = CleanupStore(tmp_path / "runtime.db")
    runtime, _, call, saved = await blocked_model(store)
    store.pause_release = True
    task = asyncio.create_task(
        runtime.run(session_id="session")
        if command == "run"
        else runtime.resolve_operation(
            session_id="session",
            operation_id=call.requested.operation_id,
            outcome="succeeded",
            result=saved.content,
        )
    )
    try:
        await asyncio.wait_for(store.releasing.wait(), 3)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        assert not await store.acquire_run(
            session_id="session", owner="too-early", lease_seconds=60
        )
    finally:
        store.proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
    result = (await runtime.restore(session_id="session")).calls[call.requested.operation_id].result
    assert result == (None if command == "run" else saved)
    assert await store.acquire_run(session_id="session", owner="next", lease_seconds=60)
    await store.release_run(session_id="session", owner="next")


async def test_reconciliation_release_error_does_not_mask_invalid_replacement(tmp_path, caplog):
    class FailingReleaseStore(SqliteRuntimeStore):
        fail_release = False

        async def release_run(self, **kwargs):
            await super().release_run(**kwargs)
            if self.fail_release:
                raise RuntimeError("release offline")

    store = FailingReleaseStore(tmp_path / "runtime.db")
    runtime, _, call, _ = await blocked_model(store)
    store.fail_release = True
    with pytest.raises(ValueError, match="cannot replace"):
        await runtime.resolve_operation(
            session_id="session",
            operation_id=call.requested.operation_id,
            outcome="failed",
            result="Replacement",
        )
    assert "run lease cleanup failed" in caplog.text
    assert "release offline" in caplog.text
    store.fail_release = False
    assert await store.acquire_run(session_id="session", owner="next", lease_seconds=60)
    await store.release_run(session_id="session", owner="next")
