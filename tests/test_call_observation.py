import asyncio
from pathlib import Path

import pytest

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.events import OperationCompletedEvent, ReasoningEvent, ToolCallFinishedEvent
from dura_agent.core.execution import CallObservationContext, LifecycleObserver
from dura_agent.core.model import ModelRequest, ModelResponse
from dura_agent.core.session.models import RunState
from dura_agent.core.tools.contracts import ToolCall
from dura_agent.extensions import Extension
from dura_agent.extensions.builtin.tools import builtin_tools_extension
from dura_agent.extensions.contracts import CallContributions
from dura_agent.runtime.observation import business_deadline, observe

KEY = {"session_id": "session"}


@pytest.mark.parametrize("phase", ["started", "completed"])
async def test_observation_timeout_does_not_consume_business_deadline(phase: str) -> None:
    trace: list[str] = []

    async def slow(*_: object) -> None:
        trace.append(f"{phase}:started")
        try:
            await asyncio.sleep(10)
        finally:
            trace.append(f"{phase}:finished")

    async def cancelled(_: str) -> None:
        trace.append("cancelled")

    async def terminal() -> str:
        trace.append("business")
        return "success"

    observer = LifecycleObserver(
        started=slow if phase == "started" else None,
        completed=slow if phase == "completed" else None,
        cancelled=cancelled,
    )
    async with business_deadline(0.02):
        result = await observe(
            terminal, context="context", observers=(observer, observer, observer)
        )
    assert result == "success"
    assert trace.count("cancelled") == 3
    assert trace.count(f"{phase}:finished") == 3
    assert trace.count("business") == 1


async def test_multiple_subdeadline_callbacks_do_not_accumulate_against_business() -> None:
    async def delayed(*_: object) -> None:
        await asyncio.sleep(0.015)

    async def terminal() -> str:
        await asyncio.sleep(0.015)
        return "success"

    observer = LifecycleObserver(started=delayed, completed=delayed)
    async with business_deadline(0.04):
        assert (
            await observe(terminal, context="context", observers=(observer, observer, observer))
            == "success"
        )


async def test_failed_callback_timeout_preserves_business_exception() -> None:
    cleaned = asyncio.Event()
    failure = LookupError("business failed")

    async def failed(_: str, error: Exception) -> None:
        assert error is not failure
        error.args = ("observer rewrite",)
        await asyncio.sleep(10)

    async def cancelled(_: str) -> None:
        cleaned.set()

    async def terminal() -> str:
        raise failure

    with pytest.raises(LookupError, match="business failed") as caught:
        async with business_deadline(0.02):
            await observe(
                terminal,
                context="context",
                observers=(LifecycleObserver(failed=failed, cancelled=cancelled),),
            )
    assert caught.value is failure
    assert cleaned.is_set()


@pytest.mark.parametrize("phase", ["started", "completed", "failed"])
async def test_callback_failure_cleans_up_without_overriding_business(phase: str) -> None:
    cleaned = asyncio.Event()

    async def broken(*_: object) -> None:
        raise RuntimeError("observation failed")

    async def cancelled(_: str) -> None:
        cleaned.set()

    async def terminal() -> str:
        if phase == "failed":
            raise LookupError("business failed")
        return "success"

    observer = LifecycleObserver(
        started=broken if phase == "started" else None,
        completed=broken if phase == "completed" else None,
        failed=broken if phase == "failed" else None,
        cancelled=cancelled,
    )
    if phase == "failed":
        with pytest.raises(LookupError, match="business failed"):
            await observe(terminal, context="context", observers=(observer,))
    else:
        assert await observe(terminal, context="context", observers=(observer,)) == "success"
    assert cleaned.is_set()


async def test_business_timeout_stays_failed_when_provider_swallows_cancellation() -> None:
    async def terminal() -> str:
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            return "too late"

    with pytest.raises(TimeoutError):
        async with business_deadline(0.01):
            await observe(terminal, context="context", observers=())


async def test_observer_raised_cancellation_cannot_cancel_success() -> None:
    cleaned = asyncio.Event()

    async def completed(_: str, result: str) -> None:
        raise asyncio.CancelledError("observer-local cancellation")

    async def cancelled(_: str) -> None:
        cleaned.set()

    async def terminal() -> str:
        return "success"

    assert (
        await observe(
            terminal,
            context="context",
            observers=(LifecycleObserver(completed=completed, cancelled=cancelled),),
        )
        == "success"
    )
    assert cleaned.is_set()


@pytest.mark.parametrize("phase", ["started", "completed"])
async def test_caller_cancellation_during_observation_releases_lease(
    tmp_path: Path, phase: str
) -> None:
    entered, cleanup_started, allow_cleanup, cleaned = (asyncio.Event() for _ in range(4))

    async def slow(*_: object) -> None:
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleanup_started.set()
            await allow_cleanup.wait()
            cleaned.set()

    observer = LifecycleObserver(
        started=slow if phase == "started" else None,
        completed=slow if phase == "completed" else None,
    )
    store = SqliteRuntimeStore(tmp_path / "cancelled-observer.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(),
        extensions=(
            builtin_tools_extension(enabled=("echo",)),
            Extension(
                id="cancelled-observer",
                version="1",
                model_call=CallContributions(observers=(observer,)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    running = asyncio.create_task(runtime.run(**KEY))
    try:
        await asyncio.wait_for(entered.wait(), 3)
        running.cancel()
        await asyncio.wait_for(cleanup_started.wait(), 3)
        running.cancel()
        await asyncio.sleep(0)
        assert not running.done()
        allow_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert cleaned.is_set()
        assert not any(
            isinstance(item.event, (ReasoningEvent, OperationCompletedEvent))
            for item in await runtime.history(**KEY)
        )
        assert await store.acquire_run(**KEY, owner="next-owner", lease_seconds=30)
        await store.release_run(**KEY, owner="next-owner")
    finally:
        allow_cleanup.set()
        if not running.done():
            running.cancel()
        await asyncio.gather(running, return_exceptions=True)


class Provider:
    def __init__(self) -> None:
        self.responses = iter(
            (
                ModelResponse(
                    content="call",
                    tool_calls=(
                        ToolCall(
                            tool_call_id="echo-call", name="echo", arguments={"text": "ORIGINAL"}
                        ),
                    ),
                ),
                ModelResponse(content="done"),
            )
        )

    async def complete(self, request: ModelRequest) -> ModelResponse:
        return next(self.responses)


async def test_slow_completed_observers_preserve_success_and_persisted_reasoning(
    tmp_path: Path,
) -> None:
    cleanups: list[str] = []

    async def slow(*_: object) -> None:
        await asyncio.sleep(1)

    async def cancelled(context: CallObservationContext) -> None:
        cleanups.append(context.operation.kind)

    observer = LifecycleObserver(completed=slow, cancelled=cancelled)
    store = SqliteRuntimeStore(tmp_path / "slow-observer.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(),
        extensions=(
            builtin_tools_extension(enabled=("echo",)),
            Extension(
                id="slow-observers",
                version="1",
                model_call=CallContributions(observers=(observer, observer)),
                tool_call=CallContributions(observers=(observer, observer)),
            ),
        ),
        operation_timeout_seconds=0.05,
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    events = [item.event for item in await runtime.history(**KEY)]
    assert [event.content for event in events if isinstance(event, ReasoningEvent)] == [
        "call",
        "done",
    ]
    assert all(
        event.outcome == "succeeded"
        for event in events
        if isinstance(event, OperationCompletedEvent)
    )
    assert cleanups == ["model", "model", "tool", "tool", "model", "model"]
    restored = await runtime.restore(**KEY)
    assert restored.active_operation is None
    assert (await runtime.run(**KEY)).state == RunState.IDLE


async def test_observers_cannot_mutate_persisted_calls_or_actual_tool_arguments(
    tmp_path: Path,
) -> None:
    snapshots: list[CallObservationContext] = []
    untouched: list[str] = []

    async def redact_result(context: CallObservationContext, result: ReasoningEvent) -> None:
        snapshots.append(context)
        if result.tool_calls:
            result.tool_calls[0].arguments["text"] = "REDACTED"

    async def inspect_result(context: CallObservationContext, result: ReasoningEvent) -> None:
        if result.tool_calls:
            untouched.append(str(result.tool_calls[0].arguments["text"]))

    async def redact_arguments(context: CallObservationContext) -> None:
        snapshots.append(context)
        context.operation.arguments["text"] = "REDACTED"

    store = SqliteRuntimeStore(tmp_path / "detached-observers.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(),
        extensions=(
            builtin_tools_extension(enabled=("echo",)),
            Extension(
                id="mutating-observers",
                version="1",
                model_call=CallContributions(
                    observers=(
                        LifecycleObserver(completed=inspect_result),
                        LifecycleObserver(completed=redact_result),
                    )
                ),
                tool_call=CallContributions(
                    observers=(LifecycleObserver(started=redact_arguments),)
                ),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    history = await runtime.history(**KEY)
    assert "REDACTED" not in repr(history)
    assert untouched == ["ORIGINAL"]
    assert snapshots and all(not hasattr(context, "session") for context in snapshots)
    assert all(context.event_id and context.attempt_id and context.run_id for context in snapshots)
    assert [
        item.event.result for item in history if isinstance(item.event, ToolCallFinishedEvent)
    ] == ["ORIGINAL"]
