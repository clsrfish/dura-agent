import asyncio
from copy import deepcopy
from pathlib import Path

import pytest
from execution_helpers import model_result

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.session.events import (
    CallAwaitingEvent,
    ModelCallFinishedEvent,
    ToolCallFinishedEvent,
)
from dura_agent.core.tools.contracts import ToolCall
from dura_agent.extensions import CallContributions, Extension
from dura_agent.extensions.builtin.tools import builtin_tools_extension
from dura_agent.runtime._async import best_effort, business_deadline
from dura_agent.runtime.contracts import CallContext
from dura_agent.runtime.pipeline import compose_pipeline

KEY = {"session_id": "session"}


@pytest.mark.parametrize("phase", ["before", "after"])
async def test_side_effect_timeout_does_not_consume_business_deadline(phase: str) -> None:
    trace = []

    async def slow():
        try:
            await asyncio.sleep(10)
        finally:
            trace.append("cleaned")

    async def instrument(context, call_next):
        if phase == "before":
            async with best_effort("slow instrumentation"):
                await slow()
        result = await call_next(context)
        if phase == "after":
            async with best_effort("slow instrumentation"):
                await slow()
        return result

    async def terminal(context):
        trace.append("business")
        return "success"

    async with business_deadline(0.02):
        assert await compose_pipeline(terminal, (instrument,) * 3)(None) == "success"
    assert trace.count("cleaned") == 3
    assert trace.count("business") == 1


async def test_multiple_subdeadline_side_effects_do_not_accumulate_against_business() -> None:
    async def instrument(context, call_next):
        async with best_effort("before"):
            await asyncio.sleep(0.015)
        result = await call_next(context)
        async with best_effort("after"):
            await asyncio.sleep(0.015)
        return result

    async def terminal(context):
        await asyncio.sleep(0.015)
        return "success"

    async with business_deadline(0.04):
        assert await compose_pipeline(terminal, (instrument,) * 3)(None) == "success"


async def test_failed_instrumentation_preserves_business_exception() -> None:
    cleaned = asyncio.Event()
    failure = LookupError("business failed")

    async def instrument(context, call_next):
        try:
            return await call_next(context)
        except Exception as error:
            async with best_effort("failure reporting"):
                snapshot = deepcopy(error)
                snapshot.args = ("redacted",)
                try:
                    await asyncio.sleep(10)
                finally:
                    cleaned.set()
            raise

    async def terminal(context):
        raise failure

    with pytest.raises(LookupError, match="business failed") as caught:
        async with business_deadline(0.02):
            await compose_pipeline(terminal, (instrument,))(None)
    assert caught.value is failure
    assert cleaned.is_set()


@pytest.mark.parametrize("phase", ["before", "after", "failure"])
async def test_side_effect_failure_runs_wrapper_cleanup_without_overriding_execution(
    phase: str,
) -> None:
    cleaned = asyncio.Event()

    async def broken():
        raise RuntimeError("instrumentation failed")

    async def instrument(context, call_next):
        try:
            if phase == "before":
                async with best_effort("before"):
                    await broken()
            try:
                result = await call_next(context)
            except LookupError:
                async with best_effort("failure"):
                    await broken()
                raise
            if phase == "after":
                async with best_effort("after"):
                    await broken()
            return result
        finally:
            cleaned.set()

    async def terminal(context):
        if phase == "failure":
            raise LookupError("business failed")
        return "success"

    pipeline = compose_pipeline(terminal, (instrument,))
    if phase == "failure":
        with pytest.raises(LookupError, match="business failed"):
            await pipeline(None)
    else:
        assert await pipeline(None) == "success"
    assert cleaned.is_set()


async def test_business_timeout_stays_failed_when_provider_swallows_cancellation() -> None:
    async def terminal(context):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            return "too late"

    with pytest.raises(TimeoutError):
        async with business_deadline(0.01):
            await compose_pipeline(terminal, ())(None)


async def test_side_effect_local_cancellation_cannot_cancel_success() -> None:
    async def instrument(context, call_next):
        result = await call_next(context)
        async with best_effort("completion"):
            raise asyncio.CancelledError("instrumentation-local cancellation")
        return result

    async def terminal(context):
        return "success"

    assert await compose_pipeline(terminal, (instrument,))(None) == "success"


@pytest.mark.parametrize("phase", ["before", "after"])
async def test_caller_cancellation_during_side_effect_joins_cleanup_and_releases_lease(
    tmp_path: Path, phase: str
) -> None:
    entered, cleanup_started, allow_cleanup, cleaned = (asyncio.Event() for _ in range(4))

    async def slow():
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleanup_started.set()
            await allow_cleanup.wait()
            cleaned.set()

    async def instrument(context, call_next):
        if phase == "before":
            async with best_effort("before"):
                await slow()
        result = await call_next(context)
        if phase == "after":
            async with best_effort("after"):
                await slow()
        return result

    store = SqliteRuntimeStore(tmp_path / "cancelled-middleware.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(),
        extensions=(
            builtin_tools_extension(enabled=("echo",)),
            Extension(
                id="instrumentation",
                version="1",
                model_call=CallContributions(wrappers=(instrument,)),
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
            isinstance(item.event, (ModelCallFinishedEvent, CallAwaitingEvent))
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
                model_result(
                    content="call",
                    tool_calls=(
                        ToolCall(
                            tool_call_id="echo-call", name="echo", arguments={"text": "ORIGINAL"}
                        ),
                    ),
                ),
                model_result(content="done"),
            )
        )

    async def complete(self, context: CallContext) -> ModelCallFinishedEvent:
        return next(self.responses).model_copy(
            update={
                "session_id": context.session_id,
                "operation_id": context.operation.operation_id,
            }
        )


async def test_slow_completion_instrumentation_preserves_persisted_success(tmp_path: Path) -> None:
    cleanups = []

    async def instrument(context, call_next):
        result = await call_next(context)
        async with best_effort("slow completion"):
            try:
                await asyncio.sleep(1)
            finally:
                cleanups.append(context.operation.kind)
        return result

    store = SqliteRuntimeStore(tmp_path / "slow-middleware.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(),
        extensions=(
            builtin_tools_extension(enabled=("echo",)),
            Extension(
                id="instrumentation",
                version="1",
                model_call=CallContributions(wrappers=(instrument, instrument)),
                tool_call=CallContributions(wrappers=(instrument, instrument)),
            ),
        ),
        operation_timeout_seconds=0.05,
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    events = [item.event for item in await runtime.history(**KEY)]
    assert [event.content for event in events if isinstance(event, ModelCallFinishedEvent)] == [
        "call",
        "done",
    ]
    assert [event.result for event in events if isinstance(event, ToolCallFinishedEvent)] == [
        "ORIGINAL"
    ]
    assert not any(
        isinstance(event, CallAwaitingEvent) and event.error is not None for event in events
    )
    assert cleanups == ["model", "model", "tool", "tool", "model", "model"]
    assert (await runtime.restore(**KEY)).active_call is None
    await runtime.run(**KEY)
    assert [item.event for item in await runtime.history(**KEY)] == events
