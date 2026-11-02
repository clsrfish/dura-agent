import asyncio
import gc
import inspect
import threading
from collections.abc import AsyncIterator, Coroutine
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from pydantic import JsonValue
from tool_arguments import EmptyArguments

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.core.session.events import ModelCallFinishedEvent
from dura_agent.core.tools import ToolDefinition
from dura_agent.core.tools.contracts import ToolCall
from dura_agent.host import Environment, InProcessHost
from dura_agent.runtime._async import best_effort
from dura_agent.runtime.contracts import CallContext, OperationHandler, RunContext
from dura_agent.runtime.engine import AgentRuntime
from dura_agent.runtime.execution.handler import build_operation_handler
from dura_agent.runtime.storage import RunLeaseLostError
from dura_agent.runtime.tools import BoundTool, ToolRegistry
from dura_agent.runtime.tools.function import FunctionTool

KEY = {"session_id": "session"}
DEFINITION = ToolDefinition(
    name="next_tool",
    description="Must not run after cancellation.",
    input_schema={"type": "object"},
)


async def checkpoint() -> None:
    """Let cancellation traverse nested shield/join tasks without wall-clock sleeps."""
    for _ in range(6):
        barrier = asyncio.get_running_loop().create_future()
        asyncio.get_running_loop().call_soon(barrier.set_result, None)
        await barrier


async def reached(event: asyncio.Event) -> None:
    await asyncio.wait_for(event.wait(), 3)


class BlockingProvider:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cleanup_started = asyncio.Event()
        self.finish_cleanup = asyncio.Event()
        self.cleaned = asyncio.Event()
        self.closed = False
        self.trace: list[str] = []
        self.task: asyncio.Task[Any] | None = None

    async def complete(self, context: CallContext) -> ModelCallFinishedEvent:
        self.task = asyncio.current_task()
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            pass
        finally:
            self.trace.append("cleanup started")
            self.cleanup_started.set()
            await self.finish_cleanup.wait()
            assert not self.closed
            self.trace.append("cleanup finished")
            self.cleaned.set()
        # A callback may swallow cancellation and return executable output too late.
        return ModelCallFinishedEvent(
            session_id=context.session_id,
            operation_id=context.operation.operation_id,
            content="late success",
            tool_calls=(ToolCall(tool_call_id="late-call", name="next_tool", arguments={}),),
        )


async def make_runtime(
    tmp_path: Path,
    provider: BlockingProvider,
    tool_calls: list[dict[str, JsonValue]],
    *,
    timeout: float = 30,
) -> tuple[AgentRuntime, SqliteRuntimeStore]:
    store = SqliteRuntimeStore(tmp_path / "cleanup.db")
    runtime = AgentRuntime(
        store=store,
        operation_handler=build_operation_handler(
            provider=provider,
            tools=ToolRegistry(
                [
                    BoundTool.from_tool(
                        FunctionTool(
                            name=DEFINITION.name,
                            description=DEFINITION.description,
                            version=DEFINITION.version,
                            binding=DEFINITION.binding,
                            arguments_type=EmptyArguments,
                            function=tool_calls.append,
                        )
                    )
                ]
            ),
            tool_executions=store,
        ),
        operation_timeout_seconds=timeout,
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="hello")
    return runtime, store


async def assert_no_late_success(
    runtime: AgentRuntime, tool_calls: list[dict[str, JsonValue]]
) -> list[ModelCallFinishedEvent]:
    events = [envelope.event for envelope in await runtime.history(**KEY)]
    completed = [event for event in events if isinstance(event, ModelCallFinishedEvent)]
    assert all(event.outcome == "failed" and event.content is None for event in completed)
    assert tool_calls == []
    return completed


async def drain_provider(provider: BlockingProvider, running: asyncio.Task[Any]) -> None:
    provider.finish_cleanup.set()
    if not running.done():
        running.cancel()
    await asyncio.gather(running, return_exceptions=True)
    if provider.task is not None:
        await asyncio.gather(provider.task, return_exceptions=True)


@pytest.mark.parametrize("repeat_cancel", [False, True], ids=["cancel", "repeated-cancel"])
async def test_runtime_joins_provider_before_return_and_environment_close(
    tmp_path: Path, repeat_cancel: bool
) -> None:
    provider = BlockingProvider()
    tool_calls: list[dict[str, JsonValue]] = []
    runtime, store = await make_runtime(tmp_path, provider, tool_calls)

    @asynccontextmanager
    async def resources() -> AsyncIterator[Environment]:
        try:
            yield Environment(store=store, tool_executions=store, provider=provider)
        finally:
            provider.closed = True
            provider.trace.append("environment closed")

    async def application() -> None:
        async with InProcessHost(resources).environment():
            try:
                await runtime.run(**KEY)
            finally:
                provider.trace.append("run returned")

    running = asyncio.create_task(application())
    try:
        await reached(provider.started)
        running.cancel()
        await reached(provider.cleanup_started)
        if repeat_cancel:
            for _ in range(3):
                running.cancel()
                await checkpoint()
        assert not running.done()
        assert not provider.closed
        assert not provider.cleaned.is_set()
        assert provider.task is not None and provider.task.cancelling() == 1
        assert await assert_no_late_success(runtime, tool_calls) == []

        provider.finish_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(running, 3)
        assert provider.trace == [
            "cleanup started",
            "cleanup finished",
            "run returned",
            "environment closed",
        ]
        assert await assert_no_late_success(runtime, tool_calls) == []
    finally:
        await drain_provider(provider, running)


@pytest.mark.parametrize("cause", ["timeout", "lease-loss"])
async def test_runtime_joins_late_provider_without_persisting_or_dispatching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cause: str
) -> None:
    provider = BlockingProvider()
    tool_calls: list[dict[str, JsonValue]] = []
    runtime, _ = await make_runtime(
        tmp_path, provider, tool_calls, timeout=0.01 if cause == "timeout" else 30
    )
    lose_lease = asyncio.Event()

    async def renew_lease(*, lease_lost: asyncio.Event, **_: Any) -> None:
        await lose_lease.wait()
        lease_lost.set()

    monkeypatch.setattr(runtime, "_renew_lease", renew_lease)
    running = asyncio.create_task(runtime.run(**KEY))
    try:
        await reached(provider.started)
        if cause == "lease-loss":
            lose_lease.set()
        await reached(provider.cleanup_started)
        assert not running.done()
        assert not provider.cleaned.is_set()
        assert await assert_no_late_success(runtime, tool_calls) == []

        provider.finish_cleanup.set()
        expected_error = TimeoutError if cause == "timeout" else RunLeaseLostError
        with pytest.raises(expected_error):
            await asyncio.wait_for(running, 3)
        assert provider.cleaned.is_set()
        assert provider.task is not None and provider.task.done()
        completed = await assert_no_late_success(runtime, tool_calls)
        if cause == "timeout":
            assert len(completed) == 1
            assert "TimeoutError" in (completed[0].error or "")
        else:
            assert completed == []
    finally:
        await drain_provider(provider, running)


@pytest.mark.parametrize("cause", ["cancel", "timeout"])
async def test_run_wrapper_cleanup_finishes_before_run_continues(
    tmp_path: Path, cause: str
) -> None:
    started, cleanup_started, finish_cleanup, cleaned = (asyncio.Event() for _ in range(4))
    wrapper_task: asyncio.Task[Any] | None = None
    action_called = asyncio.Event()

    async def instrument(context: RunContext, call_next):
        nonlocal wrapper_task
        wrapper_task = asyncio.current_task()
        started.set()
        async with best_effort(
            "run instrumentation", timeout_seconds=0.01 if cause == "timeout" else 30
        ):
            try:
                await asyncio.Event().wait()
            finally:
                cleanup_started.set()
                await finish_cleanup.wait()
                cleaned.set()
        return await call_next(context)

    async def operation(context) -> ModelCallFinishedEvent:
        assert cleaned.is_set()
        action_called.set()
        return ModelCallFinishedEvent(
            session_id="session",
            operation_id=context.operation.operation_id,
            content="done",
        )

    runtime = AgentRuntime(
        store=SqliteRuntimeStore(tmp_path / "middleware.db"),
        operation_handler=OperationHandler(execute=operation),
        run_wrappers=(instrument,),
        operation_timeout_seconds=30,
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="hello")
    running = asyncio.create_task(runtime.run(**KEY))
    try:
        await reached(started)
        if cause == "cancel":
            running.cancel()
        await reached(cleanup_started)
        if cause == "cancel":
            running.cancel()
            await checkpoint()
        assert not running.done()
        assert not cleaned.is_set()
        assert not action_called.is_set()

        finish_cleanup.set()
        if cause == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(running, 3)
            assert not action_called.is_set()
        else:
            assert await asyncio.wait_for(running, 3) is None
            assert action_called.is_set()
        assert cleaned.is_set()
        assert wrapper_task is not None and wrapper_task.done()
    finally:
        finish_cleanup.set()
        if not running.done():
            running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        if wrapper_task is not None:
            await asyncio.gather(wrapper_task, return_exceptions=True)


@pytest.mark.parametrize("returns_awaitable", [False, True], ids=["value", "awaitable"])
async def test_cancelled_function_tool_joins_thread_and_disposes_awaitable(
    returns_awaitable: bool, recwarn: pytest.WarningsRecorder
) -> None:
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    worker_finished = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    returned: list[Coroutine[Any, Any, JsonValue]] = []
    awaited = asyncio.Event()

    async def result() -> JsonValue:
        awaited.set()
        return "done"

    def function(arguments: EmptyArguments) -> JsonValue | Coroutine[Any, Any, JsonValue]:
        loop.call_soon_threadsafe(started.set)
        try:
            if not release.wait(3):
                raise AssertionError("test failed to release worker thread")
            if returns_awaitable:
                coroutine = result()
                returned.append(coroutine)
                return coroutine
            return "done"
        finally:
            finished.set()
            loop.call_soon_threadsafe(worker_finished.set)

    tool = BoundTool.from_tool(
        FunctionTool(
            name=DEFINITION.name,
            description=DEFINITION.description,
            version=DEFINITION.version,
            binding=DEFINITION.binding,
            arguments_type=EmptyArguments,
            function=function,
        )
    )
    running = asyncio.create_task(tool.invoke({}))
    try:
        await reached(started)
        for _ in range(3):
            running.cancel()
            await checkpoint()
        assert not running.done()
        assert not finished.is_set()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(running, 3)
        assert finished.is_set()
        if returns_awaitable:
            assert len(returned) == 1
            assert inspect.getcoroutinestate(returned[0]) == inspect.CORO_CLOSED
            assert not awaited.is_set()
        returned.clear()
        gc.collect()
        assert not any("was never awaited" in str(warning.message) for warning in recwarn)

        assert await tool.invoke({}) == "done"
        assert awaited.is_set() == returns_awaitable
    finally:
        release.set()
        if not running.done():
            running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        await reached(worker_finished)
        for coroutine in returned:
            coroutine.close()
