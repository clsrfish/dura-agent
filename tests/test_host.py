import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.events import InputRequestedEvent, ToolCall
from dura_agent.core.hooks.tool_call import ToolCallExtensionPoint
from dura_agent.core.interaction import InputResponse
from dura_agent.core.messages import ModelMessage
from dura_agent.core.ports.model import ModelResponse
from dura_agent.core.runs import RunState
from dura_agent.core.tools import ToolDefinition
from dura_agent.extensions.builtin.hitl import ApprovalConfig, ApprovalInterceptor
from dura_agent.extensions.builtin.tools import built_in_tools
from dura_agent.extensions.contracts import Extension
from dura_agent.host import Environment, EnvironmentFactory, Host, InProcessHost
from dura_agent.runtime import AgentRuntime

KEY = {"session_id": "session", "agent_id": "agent"}


class Provider:
    def __init__(self, *responses: ModelResponse) -> None:
        self.responses = iter(responses or (ModelResponse(content="done"),))
        self.calls = 0
        self.closed = False

    async def complete(
        self, messages: Sequence[ModelMessage], tools: Sequence[ToolDefinition]
    ) -> ModelResponse:
        assert not self.closed
        self.calls += 1
        return next(self.responses)


def factory(store: SqliteRuntimeStore, provider: Provider, trace: list[str]) -> EnvironmentFactory:
    @asynccontextmanager
    async def resources() -> AsyncIterator[Environment]:
        trace.append("open")
        try:
            yield Environment(repository=store, tool_executions=store, provider=provider)
        finally:
            provider.closed = True
            trace.append("close")

    return resources


def assemble(environment: Environment, *, extensions: Sequence[Extension] = ()) -> AgentRuntime:
    return create_runtime(
        repository=environment.repository,
        tool_executions=environment.tool_executions,
        provider=environment.provider,
        extensions=(
            Extension(id="test_tools", version="1", tools=tuple(built_in_tools(enabled=("echo",)))),
            *extensions,
        ),
    )


async def test_host_only_provisions_dependencies_without_initializing_runtime(
    tmp_path: Path,
) -> None:
    trace: list[str] = []
    provider = Provider()
    database = tmp_path / "host.db"
    store = SqliteRuntimeStore(database)
    host: Host = InProcessHost(factory(store, provider, trace))
    scope = host.environment()
    assert trace == [] and not database.exists()
    async with scope as environment:
        assert environment.provider is provider
        assert environment.repository is environment.tool_executions is store
        assert trace == ["open"]
        assert not database.exists()
        assert provider.calls == 0
    assert trace == ["open", "close"]
    assert provider.closed


async def test_execution_is_explicitly_assembled_outside_host(tmp_path: Path) -> None:
    trace: list[str] = []
    provider = Provider()
    store = SqliteRuntimeStore(tmp_path / "host.db")
    async with InProcessHost(factory(store, provider, trace)).environment() as environment:
        runtime = assemble(environment)
        await runtime.initialize()
        first = await runtime.submit_message(**KEY, content="hello", event_id="input")
        duplicate = await runtime.submit_message(**KEY, content="hello", event_id="input")
        assert first.created and not duplicate.created
        assert provider.calls == 0
        assert (await runtime.run(**KEY)).state == RunState.COMPLETED
        assert any(item.event.event_type == "reasoning" for item in await runtime.history(**KEY))
    assert provider.calls == 1
    assert trace == ["open", "close"]


def test_host_exposes_no_runtime_or_scheduler_api(tmp_path: Path) -> None:
    host = InProcessHost(factory(SqliteRuntimeStore(tmp_path / "host.db"), Provider(), []))
    assert {name for name in dir(host) if not name.startswith("_")} == {"environment"}
    with pytest.raises(TypeError, match="max_concurrency"):
        InProcessHost(
            factory(SqliteRuntimeStore(tmp_path / "host.db"), Provider(), []),
            max_concurrency=2,  # type: ignore[call-arg]
        )


async def test_each_environment_scope_uses_a_fresh_factory(tmp_path: Path) -> None:
    providers: list[Provider] = []

    @asynccontextmanager
    async def resources() -> AsyncIterator[Environment]:
        provider = Provider()
        providers.append(provider)
        store = SqliteRuntimeStore(tmp_path / "host.db")
        try:
            yield Environment(repository=store, tool_executions=store, provider=provider)
        finally:
            provider.closed = True

    host = InProcessHost(resources)
    async with host.environment():
        assert len(providers) == 1 and not providers[0].closed
    async with host.environment():
        assert providers[0].closed and not providers[1].closed
    assert all(provider.closed for provider in providers)


async def test_environment_resource_errors_propagate(tmp_path: Path) -> None:
    trace: list[str] = []

    @asynccontextmanager
    async def broken_resources() -> AsyncIterator[Environment]:
        try:
            trace.append("open")
            raise RuntimeError("client connection failed")
            yield  # pragma: no cover
        finally:
            trace.append("close")

    with pytest.raises(RuntimeError, match="client connection failed"):
        async with InProcessHost(broken_resources).environment():
            pytest.fail("failed resource assembly cannot yield an environment")
    assert trace == ["open", "close"]

    @asynccontextmanager
    async def broken_cleanup() -> AsyncIterator[Environment]:
        store = SqliteRuntimeStore(tmp_path / "host.db")
        try:
            yield Environment(repository=store, tool_executions=store, provider=Provider())
        finally:
            raise RuntimeError("client close failed")

    with pytest.raises(RuntimeError, match="client close failed"):
        async with InProcessHost(broken_cleanup).environment():
            pass


async def test_body_exception_reaches_environment_context(tmp_path: Path) -> None:
    observed: list[str] = []

    @asynccontextmanager
    async def resources() -> AsyncIterator[Environment]:
        store = SqliteRuntimeStore(tmp_path / "host.db")
        try:
            yield Environment(repository=store, tool_executions=store, provider=Provider())
        except ValueError as error:
            observed.append(str(error))
            raise
        finally:
            observed.append("closed")

    with pytest.raises(ValueError, match="body failed"):
        async with InProcessHost(resources).environment():
            raise ValueError("body failed")
    assert observed == ["body failed", "closed"]


async def test_cancellation_runs_environment_cleanup(tmp_path: Path) -> None:
    entered, cleanup_started, finish_cleanup, closed = (asyncio.Event() for _ in range(4))

    @asynccontextmanager
    async def resources() -> AsyncIterator[Environment]:
        store = SqliteRuntimeStore(tmp_path / "host.db")
        try:
            yield Environment(repository=store, tool_executions=store, provider=Provider())
        finally:
            cleanup_started.set()
            await finish_cleanup.wait()
            closed.set()

    async def application() -> None:
        async with InProcessHost(resources).environment():
            entered.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(application())
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    await asyncio.wait_for(cleanup_started.wait(), 2)
    assert not task.done() and not closed.is_set()
    finish_cleanup.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set()


async def test_application_owns_task_lifetime_inside_environment(tmp_path: Path) -> None:
    provider = Provider(ModelResponse(content="one"), ModelResponse(content="two"))
    store = SqliteRuntimeStore(tmp_path / "host.db")
    trace: list[str] = []
    async with InProcessHost(factory(store, provider, trace)).environment() as environment:
        runtime = assemble(environment)
        await runtime.initialize()
        for session_id in ("one", "two"):
            await runtime.submit_message(session_id=session_id, agent_id="agent", content="hello")
        async with asyncio.TaskGroup() as tasks:
            runs = [
                tasks.create_task(runtime.run(session_id=session_id, agent_id="agent"))
                for session_id in ("one", "two")
            ]
        assert all(task.result().state == RunState.COMPLETED for task in runs)
        assert not provider.closed
    assert provider.closed and provider.calls == 2


async def test_new_environment_resumes_approval_without_host_state(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "host.db")
    extensions = (
        Extension(
            id="hitl",
            version="1",
            tool_call=ToolCallExtensionPoint(
                interceptors=(
                    ApprovalInterceptor(
                        config=ApprovalConfig(
                            approval_tools=("echo",), allowed_actors=("operator",)
                        )
                    ),
                )
            ),
        ),
    )
    provider = Provider(
        ModelResponse(
            content="",
            tool_calls=(ToolCall(tool_call_id="echo-1", name="echo", arguments={"text": "ok"}),),
        )
    )
    async with InProcessHost(factory(store, provider, [])).environment() as environment:
        runtime = assemble(environment, extensions=extensions)
        await runtime.initialize()
        await runtime.submit_message(**KEY, content="echo")
        assert (await runtime.run(**KEY)).state == RunState.WAITING
        history = await runtime.history(**KEY)
        request = next(
            item.event.request for item in history if isinstance(item.event, InputRequestedEvent)
        )
    resumed_provider = Provider()
    async with InProcessHost(
        factory(SqliteRuntimeStore(tmp_path / "host.db"), resumed_provider, [])
    ).environment() as environment:
        runtime = assemble(environment, extensions=extensions)
        await runtime.initialize()
        assert await runtime.history(**KEY) == history
        assert resumed_provider.calls == 0
        response = InputResponse(request_id=request.request_id, actor_id="operator", value=True)
        assert (await runtime.submit_response(**KEY, response=response)).created
        assert not (await runtime.submit_response(**KEY, response=response)).created
        assert [item.outcome.state for item in await runtime.run_ready()] == [RunState.COMPLETED]
