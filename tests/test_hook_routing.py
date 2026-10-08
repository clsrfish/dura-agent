from pathlib import Path

import pytest
from test_event_runtime import KEY, Provider, effect_tool, requested_call

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.events import (
    InputRequestedEvent,
    InterceptionPassedEvent,
    OperationStartedEvent,
)
from dura_agent.core.hooks.event_commit import EventCommitExtensionPoint
from dura_agent.core.hooks.model_call import ModelCallExtensionPoint
from dura_agent.core.hooks.run import RunExtensionPoint
from dura_agent.core.hooks.tool_call import ToolCallExtensionPoint
from dura_agent.core.interaction import InputRequest, InputResponse, validate_response
from dura_agent.core.interception import Continue, Reject, Suspend
from dura_agent.core.pipeline import LifecycleObserver
from dura_agent.core.ports.model import ModelResponse
from dura_agent.core.runs import RunState
from dura_agent.core.tools import ToolRegistry
from dura_agent.extensions import Extension
from dura_agent.runtime.execution.handler import build_operation_handler


class Probe:
    id = "shared-policy"
    version = "1"

    @property
    def binding(self):
        return {}

    def __init__(self, trace, expected):
        self.trace = trace
        self.expected = expected

    async def intercept(self, context):
        assert context.operation.kind == self.expected
        self.trace.append(f"{self.expected}:intercept")
        return Continue()


async def test_hook_routing_order_and_scoped_ids(tmp_path: Path) -> None:
    trace = []
    committed = []

    async def model_wrapper(context, call_next):
        trace.append("model:before")
        result = await call_next(context)
        trace.append("model:after")
        return result

    async def tool_wrapper(context, call_next):
        trace.append("tool:before")
        result = await call_next(context)
        trace.append("tool:after")
        return result

    async def run_started(context):
        trace.append("run:start")

    async def run_completed(context, result):
        trace.append("run:end")

    async def observed(event):
        committed.append(event.event.event_id)

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    effects = []
    runtime = create_runtime(
        repository=store,
        tool_executions=store,
        provider=Provider(requested_call("call"), ModelResponse(content="Done")),
        extensions=(
            Extension(
                id="policy",
                version="1",
                tools=(effect_tool(effects),),
                model_call=ModelCallExtensionPoint(
                    interceptors=(Probe(trace, "model"),), control_wrappers=(model_wrapper,)
                ),
                tool_call=ToolCallExtensionPoint(
                    interceptors=(Probe(trace, "tool"),), control_wrappers=(tool_wrapper,)
                ),
                run=RunExtensionPoint(
                    observers=(LifecycleObserver(started=run_started, completed=run_completed),)
                ),
                event_commit=EventCommitExtensionPoint(observers=(observed,)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    assert trace == [
        "run:start",
        "model:intercept",
        "model:before",
        "model:after",
        "tool:intercept",
        "tool:before",
        "tool:after",
        "model:intercept",
        "model:before",
        "model:after",
        "run:end",
    ]
    assert effects == ["effect"]
    history = await runtime.history(**KEY)
    assert committed == [item.event.event_id for item in history]
    session = await runtime.restore(**KEY)
    assert len(trace) == 11
    assert session.metadata["runtime.interceptors"] == [
        {"hook": hook, "id": "shared-policy", "version": "1", "config": {}}
        for hook in ("model_call", "tool_call")
    ]
    passed = [item.event for item in history if isinstance(item.event, InterceptionPassedEvent)]
    assert len(passed) == 3
    assert {item.interceptor_id for item in passed} == {"shared-policy"}


@pytest.mark.parametrize("hook", ["model_call", "tool_call"])
async def test_hook_suspension_resumes_before_local_call_after_restart(
    tmp_path: Path, hook
) -> None:
    trace = []
    effects = []

    class Gate:
        id = "gate"
        version = "1"

        @property
        def binding(self):
            return {}

        async def intercept(self, context):
            trace.append(f"gate:{context.operation.kind}")
            assert f"{context.operation.kind}_call" == hook
            if context.response is not None:
                validate_response(context.request, context.response, now=context.responded_at)
                return Continue()
            return Suspend(
                request=InputRequest(
                    kind="approval",
                    prompt="Approve operation?",
                    input_schema={"type": "boolean"},
                    allowed_actors=("operator",),
                )
            )

    async def wrap(context, call_next):
        trace.append("execute")
        return await call_next(context)

    point = (
        ModelCallExtensionPoint(interceptors=(Gate(),), control_wrappers=(wrap,))
        if hook == "model_call"
        else ToolCallExtensionPoint(interceptors=(Gate(),), control_wrappers=(wrap,))
    )
    extension = Extension(id="gate", version="1", **{hook: point})
    database = tmp_path / "runtime.db"

    def assemble(provider):
        store = SqliteRuntimeStore(database)
        return create_runtime(
            repository=store,
            tool_executions=store,
            provider=provider,
            extensions=(
                extension,
                Extension(id="tools", version="1", tools=(effect_tool(effects),)),
            ),
        )

    first = assemble(Provider() if hook == "model_call" else Provider(requested_call("call")))
    await first.initialize()
    await first.submit_message(**KEY, content="Run")
    assert (await first.run(**KEY)).state == RunState.WAITING
    assert trace == [f"gate:{hook.removesuffix('_call')}"]
    assert effects == []
    history = await first.history(**KEY)
    requested = next(item.event for item in history if isinstance(item.event, InputRequestedEvent))
    assert not any(
        isinstance(item.event, OperationStartedEvent)
        and item.event.operation_id == requested.operation_id
        for item in history
    )
    resumed = assemble(Provider(ModelResponse(content="Done")))
    await resumed.restore(**KEY)
    assert len(trace) == 1
    await resumed.submit_response(
        **KEY,
        response=InputResponse(
            request_id=requested.request.request_id, actor_id="operator", value=True
        ),
    )
    assert (await resumed.run(**KEY)).state == RunState.COMPLETED
    assert trace == [f"gate:{hook.removesuffix('_call')}"] * 2 + ["execute"]
    assert effects == (["effect"] if hook == "tool_call" else [])
    assert (
        len(
            [
                item
                for item in await resumed.history(**KEY)
                if isinstance(item.event, InputRequestedEvent)
            ]
        )
        == 1
    )


async def test_model_rejection_prevents_provider_and_wrappers(tmp_path: Path) -> None:
    class RejectModel:
        id = "reject"
        version = "1"

        @property
        def binding(self):
            return {}

        async def intercept(self, context):
            return Reject(reason="model disallowed")

    async def forbidden(context, call_next):
        pytest.fail("rejected model must not enter execution hooks")

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    provider = Provider()
    runtime = create_runtime(
        repository=store,
        tool_executions=store,
        provider=provider,
        extensions=(
            Extension(
                id="reject",
                version="1",
                model_call=ModelCallExtensionPoint(
                    interceptors=(RejectModel(),), control_wrappers=(forbidden,)
                ),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    assert provider.requests == []


@pytest.mark.parametrize("kind", ["interceptor", "wrapper"])
async def test_moving_control_to_another_hook_invalidates_session(tmp_path: Path, kind) -> None:
    async def wrap(context, call_next):
        return await call_next(context)

    store = SqliteRuntimeStore(tmp_path / "runtime.db")

    def assemble(hook):
        options = (
            {"interceptors": (Probe([], hook.removesuffix("_call")),)}
            if kind == "interceptor"
            else {"control_wrappers": (wrap,)}
        )
        point = (
            ModelCallExtensionPoint(**options)
            if hook == "model_call"
            else ToolCallExtensionPoint(**options)
        )
        return create_runtime(
            repository=store,
            tool_executions=store,
            provider=Provider(),
            extensions=(Extension(id="policy", version="1", **{hook: point}),),
        )

    original = assemble("model_call")
    await original.initialize()
    await original.submit_message(**KEY, content="Run")
    await assemble("model_call").restore(**KEY)
    with pytest.raises(ValueError, match="different profile configuration"):
        await assemble("tool_call").restore(**KEY)


@pytest.mark.parametrize("hook", ["model_call", "tool_call"])
def test_duplicate_interceptors_are_rejected_within_each_hook(tmp_path: Path, hook) -> None:
    point = (
        ModelCallExtensionPoint(interceptors=(Probe([], "model"),))
        if hook == "model_call"
        else ToolCallExtensionPoint(interceptors=(Probe([], "tool"),))
    )
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    with pytest.raises(ValueError, match=f"unique within {hook}"):
        create_runtime(
            repository=store,
            tool_executions=store,
            provider=Provider(),
            extensions=(
                Extension(id="first", version="1", **{hook: point}),
                Extension(id="second", version="1", **{hook: point}),
            ),
        )


@pytest.mark.parametrize("hook", ["model_call", "tool_call"])
def test_local_operation_handler_cannot_silently_ignore_interceptors(tmp_path: Path, hook) -> None:
    with pytest.raises(TypeError, match=f"{hook}_interceptors"):
        build_operation_handler(
            provider=Provider(),
            tools=ToolRegistry(),
            tool_executions=SqliteRuntimeStore(tmp_path / "runtime.db"),
            **{f"{hook}_interceptors": (Probe([], "model"),)},
        )


@pytest.mark.parametrize("point", [RunExtensionPoint, EventCommitExtensionPoint])
def test_observation_only_points_do_not_accept_interceptors(point) -> None:
    with pytest.raises(TypeError, match="interceptors"):
        point(interceptors=(Probe([], "model"),))
