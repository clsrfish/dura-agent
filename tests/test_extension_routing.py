from pathlib import Path
from typing import ClassVar

import pytest
from test_event_runtime import KEY, Provider, effect_tool, requested_call

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.events import (
    ExtensionArtifact,
    ExtensionArtifactRecordedEvent,
    InputRequestedEvent,
    InterceptionPassedEvent,
    OperationCompletedEvent,
    OperationStartedEvent,
    ReasoningEvent,
    ToolCallFinishedEvent,
)
from dura_agent.core.execution import (
    Continue,
    InterceptionPhase,
    LifecycleObserver,
    Reject,
    Suspend,
)
from dura_agent.core.interaction import InputRequest, InputResponse, validate_response
from dura_agent.core.model import ModelResponse
from dura_agent.core.session.models import RunState
from dura_agent.core.tools import ToolRegistry
from dura_agent.core.tools.contracts import ToolCall
from dura_agent.extensions import Extension
from dura_agent.extensions.builtin.hitl import HitlConfig, InputConfig, hitl_extension
from dura_agent.extensions.contracts import CallContributions
from dura_agent.runtime.execution.handler import build_operation_handler


class Probe:
    phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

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


def test_contribution_validation_is_owned_by_extension_assembly() -> None:
    with pytest.raises(ValueError, match="at least one contribution"):
        Extension(id="empty", version="1")
    with pytest.raises(TypeError, match="event observers must be callable"):
        Extension(id="invalid", version="1", event_commit=(object(),))


async def test_contribution_routing_order_and_scoped_ids(tmp_path: Path) -> None:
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
        store=store,
        tool_executions=store,
        provider=Provider(requested_call("call"), ModelResponse(content="Done")),
        extensions=(
            Extension(
                id="policy",
                version="1",
                tools=(effect_tool(effects),),
                model_call=CallContributions(
                    interceptors=(Probe(trace, "model"),), control_wrappers=(model_wrapper,)
                ),
                tool_call=CallContributions(
                    interceptors=(Probe(trace, "tool"),), control_wrappers=(tool_wrapper,)
                ),
                run=(LifecycleObserver(started=run_started, completed=run_completed),),
                event_commit=(observed,),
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
        {
            "hook": hook,
            "id": "shared-policy",
            "version": "1",
            "config": {},
            "phases": ["before"],
        }
        for hook in ("model_call", "tool_call")
    ]
    passed = [item.event for item in history if isinstance(item.event, InterceptionPassedEvent)]
    assert len(passed) == 3
    assert {item.interceptor_id for item in passed} == {"shared-policy"}


@pytest.mark.parametrize("hook", ["model_call", "tool_call"])
async def test_interceptor_suspension_resumes_before_local_call_after_restart(
    tmp_path: Path, hook
) -> None:
    trace = []
    effects = []

    class Gate:
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before", "after")

        id = "gate"
        version = "1"

        @property
        def binding(self):
            return {}

        async def intercept(self, context):
            if context.phase == "after":
                trace.append("settle")
                assert context.result is not None
                return Continue(artifacts=(ExtensionArtifact(name="settled", value=True),))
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

    point = CallContributions(interceptors=(Gate(),), control_wrappers=(wrap,))
    extension = Extension(id="gate", version="1", **{hook: point})
    database = tmp_path / "runtime.db"

    def assemble(provider):
        store = SqliteRuntimeStore(database)
        return create_runtime(
            store=store,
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
    assert trace == [f"gate:{hook.removesuffix('_call')}"] * 2 + ["execute", "settle"]
    artifacts = (await resumed.restore(**KEY)).artifacts
    assert len(artifacts) == 1
    assert artifacts[0].source_id == "gate"
    assert artifacts[0].phase == "completion"
    assert (await resumed.run(**KEY)).state == RunState.IDLE
    assert trace.count("settle") == 1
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
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before", "after")

        id = "reject"
        version = "1"

        @property
        def binding(self):
            return {}

        async def intercept(self, context):
            assert context.phase == "before"
            return Reject(reason="model disallowed")

    async def forbidden(context, call_next):
        pytest.fail("rejected model must not enter execution hooks")

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    provider = Provider()
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(
            Extension(
                id="reject",
                version="1",
                model_call=CallContributions(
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
        point = CallContributions(**options)
        return create_runtime(
            store=store,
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
        CallContributions(interceptors=(Probe([], "model"),))
        if hook == "model_call"
        else CallContributions(interceptors=(Probe([], "tool"),))
    )
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    with pytest.raises(ValueError, match=f"unique within {hook}"):
        create_runtime(
            store=store,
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


def test_observer_only_contributions_are_direct_sequences() -> None:
    async def observed(envelope):
        pass

    observer = LifecycleObserver()
    extension = Extension(id="observation", version="1", run=(observer,), event_commit=(observed,))
    assert extension.run == (observer,)
    assert extension.event_commit == (observed,)


@pytest.mark.parametrize("phases", [(), ("before", "before"), ("unknown",)])
def test_invalid_interceptor_phases_fail_at_assembly(tmp_path, phases):
    policy = Probe([], "model")
    policy.phases = phases
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    with pytest.raises(ValueError, match="phases"):
        create_runtime(
            store=store,
            tool_executions=store,
            provider=Provider(),
            extensions=(
                Extension(
                    id="invalid", version="1", model_call=CallContributions(interceptors=(policy,))
                ),
            ),
        )


@pytest.mark.parametrize("failure", ["reject", "suspend", "mutation", "future"])
async def test_after_interceptor_failure_preserves_result_and_discards_artifacts(tmp_path, failure):
    class Settlement(Probe):
        phases = ("after",)

        async def intercept(self, context):
            assert context.phase == "after"
            assert context.model_request is not None
            assert context.result.content == "Done"
            return Continue(artifacts=(ExtensionArtifact(name="first", value=True),))

    class InvalidSettlement(Settlement):
        id = "invalid"

        async def intercept(self, context):
            if failure == "reject":
                return Reject(reason="too late")
            if failure == "suspend":
                return Suspend(
                    request=InputRequest(
                        kind="approval",
                        prompt="too late",
                        input_schema={"type": "boolean"},
                        allowed_actors=("operator",),
                    )
                )
            if failure == "mutation":
                object.__setattr__(context.result, "content", "mutated")
                return Continue()
            return Continue(
                artifacts=(
                    ExtensionArtifact(
                        name="future",
                        value=True,
                        covers_through_event_index=context.source_event_index + 1,
                    ),
                )
            )

    provider = Provider(ModelResponse(content="Done", input_tokens=4))
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(
            Extension(
                id="settlement",
                version="1",
                model_call=CallContributions(
                    interceptors=(Settlement([], "model"), InvalidSettlement([], "model"))
                ),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="run")
    with pytest.raises((TypeError, ValueError), match=r"Continue|mutate|future"):
        await runtime.run(**KEY)
    history = [item.event for item in await runtime.history(**KEY)]
    assert not any(
        isinstance(event, (ReasoningEvent, ExtensionArtifactRecordedEvent, InterceptionPassedEvent))
        for event in history
    )
    completed = next(event for event in history if isinstance(event, OperationCompletedEvent))
    assert completed.details["uncommitted_result"]["content"] == "Done"
    assert completed.details["uncommitted_result"]["input_tokens"] == 4
    assert (await runtime.run(**KEY)).state == RunState.BLOCKED
    assert len(provider.requests) == 1


async def test_interceptor_phase_selection_is_bound_to_session(tmp_path):
    store = SqliteRuntimeStore(tmp_path / "runtime.db")

    def assemble(phases):
        policy = Probe([], "model")
        policy.phases = phases
        return create_runtime(
            store=store,
            tool_executions=store,
            provider=Provider(),
            extensions=(
                Extension(
                    id="policy", version="1", model_call=CallContributions(interceptors=(policy,))
                ),
            ),
        )

    original = assemble(("before",))
    await original.initialize()
    await original.submit_message(**KEY, content="run")
    await assemble(("before",)).restore(**KEY)
    for phases in (("after",), ("before", "after")):
        changed = assemble(phases)
        with pytest.raises(ValueError, match=r"runtime\.interceptors"):
            await changed.restore(**KEY)
        assert await changed.run_ready() == []


async def test_completion_artifacts_and_result_commit_together_before_observation(tmp_path):
    calls = []
    commits = []

    class Policy(Probe):
        phases = ("before", "after")

        async def intercept(self, context):
            calls.append(context.phase)
            return Continue(artifacts=(ExtensionArtifact(name=context.phase, value=True),))

    store = SqliteRuntimeStore(tmp_path / "runtime.db")

    async def observed(envelope):
        event = envelope.event
        if isinstance(event, ExtensionArtifactRecordedEvent) and event.phase == "completion":
            history = [item.event for item in await store.read_history(**KEY)]
            assert any(isinstance(item, ReasoningEvent) for item in history)
            assert isinstance(history[-1], OperationCompletedEvent)
            commits.append(event)

    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(ModelResponse(content="Done")),
        extensions=(
            Extension(
                id="policy",
                version="1",
                model_call=CallContributions(interceptors=(Policy([], "model"),)),
                event_commit=(observed,),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="run")
    assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    assert calls == ["before", "after"]
    assert len(commits) == 1
    assert len((await runtime.restore(**KEY)).artifacts) == 2
    assert (await runtime.run(**KEY)).state == RunState.IDLE
    assert calls == ["before", "after"]


async def test_after_phase_waits_for_input_tool_result_and_survives_restart(tmp_path):
    calls = []

    class Policy(Probe):
        phases = ("before", "after")

        async def intercept(self, context):
            calls.append(context.phase)
            if context.phase == "after":
                assert isinstance(context.result, ToolCallFinishedEvent)
                return Continue(artifacts=(ExtensionArtifact(name="answered", value=True),))
            return Continue()

    store = SqliteRuntimeStore(tmp_path / "runtime.db")

    def assemble(provider):
        return create_runtime(
            store=store,
            tool_executions=store,
            provider=provider,
            extensions=(
                hitl_extension(HitlConfig(input=InputConfig(allowed_actors=("operator",)))),
                Extension(
                    id="policy",
                    version="1",
                    tool_call=CallContributions(
                        interceptors=(Policy([], "tool"),),
                    ),
                ),
            ),
        )

    runtime = assemble(
        Provider(
            ModelResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        tool_call_id="question", name="ask_user", arguments={"prompt": "Where?"}
                    ),
                ),
            )
        )
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="run")
    assert (await runtime.run(**KEY)).state == RunState.WAITING
    assert calls == ["before"]
    request = next(
        item.event
        for item in await runtime.history(**KEY)
        if isinstance(item.event, InputRequestedEvent)
    )
    resumed = assemble(Provider(ModelResponse(content="Done")))
    await resumed.submit_response(
        **KEY,
        response=InputResponse(
            request_id=request.request.request_id,
            actor_id="operator",
            value="here",
        ),
    )
    assert (await resumed.run(**KEY)).state == RunState.COMPLETED
    assert calls == ["before", "after"]
    assert [event.artifact.name for event in (await resumed.restore(**KEY)).artifacts] == [
        "answered"
    ]
    assert (await resumed.run(**KEY)).state == RunState.IDLE
    assert calls == ["before", "after"]
