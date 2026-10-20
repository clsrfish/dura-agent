from pathlib import Path
from typing import ClassVar

import pytest
from execution_helpers import (
    confirmation_operation,
    confirmation_tool,
    model_result,
    submit_confirmation,
    wait_for_child,
)
from test_event_runtime import KEY, Provider, effect_tool, requested_call

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.execution import Continue, InterceptionPhase, Reject
from dura_agent.core.session.events import (
    CallAwaitingEvent,
    CallRequestedEvent,
    ExtensionEvent,
    ModelCallFinishedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
)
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
    with pytest.raises(TypeError, match="run and event wrappers must be callable"):
        Extension(id="invalid", version="1", event_commit=(object(),))


@pytest.mark.parametrize("contribution", ["tools", "interceptors"])
def test_durable_contributions_cannot_opt_out_of_session_binding(contribution) -> None:
    values = (
        {"tools": (effect_tool([]),)}
        if contribution == "tools"
        else {"tool_call": CallContributions(interceptors=(Probe([], "tool"),))}
    )
    with pytest.raises(ValueError, match="must bind"):
        Extension(id="invalid", version="1", bind_to_session=False, **values)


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

    async def run_wrapper(context, call_next):
        trace.append("run:start")
        result = await call_next(context)
        trace.append("run:end")
        return result

    async def observed(event, call_next):
        committed.append(event.event.event_id)
        await call_next(event)

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    effects = []
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(requested_call("call"), model_result(content="Done")),
        extensions=(
            Extension(
                id="policy",
                version="1",
                tools=(effect_tool(effects),),
                model_call=CallContributions(
                    interceptors=(Probe(trace, "model"),), wrappers=(model_wrapper,)
                ),
                tool_call=CallContributions(
                    interceptors=(Probe(trace, "tool"),), wrappers=(tool_wrapper,)
                ),
                run=(run_wrapper,),
                event_commit=(observed,),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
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
    assert [item.model_dump(mode="json") for item in session.binding.interceptors] == [
        {
            "hook": hook,
            "id": "shared-policy",
            "version": "1",
            "config": {},
            "phases": ["before"],
        }
        for hook in ("model_call", "tool_call")
    ]
    assert len([item for item in history if isinstance(item.event, CallRequestedEvent)]) == 3
    assert not any(
        item.event.event_type.startswith("interception_") or isinstance(item.event, ExtensionEvent)
        for item in history
    )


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
            if context.parent is not None and context.operation.source_id == self.id:
                return Continue()
            if context.phase == "after":
                trace.append("settle")
                assert context.result is not None
                return Continue(events=(context.event(name="settled", value=True),))
            trace.append(f"gate:{context.operation.kind}")
            assert f"{context.operation.kind}_call" == hook
            if context.child("confirmation") is not None:
                return Continue()
            return wait_for_child(
                key="confirmation", operation=confirmation_operation("Approve operation?")
            )

    async def wrap(context, call_next):
        trace.append("execute")
        return await call_next(context)

    point = CallContributions(interceptors=(Gate(),), wrappers=(wrap,))
    extension = Extension(id="gate", version="1", tools=(confirmation_tool(),), **{hook: point})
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
    await first.run(**KEY)
    assert trace == [f"gate:{hook.removesuffix('_call')}"]
    assert effects == []
    history = await first.history(**KEY)
    requested = next(
        item.event for item in history if isinstance(item.event, ToolCallDispatchedEvent)
    )
    session = await first.restore(**KEY)
    parent_id = session.parent_request(
        session.operations[requested.operation_id].requested
    ).operation_id
    assert not any(
        isinstance(item.event, (ModelCallFinishedEvent, ToolCallDispatchedEvent))
        and item.event.operation_id == parent_id
        for item in history
    )
    resumed = assemble(Provider(model_result(content="Done")))
    await resumed.restore(**KEY)
    assert len(trace) == 1
    await submit_confirmation(
        resumed, **KEY, **dict(request_id=requested.request.request_id, approved=True)
    )
    await resumed.run(**KEY)
    assert (await resumed.restore(**KEY)).next_operation() is None
    assert trace == [f"gate:{hook.removesuffix('_call')}"] * 2 + ["execute", "settle"]
    artifacts = (await resumed.restore(**KEY)).extension_events
    assert len(artifacts) == 1
    assert artifacts[0].source_id == "gate"
    assert artifacts[0].phase == "completion"
    history = await resumed.history(**KEY)
    await resumed.run(**KEY)
    assert await resumed.history(**KEY) == history
    assert trace.count("settle") == 1
    assert effects == (["effect"] if hook == "tool_call" else [])
    assert (
        len(
            [
                item
                for item in await resumed.history(**KEY)
                if isinstance(item.event, ToolCallDispatchedEvent)
                and item.event.tool_name == "ask_user"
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
                model_call=CallContributions(interceptors=(RejectModel(),), wrappers=(forbidden,)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    assert provider.requests == []
    session = await runtime.restore(**KEY)
    operation = next(iter(session.operations.values()))
    assert operation.failure is None
    assert operation.outcome == "failed" and operation.finished
    assert operation.model_result.content is None
    assert operation.model_result.error == "model disallowed"
    await runtime.run_ready()
    assert (await runtime.restore(**KEY)).history == session.history


@pytest.mark.parametrize("kind", ["interceptor", "wrapper"])
async def test_moving_control_to_another_hook_invalidates_session(tmp_path: Path, kind) -> None:
    async def wrap(context, call_next):
        return await call_next(context)

    store = SqliteRuntimeStore(tmp_path / "runtime.db")

    def assemble(hook):
        options = (
            {"interceptors": (Probe([], hook.removesuffix("_call")),)}
            if kind == "interceptor"
            else {"wrappers": (wrap,)}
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
    with pytest.raises(ValueError, match="execution binding"):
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


def test_run_and_event_contributions_use_the_same_pipeline_contract() -> None:
    async def wrapper(context, call_next):
        return await call_next(context)

    extension = Extension(id="middleware", version="1", run=(wrapper,), event_commit=(wrapper,))
    assert extension.run == extension.event_commit == (wrapper,)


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
            return Continue(events=(context.event(name="first", value=True),))

    class InvalidSettlement(Settlement):
        id = "invalid"

        async def intercept(self, context):
            if failure == "reject":
                return Reject(reason="too late")
            if failure == "suspend":
                return wait_for_child(
                    key="confirmation", operation=confirmation_operation("too late")
                )
            if failure == "mutation":
                object.__setattr__(context.result, "content", "mutated")
                return Continue()
            return Continue(
                events=(
                    context.event(
                        name="future",
                        value=True,
                        covers_through_event_index=context.source_event_index + 1,
                    ),
                )
            )

    provider = Provider(model_result(content="Done", input_tokens=4))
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
    assert not any(isinstance(event, ModelCallFinishedEvent | ExtensionEvent) for event in history)
    completed = next(event for event in history if isinstance(event, CallAwaitingEvent))
    assert await store.acquire_run(**KEY, owner="inspect", lease_seconds=60)
    saved = await store.pending_result(
        **KEY, operation_id=completed.operation_id, owner="inspect", lease_seconds=60
    )
    await store.release_run(**KEY, owner="inspect")
    assert completed.details == {"pending_result_id": saved.event_id}
    assert saved.content == "Done" and saved.input_tokens == 4
    await runtime.run(**KEY)
    assert (await runtime.restore(**KEY)).active_operation.blocked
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
        with pytest.raises(ValueError, match="execution binding"):
            await changed.restore(**KEY)
        history = await original.history(**KEY)
        await changed.run_ready()
        assert await original.history(**KEY) == history


async def test_completion_events_and_result_commit_together_before_publication(tmp_path):
    calls = []
    commits = []

    class Policy(Probe):
        phases = ("before", "after")

        async def intercept(self, context):
            calls.append(context.phase)
            return Continue(events=(context.event(name=context.phase, value=True),))

    store = SqliteRuntimeStore(tmp_path / "runtime.db")

    async def observed(envelope, call_next):
        event = envelope.event
        if isinstance(event, ExtensionEvent) and event.phase == "completion":
            history = [item.event for item in await store.read_history(**KEY)]
            assert any(isinstance(item, ModelCallFinishedEvent) for item in history)
            assert isinstance(history[-1], ModelCallFinishedEvent)
            commits.append(event)
        await call_next(envelope)

    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(model_result(content="Done")),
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
    await runtime.run(**KEY)
    assert calls == ["before", "after"]
    assert len(commits) == 1
    assert len((await runtime.restore(**KEY)).extension_events) == 2
    history = await runtime.history(**KEY)
    await runtime.run(**KEY)
    assert await runtime.history(**KEY) == history
    assert calls == ["before", "after"]


async def test_after_phase_waits_for_input_tool_result_and_survives_restart(tmp_path):
    calls = []

    class Policy(Probe):
        phases = ("before", "after")

        async def intercept(self, context):
            calls.append(context.phase)
            if context.phase == "after":
                assert isinstance(context.result, ToolCallFinishedEvent)
                return Continue(events=(context.event(name="answered", value=True),))
            return Continue()

    store = SqliteRuntimeStore(tmp_path / "runtime.db")

    def assemble(provider):
        return create_runtime(
            store=store,
            tool_executions=store,
            provider=provider,
            extensions=(
                hitl_extension(HitlConfig(input=InputConfig())),
                Extension(
                    id="policy",
                    version="1",
                    tool_call=CallContributions(interceptors=(Policy([], "tool"),)),
                ),
            ),
        )

    runtime = assemble(
        Provider(
            model_result(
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
    await runtime.run(**KEY)
    assert calls == ["before"]
    request = next(
        item.event
        for item in await runtime.history(**KEY)
        if isinstance(item.event, ToolCallDispatchedEvent)
    )
    resumed = assemble(Provider(model_result(content="Done")))
    await resumed.submit_tool_result(
        **KEY, tool_call_id="question", request_id=request.request.request_id, result="here"
    )
    await resumed.run(**KEY)
    assert (await resumed.restore(**KEY)).next_operation() is None
    assert calls == ["before", "after"]
    assert [event.name for event in (await resumed.restore(**KEY)).extension_events] == ["answered"]
    history = await resumed.history(**KEY)
    await resumed.run(**KEY)
    assert await resumed.history(**KEY) == history
    assert calls == ["before", "after"]
