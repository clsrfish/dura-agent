from contextlib import suppress
from dataclasses import replace

import pytest

from duraagent.harness.domain import (
    CallStartedEvent,
    ContributedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelToolCall,
    Profile,
    UserInputEvent,
)
from duraagent.harness.extensions.api import (
    CallContributions,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
)
from duraagent.harness.runtime import Continue, ModelResponse, create_runtime_for_profile
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from tests._support.extension_contracts import Rule, Settings, forward, tool


async def forward_call(session, call_id, point, call_next):
    return await call_next()


def result(*, tool=False):
    return ModelResponse(
        session_id="template",
        call_id="template",
        content="" if tool else "done",
        tool_calls=(
            ModelToolCall(tool_call_id="calculate", name="calculate", arguments={"value": 7}),
        )
        if tool
        else (),
    )


pytestmark = pytest.mark.contract


@pytest.mark.requirement("EXT-002")
@pytest.mark.mechanism("Composition", "CallContributions", "BoundTool")
@pytest.mark.diagram("harness/extensions/composition.activity:validate")
@pytest.mark.parametrize(
    "fault",
    ["bundle", "tool", "interceptor", "callback", "empty-phase", "phase", "duplicate-phase"],
)
async def test_composition_rejects_colliding_names_and_invalid_interception_phases(
    make_runtime, fault
):
    """Given conflicting contributions, when composed, then execution cannot start."""
    first, second = (Rule("same"), Rule("same"))
    if fault == "callback":
        first.intercept = None
    if "phase" in fault:
        first.phases = {
            "empty-phase": (),
            "phase": ("around",),
            "duplicate-phase": ("before", "before"),
        }[fault]
    extensions = (
        Extension(
            id="first",
            version="1",
            tools=(tool(),) if fault == "tool" else (),
            model_call=CallContributions(interceptors=(first,)),
        ),
        Extension(
            id="first" if fault == "bundle" else "second",
            version="1",
            tools=(tool(),) if fault == "tool" else (),
            model_call=CallContributions(interceptors=(second,))
            if fault == "interceptor"
            else CallContributions(),
            run=(forward,),
        ),
    )
    provider = MockModelProvider([])
    with pytest.raises(TypeError if fault == "callback" else ValueError):
        await make_runtime(provider, extensions=extensions)
    assert provider.requests == []


@pytest.mark.requirement("EXT-002", "EXT-003", "EXT-004", "EXT-005", "DEP-004")
@pytest.mark.mechanism(
    "BoundTool", "CallContributions", "Interceptor", "Wrapper", "ExecutionPoint", "RunContext"
)
@pytest.mark.diagram(
    "harness/extensions/contracts.class:interception",
    "harness/extensions/contracts.class:wrapping",
    "harness/extensions/composition.activity:execute",
    "harness/extensions/composition.activity:return",
)
async def test_all_execution_points_keep_policy_order_and_wrapper_nesting(make_runtime):
    """Given bound and transparent wrappers, when invoked, then preserve order and point scope."""
    trace = []

    def wrapper(hook, name):
        async def invoke(session, call_id, point, call_next):
            other = "tool" if hook == "model" else "model"
            for invalid in (f"{name}:{hook}_call:intercept", f"{name}:{other}_call:wrap:0"):
                with pytest.raises(ValueError):
                    session.derive_call(
                        call_id,
                        ModelCallRequestEvent(session_id=session.session_id),
                        point=invalid,
                        key="invalid",
                    )
            assert point.phase == "execution" and point.hook == f"{hook}_call"
            trace.append(f"{hook}:{name}:enter")
            value = await call_next()
            trace.append(f"{hook}:{name}:exit")
            return value

        return invoke

    def run_wrapper(name):
        async def invoke(context, call_next):
            trace.append(f"run:{name}:enter")
            value = await call_next(context)
            trace.append(f"run:{name}:exit")
            return value

        return invoke

    async def calculate(arguments, *, session_id, call_id):
        assert session_id == "session" and call_id
        trace.append("effect")
        return arguments.value

    async def observe(envelope, call_next):
        if isinstance(envelope.event, CallStartedEvent):
            trace.append("start")
        return await call_next(envelope)

    extensions = (
        *tuple(
            Extension(
                id=name,
                version="1",
                tools=(tool(calculate),) if name == "a" else (),
                model_call=CallContributions(
                    interceptors=(Rule(name, trace),), wrappers=(wrapper("model", name),)
                ),
                tool_call=CallContributions(
                    interceptors=(Rule(name, trace),), wrappers=(wrapper("tool", name),)
                ),
                run=(run_wrapper(name),),
                event_commit=(observe,) if name == "a" else (),
            )
            for name in ("a", "b")
        ),
        Extension(
            id="trace",
            version="1",
            model_call=CallContributions(wrappers=(wrapper("model", "trace"),)),
            tool_call=CallContributions(wrappers=(wrapper("tool", "trace"),)),
            bind_to_session=False,
        ),
    )
    runtime, _ = await make_runtime(
        MockModelProvider([result(tool=True), result()]), extensions=extensions
    )
    await runtime.submit_message(session_id="session", content="Calculate")
    await runtime.run(session_id="session")
    expected = ["run:a:enter", "run:b:enter"]
    for kind in ("model", "tool", "model"):
        expected += [f"{kind}:before:a", f"{kind}:before:b"]
        expected += ["start"]
        expected += [f"{kind}:a:enter", f"{kind}:b:enter", f"{kind}:trace:enter"]
        if kind == "tool":
            expected += ["effect"]
        expected += [
            f"{kind}:trace:exit",
            f"{kind}:b:exit",
            f"{kind}:a:exit",
            f"{kind}:after:a",
            f"{kind}:after:b",
        ]
    expected += ["run:b:exit", "run:a:exit"]
    assert trace == expected
    assert {
        item.id
        for item in (await runtime.restore(session_id="session")).binding.extensions
        if item.required
    } == {"a", "b", "provider:mock"}
    assert (await runtime.restore(session_id="session")).active_call is None


@pytest.mark.requirement("EXT-003")
@pytest.mark.mechanism("Extension", "Composition", "SessionBinding")
@pytest.mark.diagram(
    "harness/extensions/contracts.class:binding", "harness/extensions/composition.activity:bind"
)
@pytest.mark.parametrize("change", ["identity", "version", "configuration", "point", "order"])
async def test_execution_requirements_cannot_change_when_restoring_a_session(make_runtime, change):
    """Given fixed execution requirements, when a bundle changes, then restoration rejects it."""
    first = Extension(
        id="first",
        version="1",
        config={"limit": 1},
        model_call=CallContributions(wrappers=(forward_call,)),
    )
    second = Extension(id="second", version="1", run=(forward,))
    runtime, _ = await make_runtime(MockModelProvider([]), extensions=(first, second))
    original = await runtime.create_session(session_id="session")
    changed = {
        "identity": replace(first, id="different"),
        "version": replace(first, version="2"),
        "configuration": replace(first, config={"limit": True}),
        "point": replace(first, model_call=CallContributions(), tool_call=first.model_call),
        "order": first,
    }[change]
    extensions = (second, changed) if change == "order" else (changed, second)
    resumed, _ = await make_runtime(MockModelProvider([]), extensions=extensions)
    with pytest.raises(ValueError):
        await resumed.restore(session_id="session")
    assert (await runtime.restore(session_id="session")).history == original.history


@pytest.mark.requirement("EXT-001", "EXT-004")
@pytest.mark.mechanism("ExtensionSpec", "Extension factory", "Interceptor")
@pytest.mark.diagram("harness/extensions/composition.activity:result")
async def test_profile_selected_events_keep_interceptor_origin(make_runtime):
    """Given a bundle, when an interceptor contributes Events, then retain its origin."""

    class Contributor(Rule):
        phases = ("after",)

        async def intercept(self, session, call_id, point, *, report=None):
            assert session.call(call_id).result is None and report is not None
            return Continue(
                events=(
                    ContributedEvent(
                        session_id=session.session_id,
                        call_id=call_id,
                        origin_id=point.origin_id,
                        origin_version=point.origin_version,
                        hook=point.hook,
                        phase=point.phase,
                        name="usage",
                        value={"limit": self.limit},
                    ),
                )
            )

    def factory(settings):
        policy = Contributor("usage-policy")
        policy.limit = settings.limit
        return Extension(
            id="bundle", version="1", model_call=CallContributions(interceptors=(policy,))
        )

    registry = ExtensionRegistry()
    registry.register("bundle", "1", Settings, factory)
    _, store = await make_runtime(MockModelProvider([]))
    runtime = create_runtime_for_profile(
        store=store,
        tool_executions=store,
        profile=Profile(
            name="assistant",
            system_prompt="Work",
            model=MOCK_MODEL,
        ),
        extension_specs=(ExtensionSpec(id="bundle", version="1"),),
        extension_registry=registry,
        extensions=(MockModelProvider([result()]).extension(),),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    event = session.contributed_events[0]
    assert event.origin_id == "usage-policy" and event.origin_version == "1"
    assert event.phase == "after" and event.value == {"limit": 3}
    configured = next(item for item in session.binding.extensions if item.id == "bundle")
    assert configured.config == {"limit": 3}
    assert session.history[-2] == event and isinstance(session.history[-1], ModelResultEvent)


@pytest.mark.requirement("EXT-005")
@pytest.mark.mechanism("Wrapper", "ExecutionPoint")
@pytest.mark.diagram("harness/execution/contracts.class:participants")
@pytest.mark.parametrize("fault", ["input", "result-owner"])
async def test_wrappers_cannot_replace_fixed_input_or_result_ownership(make_runtime, fault):
    """Given a wrapper, when it substitutes ownership, then no foreign Event is accepted."""

    async def substitute(session, call_id, point, call_next):
        if fault == "input":
            return await call_next(session, "other")
        candidate = await call_next()
        return replace(candidate, session_id="foreign")

    provider = MockModelProvider([result()])
    extension = Extension(
        id="wrapper", version="1", model_call=CallContributions(wrappers=(substitute,))
    )
    runtime, _ = await make_runtime(provider, extensions=(extension,))
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises((TypeError, ValueError)):
        await runtime.run(session_id="session")
    assert len(provider.requests) == int(fault == "result-owner")
    session = await runtime.restore(session_id="session")
    assert all(event.session_id == "session" for event in session.history)
    assert not any(
        isinstance(event, ModelResultEvent) and event.outcome == "succeeded"
        for event in session.history
    )


@pytest.mark.requirement("EXT-004", "DEP-004")
@pytest.mark.mechanism("ExecutionPoint")
@pytest.mark.diagram("harness/execution/contracts.class:participants")
@pytest.mark.parametrize("contribution", ["derivation", "description"])
async def test_participant_cannot_impersonate_another_valid_bound_point(make_runtime, contribution):
    """Given two valid points, when one impersonates the other, then reject its contribution."""
    from duraagent.harness.runtime import Await

    class Impersonator(Rule):
        phases = ("before",)

        async def intercept(self, session, call_id, point, *, report=None):
            assert point.origin_id == "first"
            if contribution == "derivation":
                return Await(
                    calls=(
                        session.derive_call(
                            call_id,
                            ModelCallRequestEvent(session_id=session.session_id, prompt="Local"),
                            point="other",
                            key="work",
                        ),
                    )
                )
            return Continue(
                events=(
                    ContributedEvent(
                        session_id=session.session_id,
                        call_id=call_id,
                        origin_id="other",
                        origin_version="1",
                        hook="model_call",
                        phase="before",
                        name="impersonated",
                        value=True,
                    ),
                )
            )

    provider = MockModelProvider([])
    runtime, _ = await make_runtime(
        provider,
        extensions=(
            Extension(
                id="rules",
                version="1",
                model_call=CallContributions(interceptors=(Impersonator("first"), Rule("other"))),
            ),
        ),
    )
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(ValueError):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    assert provider.requests == []
    assert not any(
        (isinstance(event, ContributedEvent) and event.name == "impersonated")
        or (isinstance(event, ModelCallRequestEvent) and event.origin is not None)
        for event in session.history
    )


@pytest.mark.requirement("EXT-003", "EXT-006")
@pytest.mark.mechanism("EventObserver", "HistoryEntry", "SessionBinding")
@pytest.mark.diagram(
    "harness/extensions/contracts.class:observation",
    "harness/extensions/composition.activity:commit",
    "harness/execution/result-commit.sequence:observation",
)
async def test_observer_failure_is_reported_without_rewriting_events_or_replaying_observation(
    make_runtime, caplog
):
    """Given a failing observer, when work commits, then Events survive and replay stays silent."""
    observed = []

    async def fail(envelope, call_next):
        observed.append(envelope.event.event_id)
        if isinstance(envelope.event, ModelResultEvent):
            with suppress(AttributeError, TypeError):
                envelope.event.content = "Observer rewrite"
        raise RuntimeError("observer unavailable")

    runtime, _ = await make_runtime(
        MockModelProvider([result()]),
        extensions=(Extension(id="observer", version="1", event_commit=(fail,)),),
    )
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    assert session.history[-1].content == "done"
    assert "observer unavailable" in caplog.text
    assert not next(item for item in session.binding.extensions if item.id == "observer").required
    prior = list(observed)
    replacement_observed = []

    async def observe_replacement(envelope, call_next):
        replacement_observed.append(envelope.event.event_id)
        return await call_next(envelope)

    resumed, _ = await make_runtime(
        MockModelProvider([result()]),
        extensions=(
            Extension(id="different-observer", version="2", event_commit=(observe_replacement,)),
        ),
    )
    assert (await resumed.restore(session_id="session")).history == session.history
    await resumed.run(session_id="session")
    assert observed == prior
    assert replacement_observed == []
    await resumed.submit_message(session_id="session", content="New work")
    await resumed.run(session_id="session")
    assert replacement_observed
    assert not set(replacement_observed) & {event.event_id for event in session.history}


@pytest.mark.requirement("MOD-001", "MOD-002", "EXT-002", "EXT-003")
@pytest.mark.mechanism("ModelInput", "ModelInputProjector", "SessionBinding")
@pytest.mark.diagram("harness/extensions/contracts.class:projection")
async def test_extension_model_input_projectors_run_in_order_and_bind_to_session(make_runtime):
    """Given projector extensions, when executing a model call, then apply in order and bind."""
    first = Extension(
        id="first",
        version="1",
        model_input=(
            lambda s, r, m: replace(m, system_prompt=f"{m.system_prompt}[first]"),
        ),
    )
    second = Extension(
        id="second",
        version="1",
        model_input=(
            lambda s, r, m: replace(
                m,
                system_prompt=f"{m.system_prompt}[second]",
                events=(
                    UserInputEvent(session_id=s.session_id, content="Projected prompt"),
                ),
            ),
        ),
    )
    provider = MockModelProvider([result()])
    runtime, _ = await make_runtime(provider, extensions=(first, second))
    await runtime.submit_message(session_id="session", content="Original prompt")
    await runtime.run(session_id="session")
    assert len(provider.requests) == 1
    assert provider.requests[0].system_prompt == "[first][second]"
    assert [event.content for event in provider.requests[0].events] == ["Projected prompt"]
    saved = await runtime.restore(session_id="session")
    assert [
        event.content for event in saved.history if isinstance(event, UserInputEvent)
    ] == ["Original prompt"]
    reordered, _ = await make_runtime(MockModelProvider([]), extensions=(second, first))
    with pytest.raises(ValueError):
        await reordered.restore(session_id="session")
