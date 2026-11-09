from dataclasses import dataclass

import pytest

from duraagent.harness.domain import ModelResultEvent, Profile, ToolAssignmentEvent, ToolProposal
from duraagent.harness.extensions.api import (
    BoundTool,
    CallContributions,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
    ToolDefinition,
)
from duraagent.harness.runtime import Continue, ModelResponse, create_runtime_for_profile
from duraagent.harness.testing import MockModelProvider


@dataclass(frozen=True)
class Settings:
    limit: int = 3

    def __post_init__(self):
        if type(self.limit) is not int or self.limit <= 0:
            raise ValueError("limit must be a positive integer")


@dataclass(frozen=True)
class Arguments:
    value: int


async def forward(context, call_next):
    return await call_next(context)


def result(*, tool=False):
    return ModelResponse(
        session_id="template",
        call_id="template",
        content="" if tool else "done",
        tool_calls=(
            ToolProposal(proposal_id="calculate", name="calculate", arguments={"value": 7}),
        )
        if tool
        else (),
    )


def tool(handler=None):
    return BoundTool(
        definition=ToolDefinition(
            name="calculate",
            description="Calculate",
            input_schema={
                "type": "object",
                "properties": {"value": {"type": "integer"}},
                "required": ["value"],
                "additionalProperties": False,
            },
        ),
        arguments_type=Arguments,
        handler=handler,
    )


class Rule:
    version = "1"
    phases = ("before", "after")

    def __init__(self, identity="rule", trace=None):
        self.id = identity
        self.trace = trace

    @property
    def binding(self):
        return {}

    async def intercept(self, context):
        if self.trace is not None:
            self.trace.append(f"{context.request.kind}:{context.phase}:{self.id}")
        return Continue()


@pytest.mark.spec("EXT-001")
@pytest.mark.mechanism("ExtensionSpec", "ExtensionRegistry", "ExtensionFactory")
@pytest.mark.diagram(
    "harness/extensions/contracts.class:resolution",
    "harness/extensions/composition.activity:resolve",
)
@pytest.mark.parametrize("fault", ["name", "version", "unknown-field", "wrong-type", "range"])
def test_extension_selection_and_configuration_fail_before_factory_execution(fault):
    """Given an invalid declaration, when resolving it, then no factory executes."""
    built = []

    def factory(settings):
        built.append(settings)
        return Extension(id="feature", version="1", run=(forward,))

    registry = ExtensionRegistry()
    registry.register("feature", "1", Settings, factory)
    declaration = ExtensionSpec(
        id="missing" if fault == "name" else "feature",
        version="2" if fault == "version" else "1",
        config={
            "unknown-field": {"other": 1},
            "wrong-type": {"limit": "3"},
            "range": {"limit": 0},
        }.get(fault, {}),
    )
    with pytest.raises(LookupError if fault in {"name", "version"} else ValueError):
        registry.resolve(declaration)
    assert built == []
    effective = registry.resolve(ExtensionSpec(id="feature", version="1"))
    assert effective.config == {"limit": 3}
    assert len(built) == 1 and built[0].limit == 3


@pytest.mark.spec("EXT-001")
@pytest.mark.mechanism("ExtensionRegistry", "ExtensionFactory")
@pytest.mark.parametrize(
    "fault", ["duplicate-registration", "duplicate-selection", "identity", "type"]
)
def test_extension_resolution_rejects_ambiguous_or_misrepresented_bundles(fault):
    """Given conflicting identities, when assembling a selection, then no bundle is accepted."""
    registry = ExtensionRegistry()

    def factory(settings):
        if fault == "type":
            return settings
        return Extension(
            id="wrong" if fault == "identity" else "feature", version="1", run=(forward,)
        )

    registry.register("feature", "1", Settings, factory)
    declaration = ExtensionSpec(id="feature", version="1")
    with pytest.raises(TypeError if fault == "type" else ValueError):
        if fault == "duplicate-registration":
            registry.register("feature", "1", Settings, factory)
        elif fault == "duplicate-selection":
            registry.resolve_all((declaration, declaration))
        else:
            registry.resolve(declaration)


@pytest.mark.spec("EXT-001")
def test_extension_defaults_are_validated_before_the_factory_runs():
    """Given an invalid typed default, when resolving configuration, then reject before factory."""

    @dataclass(frozen=True)
    class InvalidDefaults:
        limit: int = "3"

    built = []

    def factory(settings):
        built.append(settings)
        return Extension(id="feature", version="1", run=(forward,))

    registry = ExtensionRegistry()
    registry.register("feature", "1", InvalidDefaults, factory)
    with pytest.raises(ValueError):
        registry.resolve(ExtensionSpec(id="feature", version="1"))
    assert built == []


@pytest.mark.spec("EXT-002", "EXT-003")
@pytest.mark.mechanism("Extension", "BoundTool", "CallContributions", "Composition")
@pytest.mark.diagram(
    "harness/extensions/contracts.class:contributions",
    "harness/extensions/composition.activity:validate",
)
@pytest.mark.parametrize(
    "fault",
    ["empty", "call-wrapper", "run-wrapper", "event-wrapper", "unbound-tool", "unbound-policy"],
)
def test_extension_contributions_must_be_supported_and_durably_bound(fault):
    """Given unsupported or unbound durable behavior, when declared, then assembly rejects it."""
    with pytest.raises(TypeError if "wrapper" in fault else ValueError):
        if fault == "call-wrapper":
            CallContributions(wrappers=(None,))
        else:
            fields = {
                "empty": {},
                "run-wrapper": {"run": (None,)},
                "event-wrapper": {"event_commit": (None,)},
                "unbound-tool": {"tools": (tool(),), "bind_to_session": False},
                "unbound-policy": {
                    "model_call": CallContributions(interceptors=(Rule(),)),
                    "bind_to_session": False,
                },
            }[fault]
            Extension(id="feature", version="1", **fields)


@pytest.mark.spec("EXT-002")
@pytest.mark.mechanism("Composition", "CallContributions", "BoundTool")
@pytest.mark.parametrize(
    "fault", ["bundle", "tool", "interceptor", "empty-phase", "phase", "duplicate-phase"]
)
async def test_composition_rejects_colliding_names_and_invalid_interception_phases(
    make_runtime, fault
):
    """Given conflicting contributions, when composed, then execution cannot start."""
    first, second = (Rule("same"), Rule("same"))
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
    with pytest.raises(ValueError):
        await make_runtime(provider, extensions=extensions)
    assert provider.requests == []


@pytest.mark.spec("EXT-002", "EXT-004", "EXT-005")
@pytest.mark.mechanism(
    "BoundTool", "CallContributions", "Interceptor", "PipelineWrapper", "CallContext", "RunContext"
)
@pytest.mark.diagram(
    "harness/extensions/contracts.class:interception",
    "harness/extensions/contracts.class:wrapping",
    "harness/extensions/composition.activity:execute",
    "harness/extensions/composition.activity:return",
)
async def test_all_execution_points_keep_policy_order_and_wrapper_nesting(make_runtime):
    """Given two bundles, when work runs, then all hooks retain their declared order."""
    trace = []

    def wrapper(point, name):

        async def invoke(context, call_next):
            trace.append(f"{point}:{name}:enter")
            value = await call_next(context)
            trace.append(f"{point}:{name}:exit")
            return value

        return invoke

    async def calculate(arguments):
        trace.append("effect")
        return arguments.value

    async def observe(envelope, call_next):
        if isinstance(envelope.event, ToolAssignmentEvent):
            trace.append("assignment")
        return await call_next(envelope)

    extensions = tuple(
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
            run=(wrapper("run", name),),
            event_commit=(observe,) if name == "a" else (),
        )
        for name in ("a", "b")
    )
    runtime, _ = await make_runtime(
        MockModelProvider([result(tool=True), result()]), extensions=extensions
    )
    await runtime.submit_message(session_id="session", content="Calculate")
    await runtime.run(session_id="session")
    expected = ["run:a:enter", "run:b:enter"]
    for kind in ("model", "tool", "model"):
        expected += [f"{kind}:before:a", f"{kind}:before:b"]
        if kind == "tool":
            expected += ["assignment"]
        expected += [f"{kind}:a:enter", f"{kind}:b:enter"]
        if kind == "tool":
            expected += ["effect"]
        expected += [f"{kind}:b:exit", f"{kind}:a:exit", f"{kind}:after:a", f"{kind}:after:b"]
    expected += ["run:b:exit", "run:a:exit"]
    assert trace == expected
    assert (await runtime.restore(session_id="session")).active_call is None


@pytest.mark.spec("EXT-003")
@pytest.mark.mechanism("Extension", "Composition", "SessionBinding")
@pytest.mark.diagram(
    "harness/extensions/contracts.class:binding", "harness/extensions/composition.activity:bind"
)
@pytest.mark.parametrize("change", ["identity", "version", "configuration", "point", "order"])
async def test_execution_requirements_cannot_change_when_restoring_a_session(
    make_runtime, change, altered
):
    """Given fixed execution requirements, when a bundle changes, then restoration rejects it."""
    first = Extension(
        id="first",
        version="1",
        config={"limit": 1},
        model_call=CallContributions(wrappers=(forward,)),
    )
    second = Extension(id="second", version="1", run=(forward,))
    runtime, _ = await make_runtime(MockModelProvider([]), extensions=(first, second))
    original = await runtime.create_session(session_id="session")
    changed = {
        "identity": altered(first, {"id": "different"}),
        "version": altered(first, {"version": "2"}),
        "configuration": altered(first, {"config": {"limit": True}}),
        "point": altered(first, {"model_call": CallContributions(), "tool_call": first.model_call}),
        "order": first,
    }[change]
    extensions = (second, changed) if change == "order" else (changed, second)
    resumed, _ = await make_runtime(MockModelProvider([]), extensions=extensions)
    with pytest.raises(ValueError):
        await resumed.restore(session_id="session")
    assert (await runtime.restore(session_id="session")).history == original.history


@pytest.mark.spec("EXT-001", "EXT-004")
@pytest.mark.mechanism("ExtensionSpec", "ExtensionFactory", "Interceptor")
@pytest.mark.diagram("harness/extensions/composition.activity:result")
async def test_profile_selected_policy_events_keep_interceptor_origin(make_runtime):
    """Given a declared bundle, when its Policy contributes Events, then origin names the Policy."""

    class Contributor(Rule):
        phases = ("after",)

        async def intercept(self, context):
            return Continue(events=(context.event("usage", {"limit": self.limit}),))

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
        provider=MockModelProvider([result()]),
        profile=Profile(
            name="assistant",
            system_prompt="Work",
        ),
        extension_specs=(ExtensionSpec(id="bundle", version="1"),),
        extension_registry=registry,
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    event = session.contributed_events[0]
    assert event.origin_id == "usage-policy" and event.origin_version == "1"
    assert event.phase == "after" and event.value == {"limit": 3}
    assert session.binding.extensions[0].id == "bundle"
    assert session.binding.extensions[0].config == {"limit": 3}
    assert session.history[-2] == event and isinstance(session.history[-1], ModelResultEvent)


@pytest.mark.spec("EXT-005")
@pytest.mark.mechanism("PipelineWrapper", "CallContext")
@pytest.mark.parametrize("fault", ["input", "result-owner"])
async def test_wrappers_cannot_replace_fixed_input_or_result_ownership(
    make_runtime, fault, altered
):
    """Given a wrapper, when it substitutes ownership, then no foreign Event is accepted."""

    async def substitute(context, call_next):
        if fault == "input":
            return await call_next(
                altered(context, {"request": altered(context.request, {"call_id": "other"})})
            )
        candidate = await call_next(context)
        return altered(candidate, {"session_id": "foreign"})

    provider = MockModelProvider([result()])
    extension = Extension(
        id="wrapper", version="1", model_call=CallContributions(wrappers=(substitute,))
    )
    runtime, _ = await make_runtime(provider, extensions=(extension,))
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(ValueError):
        await runtime.run(session_id="session")
    assert len(provider.requests) == int(fault == "result-owner")
    session = await runtime.restore(session_id="session")
    assert all(event.session_id == "session" for event in session.history)
    assert not any(
        isinstance(event, ModelResultEvent) and event.outcome == "succeeded"
        for event in session.history
    )


@pytest.mark.spec("EXT-003", "EXT-006")
@pytest.mark.mechanism("EventObserver", "EventEnvelope", "SessionBinding")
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
            object.__setattr__(envelope.event, "content", "Observer rewrite")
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
    assert session.binding.extensions == ()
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
