from dataclasses import replace
from datetime import timedelta

import pytest

from duraagent.harness.domain import (
    ModelCallRequestEvent,
    ModelResponseMetadata,
    ModelResultEvent,
    ModelSettings,
    ModelToolCall,
    Profile,
    Session,
    ToolResponse,
)
from duraagent.harness.extensions.api import (
    BoundTool,
    CallContributions,
    Extension,
    ProviderBinding,
    SessionBinding,
    ToolDefinition,
)
from tests._support.model_catalog import contribution, runtime


@pytest.mark.contract
@pytest.mark.requirement("DEP-001", "DEP-004")
@pytest.mark.parametrize("fault", ["blank-key"])
def test_invalid_derivation_cannot_enter_history(policy_session, fault):
    """Given an invalid source or position, when accepting a request, then reject it."""
    from duraagent.harness.domain import CallOrigin

    session, source = policy_session
    with pytest.raises(ValueError):
        request = ModelCallRequestEvent(
            session_id="session",
            call_id="derived",
            prompt="Check",
            origin=CallOrigin(call_id=source.call_id, status="before", point="policy", key=" "),
        )
        session.accept(request)
    assert len(session.calls) == 1


@pytest.mark.contract
@pytest.mark.requirement("EVT-002", "SES-002", "SES-004")
@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("kind", ["model-output"])
def test_invalid_candidate_payload_cannot_advance_a_session(
    policy_session, start_model, number, kind
):
    """Given nonfinite input, when submitting it, then reject it without changing accepted work."""
    session, request = policy_session
    session = session.accept(start_model(request))
    before = session.history
    with pytest.raises(ValueError):
        event = ModelResultEvent(
            session_id="session",
            call_id=request.call_id,
            content="",
            tool_calls=(
                ModelToolCall(tool_call_id="read", name="read", arguments={"nested": [0, number]}),
            ),
        )
        session.accept(event)
    assert session.history == before
    assert session.calls[request.call_id].result is None
    assert Session.replay(before).history == before


@pytest.mark.contract
@pytest.mark.requirement("CAL-003", "CAL-004")
@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("timing", ["missing"])
def test_failed_executor_responses_require_a_start_and_authoritative_time(
    tool_session, receipt_time, started, timing
):
    """Given an executor failure, when admitted, then start and receipt constraints still apply."""
    session, request, start = tool_session
    start = replace(start, result_spec=replace(start.result_spec, expires_at=receipt_time))
    if started:
        session = session.accept(start)
    report = ToolResponse(
        session_id="session",
        call_id=request.call_id,
        outcome="failed",
        result="Executor refused",
        received_at=None,
    )
    if started and timing == "timely":
        finished = session.accept(report.final_result())
        assert finished.call(request.call_id).result.result == report.result
    else:
        with pytest.raises(ValueError):
            session.accept(report.final_result())
        assert session.call(request.call_id).result is None


@pytest.mark.contract
@pytest.mark.requirement("CAL-003", "CAL-004")
@pytest.mark.terms("Tool response")
@pytest.mark.diagram(
    "harness/domain/records.class:start",
    "harness/domain/call.state:final",
    "harness/execution/call-execution.activity:receipt",
    "harness/execution/call-execution.activity:pending",
)
@pytest.mark.parametrize("fault", ["missing-time"])
def test_invalid_receipt_cannot_finish_a_dispatched_tool(tool_session, receipt_time, fault):
    """Given delivery constraints, when a receipt violates them, then the Call remains pending."""
    session, request, dispatch = tool_session
    dispatch = replace(dispatch, result_spec=replace(dispatch.result_spec, expires_at=receipt_time))
    session = session.accept(dispatch)
    result = ToolResponse(
        session_id="session",
        call_id=request.call_id,
        received_at=receipt_time - timedelta(seconds=1),
        outcome="succeeded",
        result=7,
    )
    changes = {
        "receipt": {"call_id": "another"},
        "event-id": {"call_id": dispatch.event_id},
        "schema": {"result": "not an integer"},
        "missing-time": {"received_at": None},
        "late": {"received_at": receipt_time},
        "unknown": {"outcome": "unknown"},
    }
    with pytest.raises(ValueError):
        session.accept(replace(result, **changes[fault]).final_result())
    assert session.calls[request.call_id].start == dispatch
    assert session.calls[request.call_id].result is None
    with pytest.raises(ValueError):
        session.accept(result)
    finished = session.accept(result.final_result())
    final = finished.calls[request.call_id].result
    assert final in finished.history
    assert final.result == result.result and final.outcome == result.outcome
    assert final.call_id == request.call_id
    assert finished.call(final.call_id).request.origin == request.origin


@pytest.mark.contract
@pytest.mark.requirement("EVT-002")
@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("location", ["proposal", "receipt"])
def test_nonfinite_json_is_rejected_before_it_can_become_a_event(number, location):
    """Given nonfinite nested data, when proposed for persistence, then it is rejected."""
    with pytest.raises(ValueError):
        if location == "proposal":
            ModelToolCall(tool_call_id="tool", name="read", arguments={"nested": [number]})
        else:
            ToolResponse(session_id="s", call_id="tool", outcome="succeeded", result=[number])


@pytest.mark.contract
@pytest.mark.requirement("EVT-002")
def test_model_cannot_propose_an_unidentifiable_tool_call():
    """Given model output, when a proposed tool lacks identity, then output is invalid."""
    with pytest.raises(ValueError):
        ModelToolCall(tool_call_id="", name="read", arguments={})


@pytest.mark.contract
@pytest.mark.parametrize("name", ["input_tokens", "output_tokens"])
@pytest.mark.parametrize("value", [True, -1, 1.5, "4", float("inf")])
@pytest.mark.requirement("MOD-004")
def test_usage_is_strictly_nonnegative_integer(name, value):
    """Given malformed reported usage, when constructed, then reject without coercion."""
    with pytest.raises(ValueError):
        ModelResponseMetadata(**{name: value})


@pytest.mark.contract
@pytest.mark.parametrize("name", ["response_id", "model"])
@pytest.mark.parametrize("value", ["", " ", 5, False])
@pytest.mark.requirement("MOD-004")
def test_response_identity_is_nonblank_reported_text(name, value):
    """Given malformed response identity, when constructed, then reject it."""
    with pytest.raises(ValueError):
        ModelResponseMetadata(**{name: value})


@pytest.mark.contract
@pytest.mark.requirement("PRO-001")
@pytest.mark.terms("Profile")
@pytest.mark.diagram("harness/domain/model.class:profile")
def test_profile_is_a_standalone_configuration_template():
    """Given instructions and choices, when defining a Profile, then no Runtime is needed."""
    profile = Profile(
        name="reviewer",
        system_prompt="Read before changing",
        model=ModelSettings(name="review-model"),
        tools=("read", "search"),
    )
    assert profile.system_prompt == "Read before changing"
    assert profile.model.name == "review-model"
    assert profile.tools == ("read", "search")


@pytest.mark.contract
@pytest.mark.requirement("PRO-001")
def test_profile_rejects_duplicate_tool_choices():
    """Given repeated tool choices, when defining a Profile, then the choice is rejected."""
    with pytest.raises(ValueError):
        Profile(name="reviewer", system_prompt="Review", tools=("read", "read"))


@pytest.mark.contract
@pytest.mark.requirement("PRO-002")
@pytest.mark.parametrize("value", [True, 1.0, "1"])
def test_execution_binding_preserves_json_type_distinctions(value):
    """Given an execution setting, when its JSON type changes, then bindings are incompatible."""

    def binding(setting):
        return SessionBinding(
            tools=(
                ToolDefinition(
                    name="read", description="Read", input_schema={}, binding={"setting": setting}
                ),
            )
        )

    assert binding(1).matches(binding(1))
    assert not binding(1).matches(binding(value))


@pytest.mark.contract
@pytest.mark.requirement("EXT-003", "MOD-003")
@pytest.mark.mechanism("ProviderBinding", "SessionBinding")
@pytest.mark.parametrize("value", ["", " ", None, 1])
def test_provider_bindings_require_a_nonblank_extension_identity(value):
    """Given an invalid owner identity, when binding a provider, then reject the reference."""
    with pytest.raises(ValueError, match="extension identity"):
        ProviderBinding(provider_id="work", provider_type="adapter", extension_id=value)


@pytest.mark.contract
@pytest.mark.requirement("EXT-003", "MOD-003")
@pytest.mark.mechanism("ProviderBinding", "SessionBinding")
@pytest.mark.parametrize("fault", ["missing", "optional", "capability"])
def test_provider_bindings_must_reference_a_required_provider_extension(fault):
    """Given an invalid ownership reference, when binding, then require its declared capability."""
    binding = runtime(
        Extension(id="models", version="1", providers=(contribution(),))
    ).composition.binding
    with pytest.raises(ValueError, match="owning required provider extension"):
        if fault == "missing":
            replace(
                binding,
                providers=(replace(binding.providers[0], extension_id="missing"),),
            )
        elif fault == "optional":
            replace(binding, extensions=(replace(binding.extensions[0], required=False),))
        else:
            replace(binding, extensions=(replace(binding.extensions[0], points=()),))


@pytest.mark.contract
@pytest.mark.requirement("EXT-003")
@pytest.mark.mechanism("SessionBinding")
def test_session_binding_allows_additive_capabilities_and_nonbreaking_metadata():
    """Given compatible capability evolution, when checking matches, then allow safe resume."""
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Arguments:
        pass

    class Rule:
        def __init__(self, identity: str, *, version: str = "1", phases=("before",), binding=None):
            self.id = identity
            self.version = version
            self.phases = phases
            self.binding = {} if binding is None else binding

        def intercept(self, session, call_id, point, report=None):
            return None

    async def noop(session, call_id, point, call_next):
        return await call_next()

    saved = runtime(
        Extension(
            id="models",
            version="1",
            config={"limit": 3},
            providers=(contribution(),),
        ),
        Extension(
            id="tools",
            version="1",
            config={"strict": True},
            tools=(
                BoundTool(
                    definition=ToolDefinition(
                        name="read",
                        description="Original description",
                        input_schema={"type": "object"},
                        version="1",
                        binding={"mode": "ro"},
                    ),
                    arguments_type=Arguments,
                ),
            ),
            tool_call=CallContributions(interceptors=(Rule("approve", binding={"a": 1}),)),
        ),
    ).composition.binding
    evolved = runtime(
        Extension(
            id="models",
            version="1",
            config={"limit": 3, "new_optional": False},
            providers=(contribution(),),
            model_input=(lambda s, r, m: m,),
        ),
        Extension(
            id="tools",
            version="1",
            config={"strict": True},
            tools=(
                BoundTool(
                    definition=ToolDefinition(
                        name="read",
                        description="Updated description",
                        input_schema={"type": "object"},
                        version="1",
                        binding={"mode": "ro"},
                    ),
                    arguments_type=Arguments,
                ),
                BoundTool(
                    definition=ToolDefinition(name="write", description="New tool"),
                    arguments_type=Arguments,
                ),
            ),
            tool_call=CallContributions(
                interceptors=(Rule("approve", binding={"a": 1}),),
            ),
        ),
        Extension(
            id="extra_ext",
            version="1",
            providers=(contribution(identity="extra", provider_type="other"),),
            model_input=(lambda s, r, m: m,),
        ),
    ).composition.binding
    assert saved.matches(evolved)


@pytest.mark.contract
@pytest.mark.requirement("EXT-003")
@pytest.mark.mechanism("SessionBinding")
@pytest.mark.parametrize(
    "mutation",
    [
        "remove-tool",
        "tool-version",
        "tool-schema",
        "tool-binding",
        "remove-provider",
        "provider-type",
        "add-interceptor",
        "remove-interceptor",
        "interceptor-version",
        "interceptor-phases",
        "interceptor-config",
        "interceptor-order",
        "add-call-wrapper",
        "add-wrapper-extension",
        "remove-extension",
        "extension-optional",
        "extension-version",
        "extension-config-changed",
        "extension-config-removed",
        "extension-points-removed",
        "extension-order",
    ],
)
def test_session_binding_rejects_replay_breaking_changes(mutation):
    """Given a replay-breaking capability change, when checking matches, then reject it."""
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Arguments:
        pass

    class Rule:
        def __init__(self, identity: str, *, version: str = "1", phases=("before",), binding=None):
            self.id = identity
            self.version = version
            self.phases = phases
            self.binding = {} if binding is None else binding

        def intercept(self, session, call_id, point, report=None):
            return None

    async def noop(session, call_id, point, call_next):
        return await call_next()

    base = runtime(
        Extension(
            id="models",
            version="1",
            config={"limit": 3, "label": "a"},
            providers=(contribution(),),
            model_call=CallContributions(wrappers=(noop,)),
        ),
        Extension(
            id="tools",
            version="1",
            tools=(
                BoundTool(
                    definition=ToolDefinition(
                        name="read",
                        description="Read",
                        input_schema={"type": "object"},
                        version="1",
                        binding={"mode": "ro"},
                    ),
                    arguments_type=Arguments,
                ),
            ),
            tool_call=CallContributions(
                interceptors=(
                    Rule("first", binding={"k": 1}),
                    Rule("second", phases=("after",)),
                )
            ),
        ),
    ).composition.binding
    if mutation == "remove-tool":
        candidate = replace(base, tools=())
    elif mutation == "tool-version":
        candidate = replace(base, tools=(replace(base.tools[0], version="2"),))
    elif mutation == "tool-schema":
        candidate = replace(
            base,
            tools=(replace(base.tools[0], input_schema={"type": "object", "required": ["x"]}),),
        )
    elif mutation == "tool-binding":
        candidate = replace(base, tools=(replace(base.tools[0], binding={"mode": "rw"}),))
    elif mutation == "remove-provider":
        candidate = replace(base, providers=())
    elif mutation == "provider-type":
        candidate = replace(
            base, providers=(replace(base.providers[0], provider_type="different"),)
        )
    elif mutation == "add-interceptor":
        candidate = replace(
            base,
            interceptors=(
                *base.interceptors,
                replace(base.interceptors[0], id="third"),
            ),
        )
    elif mutation == "remove-interceptor":
        candidate = replace(base, interceptors=(base.interceptors[0],))
    elif mutation == "interceptor-version":
        candidate = replace(
            base, interceptors=(replace(base.interceptors[0], version="2"), base.interceptors[1])
        )
    elif mutation == "interceptor-phases":
        candidate = replace(
            base,
            interceptors=(
                replace(base.interceptors[0], phases=("before", "after")),
                base.interceptors[1],
            ),
        )
    elif mutation == "interceptor-config":
        candidate = replace(
            base,
            interceptors=(replace(base.interceptors[0], config={"k": 2}), base.interceptors[1]),
        )
    elif mutation == "interceptor-order":
        candidate = replace(base, interceptors=(base.interceptors[1], base.interceptors[0]))
    elif mutation == "add-call-wrapper":
        candidate = replace(
            base,
            extensions=(
                replace(
                    base.extensions[0],
                    points=(*base.extensions[0].points, "model_call:wrap:models:1"),
                ),
                base.extensions[1],
            ),
        )
    elif mutation == "add-wrapper-extension":
        candidate = runtime(
            Extension(
                id="models",
                version="1",
                config={"limit": 3, "label": "a"},
                providers=(contribution(),),
                model_call=CallContributions(wrappers=(noop,)),
            ),
            Extension(
                id="tools",
                version="1",
                tools=(
                    BoundTool(
                        definition=ToolDefinition(
                            name="read",
                            description="Read",
                            input_schema={"type": "object"},
                            version="1",
                            binding={"mode": "ro"},
                        ),
                        arguments_type=Arguments,
                    ),
                ),
                tool_call=CallContributions(
                    interceptors=(
                        Rule("first", binding={"k": 1}),
                        Rule("second", phases=("after",)),
                    )
                ),
            ),
            Extension(
                id="extra_wrapper",
                version="1",
                tool_call=CallContributions(wrappers=(noop,)),
            ),
        ).composition.binding
    elif mutation == "remove-extension":
        candidate = replace(base, providers=(), extensions=(base.extensions[1],))
    elif mutation == "extension-optional":
        candidate = replace(
            base,
            extensions=(base.extensions[0], replace(base.extensions[1], required=False)),
        )
    elif mutation == "extension-version":
        candidate = replace(
            base,
            extensions=(replace(base.extensions[0], version="2"), base.extensions[1]),
        )
    elif mutation == "extension-config-changed":
        candidate = replace(
            base,
            extensions=(
                replace(base.extensions[0], config={"limit": 4, "label": "a"}),
                base.extensions[1],
            ),
        )
    elif mutation == "extension-config-removed":
        candidate = replace(
            base,
            extensions=(replace(base.extensions[0], config={"limit": 3}), base.extensions[1]),
        )
    elif mutation == "extension-points-removed":
        candidate = replace(
            base,
            extensions=(replace(base.extensions[0], points=("providers",)), base.extensions[1]),
        )
    else:
        candidate = replace(base, extensions=(base.extensions[1], base.extensions[0]))
    assert not base.matches(candidate)
