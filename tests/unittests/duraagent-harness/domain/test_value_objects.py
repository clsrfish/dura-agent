"""Domain value object normalization and validation contracts."""

from dataclasses import replace

import pytest

from duraagent.harness.domain import (
    ModelResponseMetadata,
    ModelToolCall,
    Profile,
    ToolResponse,
)
from duraagent.harness.extensions.api import (
    BoundTool,
    Extension,
    ProviderBinding,
    SessionBinding,
    ToolDefinition,
)
from tests._support.model_catalog import contribution, runtime
from tests._support.spec import spec


@spec(
    given="an executor failure",
    when="admitted",
    then="start and receipt constraints still apply",
)
@pytest.mark.contract
@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("timing", ["missing"])
def test_failed_executor_responses_require_a_start_and_authoritative_time(
    tool_session, receipt_time, started, timing
):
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


@spec(
    given="model output",
    when="a proposed tool lacks identity",
    then="output is invalid",
)
@pytest.mark.contract
def test_model_cannot_propose_an_unidentifiable_tool_call():
    with pytest.raises(ValueError):
        ModelToolCall(tool_call_id="", name="read", arguments={})


@spec(
    given="malformed reported usage",
    when="constructed",
    then="reject without coercion",
)
@pytest.mark.contract
@pytest.mark.parametrize("name", ["input_tokens", "output_tokens"])
@pytest.mark.parametrize("value", [True, -1, 1.5, "4", float("inf")])
def test_usage_is_strictly_nonnegative_integer(name, value):
    with pytest.raises(ValueError):
        ModelResponseMetadata(**{name: value})


@spec(
    given="malformed response identity",
    when="constructed",
    then="reject it",
)
@pytest.mark.contract
@pytest.mark.parametrize("name", ["response_id", "model"])
@pytest.mark.parametrize("value", ["", " ", 5, False])
def test_response_identity_is_nonblank_reported_text(name, value):
    with pytest.raises(ValueError):
        ModelResponseMetadata(**{name: value})


@spec(
    given="repeated tool choices",
    when="defining a Profile",
    then="the choice is rejected",
)
@pytest.mark.contract
def test_profile_rejects_duplicate_tool_choices():
    with pytest.raises(ValueError):
        Profile(name="reviewer", system_prompt="Review", tools=("read", "read"))


@spec(
    given="an execution setting",
    when="its JSON type changes",
    then="bindings are incompatible",
)
@pytest.mark.contract
@pytest.mark.parametrize("value", [True, 1.0, "1"])
def test_execution_binding_preserves_json_type_distinctions(value):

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


@spec(
    given="an invalid owner identity",
    when="binding a provider",
    then="reject the reference",
)
@pytest.mark.contract
@pytest.mark.parametrize("value", ["", " ", None, 1])
def test_provider_bindings_require_a_nonblank_extension_identity(value):
    with pytest.raises(ValueError, match="extension identity"):
        ProviderBinding(provider_id="work", provider_type="adapter", extension_id=value)


@spec(
    given="an invalid ownership reference",
    when="binding",
    then="require its declared capability",
)
@pytest.mark.contract
@pytest.mark.parametrize("fault", ["missing", "optional", "capability"])
def test_provider_bindings_must_reference_a_required_provider_extension(fault):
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


@spec(
    given="compatible capability evolution",
    when="checking matches",
    then="allow safe resume",
)
@pytest.mark.contract
def test_session_binding_allows_additive_capabilities_and_nonbreaking_metadata():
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
            tool_call=(Rule("approve", binding={"a": 1}),),
        ),
    ).composition.binding
    evolved = runtime(
        Extension(
            id="models",
            version="1",
            config={"limit": 3, "new_optional": False},
            providers=(contribution(),),
            model_context=(lambda s, r, m: m,),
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
            tool_call=(Rule("approve", binding={"a": 1}),),
        ),
        Extension(
            id="extra_ext",
            version="1",
            providers=(contribution(identity="extra", provider_type="other"),),
            model_context=(lambda s, r, m: m,),
        ),
    ).composition.binding
    assert saved.matches(evolved)


@spec(
    given="a replay-breaking capability change",
    when="checking matches",
    then="reject it",
)
@pytest.mark.contract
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
            run=(noop,),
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
            tool_call=(
                Rule("first", binding={"k": 1}),
                Rule("second", phases=("after",)),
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
