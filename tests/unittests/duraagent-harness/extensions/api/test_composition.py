"""Extension composition ordering, tool resolution, and canonical SessionBinding."""

from dataclasses import replace

import pytest

from duraagent.harness.codec import decode_event, encode_event
from duraagent.harness.domain import Session, SessionCreatedEvent
from duraagent.harness.extensions.api import Extension, ProviderBinding
from duraagent.harness.runtime import SessionConfigurationError
from tests._support.model_catalog import contribution, runtime
from tests._support.spec import spec


@spec(
    given="declared providers",
    when="persisted",
    then="retain their identities, types and owners",
)
@pytest.mark.contract
def test_provider_contributions_are_required_and_round_trip_as_detached_session_bindings():
    extension = Extension(
        id="models", version="2", config={"limit": 4}, providers=(contribution(),)
    )
    binding = runtime(extension).composition.binding
    created = SessionCreatedEvent(session_id="session", binding=binding)
    restored = Session.replay((decode_event(encode_event(created)),))
    assert restored.binding.providers == (
        ProviderBinding(provider_id="work", provider_type="adapter", extension_id="models"),
    )
    assert restored.binding.extensions[0].required
    assert restored.binding.extensions[0].points == ("providers",)
    binding.extensions[0].config["limit"] = 99
    assert restored.binding.extensions[0].config == {"limit": 4}
    assert not restored.binding.matches(
        runtime(
            replace(extension, providers=(contribution(provider_type="different"),))
        ).composition.binding
    )


@spec(
    given="colliding instance names",
    when="composed",
    then="no adapter is silently preferred",
)
@pytest.mark.contract
@pytest.mark.parametrize("within_bundle", [False, True])
def test_duplicate_provider_ids_are_rejected_even_across_adapter_types(within_bundle):
    first = contribution()
    second = contribution(provider_type="different")
    extensions = (
        (Extension(id="one", version="1", providers=(first, second)),)
        if within_bundle
        else (
            Extension(id="one", version="1", providers=(first,)),
            Extension(id="two", version="1", providers=(second,)),
        )
    )
    with pytest.raises(SessionConfigurationError, match="Duplicate provider"):
        runtime(*extensions)


@spec(
    given="model-input projector extensions",
    when="composed",
    then="preserve order in binding",
)
@pytest.mark.contract
def test_model_context_projectors_bind_in_declaration_order():
    first = Extension(id="first", version="1", model_context=(lambda s, r, m: m,))
    second = Extension(
        id="second", version="1", model_context=(lambda s, r, m: m, lambda s, r, m: m)
    )
    composed = runtime(first, second).composition
    assert len(composed.model_context_projectors) == 3
    assert [item.points for item in composed.binding.extensions] == [
        ("model_context:0",),
        ("model_context:0", "model_context:1"),
    ]
    assert all(item.required for item in composed.binding.extensions)
    reordered = runtime(second, first).composition
    assert composed.binding == reordered.binding
    assert composed.binding.matches(reordered.binding)


@spec(
    given="on_error interceptor contributions",
    when="Composition builds",
    then="compose and bind them in canonical order",
)
@pytest.mark.contract
def test_on_error_interceptors_compose_in_canonical_order():
    from duraagent.harness.runtime import Continue

    class _OnError:
        version = "1"
        phases = ("on_error",)

        @property
        def binding(self):
            return {}

        def __init__(self, identity: str):
            self.id = identity

        async def intercept(self, session, call_id, point, *, report=None, error=None, now=None):
            return Continue()

    first = Extension(id="retry-a", version="1", model_call=(_OnError("retry-a"),))
    second = Extension(
        id="retry-b",
        version="1",
        model_call=(_OnError("retry-b"),),
        tool_call=(_OnError("retry-b"),),
    )
    composed = runtime(first, second).composition
    assert [item.id for item in composed.interceptors["model_call"]] == ["retry-a", "retry-b"]
    assert [item.id for item in composed.interceptors["tool_call"]] == ["retry-b"]
    assert composed.binding.extensions[0].points == ("model_call:intercept",)
    assert composed.binding.extensions[1].points == ("model_call:intercept", "tool_call:intercept")


@spec(
    given="callable dynamic tool providers",
    when="Composition resolves tools",
    then="bind resolved tools and reject duplicate names",
)
@pytest.mark.contract
def test_dynamic_tools_provider_composes_tools_and_rejects_conflicts():
    from tests._support.extension_contracts import tool

    catalog = []
    dynamic = Extension(id="dyn", version="1", tools=lambda: tuple(catalog))
    empty = runtime(dynamic).composition
    assert empty.tools == {}
    assert empty.binding.extensions[0].points == ()
    assert not empty.binding.extensions[0].required

    catalog.append(tool())
    populated = runtime(dynamic).composition
    assert "calculate" in populated.tools
    assert populated.binding.extensions[0].points == ("tools",)
    assert populated.binding.extensions[0].required

    static = Extension(id="static", version="1", tools=(tool(),))
    with pytest.raises(SessionConfigurationError, match="Duplicate tool names"):
        runtime(static, dynamic)

    invalid = Extension(id="bad", version="1", tools=lambda: (object(),))  # type: ignore[arg-type,return-value]
    with pytest.raises(TypeError, match="BoundTool"):
        runtime(invalid)


@spec(
    given="the same extensions supplied in different orders",
    when="Composition builds",
    then="produce an identical canonical SessionBinding",
)
@pytest.mark.contract
def test_composition_canonicalizes_extension_order_for_deterministic_binding():
    from dataclasses import dataclass

    from duraagent.harness.extensions.api import BoundTool, ToolDefinition

    @dataclass(frozen=True)
    class _Empty:
        pass

    ext_alpha = Extension(
        id="alpha",
        version="1",
        tools=(BoundTool(definition=ToolDefinition(name="alpha_tool"), arguments_type=_Empty),),
    )
    ext_zeta = Extension(
        id="zeta",
        version="1",
        tools=(BoundTool(definition=ToolDefinition(name="zeta_tool"), arguments_type=_Empty),),
    )

    forward = runtime(ext_alpha, ext_zeta).composition
    reversed_order = runtime(ext_zeta, ext_alpha).composition

    assert [ext.id for ext in forward.extensions] == ["alpha", "zeta"]
    assert [ext.id for ext in reversed_order.extensions] == ["alpha", "zeta"]
    assert forward.binding == reversed_order.binding
    assert forward.binding.matches(reversed_order.binding)
