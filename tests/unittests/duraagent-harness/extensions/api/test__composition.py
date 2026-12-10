from dataclasses import replace

import pytest

from duraagent.harness.codec import decode_event, encode_event
from duraagent.harness.domain import Session, SessionCreatedEvent
from duraagent.harness.extensions.api import Extension, ProviderBinding
from duraagent.harness.runtime import SessionConfigurationError
from tests._support.model_catalog import contribution, runtime


@pytest.mark.contract
@pytest.mark.requirement("MOD-003", "EXT-002", "EXT-003")
@pytest.mark.mechanism("BoundProvider", "ProviderBinding", "Composition")
@pytest.mark.diagram(
    "harness/extensions/contracts.class:contributions",
    "harness/extensions/contracts.class:binding",
)
def test_provider_contributions_are_required_and_round_trip_as_detached_session_bindings():
    """Given declared providers, when persisted, then retain their identities, types and owners."""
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


@pytest.mark.contract
@pytest.mark.requirement("MOD-003", "EXT-002")
@pytest.mark.parametrize("within_bundle", [False, True])
def test_duplicate_provider_ids_are_rejected_even_across_adapter_types(within_bundle):
    """Given colliding instance names, when composed, then no adapter is silently preferred."""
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


@pytest.mark.contract
@pytest.mark.requirement("EXT-002", "EXT-003", "MOD-001")
@pytest.mark.mechanism("ModelInputProjector", "Composition")
@pytest.mark.diagram(
    "harness/extensions/contracts.class:projection",
    "harness/extensions/contracts.class:binding",
)
def test_model_input_projectors_bind_in_declaration_order():
    """Given model-input projector extensions, when composed, then preserve order in binding."""
    first = Extension(id="first", version="1", model_input=(lambda s, r, m: m,))
    second = Extension(id="second", version="1", model_input=(lambda s, r, m: m, lambda s, r, m: m))
    composed = runtime(first, second).composition
    assert len(composed.model_input_projectors) == 3
    assert [item.points for item in composed.binding.extensions] == [
        ("model_input:0",),
        ("model_input:0", "model_input:1"),
    ]
    assert all(item.required for item in composed.binding.extensions)
    reordered = runtime(second, first).composition
    assert composed.binding == reordered.binding
    assert composed.binding.matches(reordered.binding)


@pytest.mark.contract
@pytest.mark.requirement("EXT-002", "EXT-003", "RUN-013")
@pytest.mark.mechanism("Interceptor", "Composition")
@pytest.mark.diagram(
    "harness/extensions/contracts.class:retry",
    "harness/extensions/contracts.class:binding",
)
def test_on_error_interceptors_compose_in_canonical_order():
    """Given on_error interceptor contributions, compose them in canonical order and bind them."""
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


@pytest.mark.contract
@pytest.mark.requirement("EXT-002", "EXT-003")
def test_dynamic_tools_provider_composes_tools_and_rejects_conflicts():
    """Given callable tools, Composition resolves tools, binds them, and rejects duplicates."""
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


@pytest.mark.contract
@pytest.mark.requirement("EXT-002", "EXT-003")
def test_composition_canonicalizes_extension_order_for_deterministic_binding():
    """Given extensions in any order, Composition yields identical canonical SessionBinding."""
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
