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
    assert not composed.binding.matches(reordered.binding)


@pytest.mark.contract
@pytest.mark.requirement("EXT-002", "EXT-003", "RUN-013")
@pytest.mark.mechanism("RetryPolicy", "CallContributions", "Composition")
@pytest.mark.diagram(
    "harness/extensions/contracts.class:retry",
    "harness/extensions/contracts.class:binding",
)
def test_retry_policies_compose_in_declaration_order_and_bind_as_non_deriving_points():
    """Given retry policy contributions, compose them in order and allow safe additive evolution."""
    from duraagent.harness.extensions.api import CallContributions

    first = Extension(
        id="retry-a",
        version="1",
        model_call=CallContributions(retry_policies=(lambda s, c, e, n: None,)),
    )
    second = Extension(
        id="retry-b",
        version="1",
        model_call=CallContributions(retry_policies=(lambda s, c, e, n: None,)),
        tool_call=CallContributions(retry_policies=(lambda s, c, e, n: None,)),
    )
    composed = runtime(first, second).composition
    assert len(composed.retry_policies["model_call"]) == 2
    assert len(composed.retry_policies["tool_call"]) == 1
    assert composed.binding.extensions[0].points == ("model_call:retry:0",)
    assert composed.binding.extensions[1].points == ("model_call:retry:0", "tool_call:retry:0")
    assert runtime(first).composition.binding.matches(composed.binding)
