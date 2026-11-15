"""Provider declarations and persisted requirements depend only on Harness contracts."""

import asyncio
from dataclasses import replace
from unittest.mock import Mock

import pytest

from duraagent.harness.codec import decode_event, encode_event
from duraagent.harness.domain import Session, SessionCreatedEvent
from duraagent.harness.extensions.api import BoundProvider, Extension, ProviderBinding
from duraagent.harness.runtime import ModelDescriptor, SessionConfigurationError, create_runtime
from duraagent.harness.testing import MockModelProvider

pytestmark = pytest.mark.acceptance


def runtime(*extensions):
    return create_runtime(
        store=Mock(spec_set=[]), tool_executions=Mock(spec_set=[]), extensions=extensions
    )


def contribution(identity="work", provider_type="adapter"):
    return BoundProvider(
        provider_id=identity, provider_type=provider_type, provider=MockModelProvider([])
    )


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


@pytest.mark.requirement("EXT-003", "MOD-003")
@pytest.mark.mechanism("ProviderBinding", "SessionBinding")
@pytest.mark.parametrize("value", ["", " ", None, 1])
def test_provider_bindings_require_a_nonblank_extension_identity(value):
    """Given an invalid owner identity, when binding a provider, then reject the reference."""
    with pytest.raises(ValueError, match="extension identity"):
        ProviderBinding(provider_id="work", provider_type="adapter", extension_id=value)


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


@pytest.mark.requirement("EXT-002", "EXT-003")
@pytest.mark.parametrize("field", ["provider_id", "provider_type"])
@pytest.mark.parametrize("value", ["", " ", None, 1])
def test_provider_contribution_coordinates_must_be_nonblank_text(field, value):
    """Given invalid contribution coordinates, when declared, then reject the unusable binding."""
    with pytest.raises(ValueError):
        replace(contribution(), **{field: value})


@pytest.mark.requirement("EXT-002", "EXT-003")
def test_provider_capabilities_cannot_be_optional_or_missing_the_provider_port():
    """Given an incomplete or optional provider, when declared, then reject that capability."""
    with pytest.raises(TypeError, match="operations"):
        replace(contribution(), provider=object())
    with pytest.raises(TypeError, match="BoundProvider"):
        Extension(id="models", version="1", providers=(object(),))
    with pytest.raises(ValueError, match="bind"):
        Extension(id="models", version="1", providers=(contribution(),), bind_to_session=False)


@pytest.mark.requirement("MOD-003", "EXT-002")
@pytest.mark.mechanism("Provider", "ModelDescriptor", "BoundProvider")
@pytest.mark.diagram("harness/execution/contracts.class:catalog")
def test_discovery_aggregates_multiple_instances_without_replaying_or_creating_sessions():
    """Given two instances of one type, when querying, then return both exact independent names."""
    providers = []
    for identity in ("personal", "work"):
        model = ModelDescriptor(
            provider_id=identity, provider_type="same", vendor="vendor", model_id="model"
        )
        providers.append(
            MockModelProvider([], models=(model,), provider_id=identity, provider_type="same")
        )
    host = runtime(*(provider.extension() for provider in providers))
    assert [item.name for item in asyncio.run(host.models())] == [
        "personal/vendor/model",
        "work/vendor/model",
    ]
    assert all(not provider.requests for provider in providers)
    assert asyncio.run(runtime().models()) == ()
