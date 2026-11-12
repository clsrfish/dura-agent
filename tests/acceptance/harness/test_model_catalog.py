"""Provider discovery is an environment query, independent of Session execution."""

import asyncio
from itertools import product
from unittest.mock import Mock

import pytest

from duraagent.harness.runtime import ModelDescriptor, create_runtime
from duraagent.harness.testing import MockModelProvider


def descriptor(**fields):
    return ModelDescriptor(
        **{
            "provider_id": "work",
            "provider_type": "provider",
            "vendor": "vendor",
            "model_id": "model",
            **fields,
        }
    )


pytestmark = pytest.mark.acceptance


@pytest.mark.requirement("MOD-003")
@pytest.mark.mechanism("ModelDescriptor")
@pytest.mark.diagram("harness/execution/contracts.class:catalog")
def test_model_identity_separates_instance_vendor_and_model_without_separator_collisions():
    """Given ambiguous components, when names are formed, then keep every coordinate distinct."""
    values = ("a", "a/b", "a%2Fb", "a b", "a+b", "\N{GREEK SMALL LETTER ALPHA}")
    models = [
        descriptor(provider_id=provider, vendor=vendor, model_id=model)
        for provider, vendor, model in product(values, repeat=3)
    ]
    assert len({model.name for model in models}) == len(models)
    assert descriptor().name == "work/vendor/model"
    assert (
        descriptor(provider_id="a/b", vendor="a%2Fb", model_id="a b").name == "a%2Fb/a%252Fb/a%20b"
    )
    assert descriptor().name == descriptor(provider_type="another-type").name
    assert descriptor().name != descriptor(provider_id="personal").name
    assert descriptor().name != descriptor(vendor="another-vendor").name
    assert descriptor().name != descriptor(model_id="another-model").name


@pytest.mark.requirement("MOD-003")
@pytest.mark.mechanism("ModelDescriptor")
@pytest.mark.parametrize("field", ["provider_id", "provider_type", "vendor", "model_id"])
@pytest.mark.parametrize("value", ["", " ", None, 7])
def test_model_coordinates_require_nonblank_text(field, value):
    """Given malformed model coordinates, when declared, then reject an unusable identity."""
    with pytest.raises(ValueError):
        descriptor(**{field: value})


@pytest.mark.requirement("MOD-003")
@pytest.mark.mechanism("Provider", "ModelDescriptor")
@pytest.mark.diagram("harness/execution/contracts.class:catalog")
def test_runtime_discovers_current_models_without_storage_or_completion():
    """Given a changing catalog, when queried, then return current models without Session access."""
    versions = [(descriptor(),), (descriptor(provider_id="personal"),), ()]

    class Catalog(MockModelProvider):
        async def models(self):
            return versions.pop(0)

    provider = Catalog([])
    runtime = create_runtime(
        provider=provider, store=Mock(spec_set=[]), tool_executions=Mock(spec_set=[])
    )
    assert asyncio.run(runtime.models()) == (descriptor(),)
    assert asyncio.run(runtime.models()) == (descriptor(provider_id="personal"),)
    assert asyncio.run(runtime.models()) == ()
    assert provider.requests == []


@pytest.mark.requirement("MOD-003")
@pytest.mark.parametrize("catalog", [(descriptor(), descriptor()), ("not a descriptor",)])
def test_runtime_rejects_malformed_or_duplicate_catalogs(catalog):
    """Given invalid discovery output, when queried, then fail rather than select an entry."""
    runtime = create_runtime(
        provider=MockModelProvider([], models=catalog),
        store=Mock(spec_set=[]),
        tool_executions=Mock(spec_set=[]),
    )
    with pytest.raises((ValueError, TypeError)):
        asyncio.run(runtime.models())


@pytest.mark.requirement("MOD-003")
def test_discovery_failure_is_not_an_empty_catalog():
    """Given a provider discovery failure, when queried, then retain the explicit failure."""
    failure = ConnectionError("Catalog unavailable")

    class Catalog(MockModelProvider):
        async def models(self):
            raise failure

    runtime = create_runtime(
        provider=Catalog([]),
        store=Mock(spec_set=[]),
        tool_executions=Mock(spec_set=[]),
    )
    with pytest.raises(ConnectionError) as caught:
        asyncio.run(runtime.models())
    assert caught.value is failure
