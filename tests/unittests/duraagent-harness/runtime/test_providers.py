"""Provider discovery is an environment query, independent of Session execution."""

import asyncio
from unittest.mock import Mock

import pytest

from duraagent.harness.runtime import create_runtime
from duraagent.harness.testing import MockModelProvider
from tests._support.model_catalog import descriptor

pytestmark = pytest.mark.contract


@pytest.mark.requirement("MOD-003")
@pytest.mark.mechanism("Provider", "ModelDescriptor")
@pytest.mark.diagram("harness/execution/contracts.class:catalog")
def test_runtime_discovers_current_models_without_storage_or_completion():
    """Given a changing catalog, when queried, then return current models without Session access."""
    versions = [(descriptor(),), (descriptor(model_id="new-model"),), ()]

    class Catalog(MockModelProvider):
        async def models(self):
            return versions.pop(0)

    provider = Catalog([], provider_id="work", provider_type="provider")
    runtime = create_runtime(
        store=Mock(spec_set=[]),
        tool_executions=Mock(spec_set=[]),
        extensions=(provider.extension(),),
    )
    assert asyncio.run(runtime.models()) == (descriptor(),)
    assert asyncio.run(runtime.models()) == (descriptor(model_id="new-model"),)
    assert asyncio.run(runtime.models()) == ()
    assert provider.requests == []


@pytest.mark.requirement("MOD-003")
@pytest.mark.parametrize(
    "catalog",
    [
        (descriptor(), descriptor()),
        ("not a descriptor",),
        (descriptor(provider_id="foreign"),),
        (descriptor(provider_type="foreign"),),
    ],
)
def test_runtime_rejects_malformed_or_duplicate_catalogs(catalog):
    """Given invalid discovery output, when queried, then fail rather than select an entry."""
    runtime = create_runtime(
        store=Mock(spec_set=[]),
        tool_executions=Mock(spec_set=[]),
        extensions=(
            MockModelProvider(
                [], models=catalog, provider_id="work", provider_type="provider"
            ).extension(),
        ),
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
        store=Mock(spec_set=[]),
        tool_executions=Mock(spec_set=[]),
        extensions=(Catalog([]).extension(),),
    )
    with pytest.raises(ConnectionError) as caught:
        asyncio.run(runtime.models())
    assert caught.value is failure
