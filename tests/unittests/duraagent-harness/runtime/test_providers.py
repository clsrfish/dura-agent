"""Model provider resolution and invocation contract checks."""

import asyncio
from unittest.mock import Mock

import pytest

from duraagent.harness.runtime import ModelDescriptor, create_runtime
from duraagent.harness.testing import MockModelProvider
from tests._support.model_catalog import descriptor, runtime
from tests._support.spec import spec


@spec(
    given="two instances of one type",
    when="querying",
    then="return both exact independent names",
)
@pytest.mark.contract
def test_discovery_aggregates_multiple_instances_without_replaying_or_creating_sessions():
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


@spec(
    given="a changing catalog",
    when="queried",
    then="return current models without Session access",
)
@pytest.mark.contract
def test_runtime_discovers_current_models_without_storage_or_completion():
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


@spec(
    given="invalid discovery output",
    when="queried",
    then="fail rather than select an entry",
)
@pytest.mark.contract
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


@spec(
    given="a provider discovery failure",
    when="queried",
    then="retain the explicit failure",
)
@pytest.mark.contract
def test_discovery_failure_is_not_an_empty_catalog():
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
