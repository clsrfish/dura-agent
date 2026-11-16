"""Tests for _extension.py."""

from dataclasses import replace

import httpx
import pytest

from duraagent.harness.extensions.api import (
    ExtensionRegistry,
)
from duraagent.harness.extensions.github_copilot import _extension as extension_module
from duraagent.harness.extensions.github_copilot import register


@pytest.mark.parametrize(
    "config",
    [
        {"instances": []},
        {"instances": None},
        {"instances": [{"provider_id": ""}]},
        {"instances": [{"provider_id": "work"}, {"provider_id": "work"}]},
        {"instances": [{"provider_id": "work", "timeout": True}]},
        {"instances": [{"provider_id": "work", "timeout": 0}]},
        {"instances": [{"provider_id": "work", "timeout": -1.0}]},
        {"instances": [{"provider_id": "work", "timeout": "30"}]},
        {"instances": [{"provider_id": "work", "timeout": float("inf")}]},
        {"instances": [{"provider_id": "work", "credential": "not-a-real-token"}]},
        {"credentials": "not-a-real-token"},
    ],
)
def test_invalid_provider_configuration_is_rejected_before_any_adapter_construction(
    config, monkeypatch
):
    def forbidden(**kwargs):
        pytest.fail("Invalid configuration reached an adapter constructor")

    monkeypatch.setattr(extension_module, "GitHubCopilotProvider", forbidden)
    registry = ExtensionRegistry()
    declaration = register(registry)
    with pytest.raises(ValueError) as caught:
        registry.resolve_all((replace(declaration, config=config),))
    assert "not-a-real-token" not in str(caught.value)


def test_typed_multiple_instance_configuration_constructs_only_stateless_adapters(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Factory allocated a network client")

    monkeypatch.setattr(httpx, "Client", forbidden)
    monkeypatch.setattr(httpx, "AsyncClient", forbidden)
    registry = ExtensionRegistry()
    declaration = register(registry)
    extension = registry.resolve(
        replace(
            declaration,
            config={
                "instances": [
                    {"provider_id": "work", "timeout": 10},
                    {"provider_id": "personal", "timeout": 45.0},
                ]
            },
        )
    )
    assert extension.config == {
        "instances": [
            {"provider_id": "work", "timeout": 10},
            {"provider_id": "personal", "timeout": 45.0},
        ]
    }
    assert [item.provider_id for item in extension.providers] == ["work", "personal"]
    assert [item.provider.timeout for item in extension.providers] == [10.0, 45.0]
