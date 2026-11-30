"""Contract tests for builtin.subagents configuration and registration."""

from __future__ import annotations

import pytest

from duraagent.harness.extensions.api import ExtensionRegistry, ExtensionSpec
from duraagent.harness.extensions.builtin.subagents import (
    SubagentsConfig,
    register,
    subagents,
)


def test_subagents_config_defaults_and_extension_factory():
    config = SubagentsConfig()
    assert config.max_depth == 2
    assert config.max_concurrent_children == 8
    assert config.poll_interval_seconds == 0.05
    assert config.default_max_operations_per_run is None

    ext = subagents(config)
    assert ext.id == "builtin.subagents"
    assert ext.version == "1"
    assert {tool.definition.name for tool in ext.tools} == {
        "spawn_subagent",
        "get_subagent_status",
        "list_subagents",
    }
    assert ext.start is not None
    assert ext.stop is not None


def test_subagents_registry_resolves_custom_config():
    registry = ExtensionRegistry()
    spec = register(registry)
    assert spec == ExtensionSpec(id="builtin.subagents", version="1")

    ext = registry.resolve(
        ExtensionSpec(
            id=spec.id,
            version=spec.version,
            config={
                "max_depth": 3,
                "max_concurrent_children": 4,
                "poll_interval_seconds": 0.02,
                "default_max_operations_per_run": 10,
            },
        )
    )
    assert ext.config == {
        "max_depth": 3,
        "max_concurrent_children": 4,
        "poll_interval_seconds": 0.02,
        "default_max_operations_per_run": 10,
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_depth": 0},
        {"max_depth": -1},
        {"max_depth": True},
        {"max_concurrent_children": 0},
        {"max_concurrent_children": False},
        {"poll_interval_seconds": 0},
        {"poll_interval_seconds": -0.1},
        {"poll_interval_seconds": float("inf")},
        {"poll_interval_seconds": True},
        {"default_max_operations_per_run": 0},
        {"default_max_operations_per_run": True},
    ],
)
def test_subagents_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        SubagentsConfig(**kwargs)
