"""Contract tests for builtin.subagents configuration and registration."""

from __future__ import annotations

import pytest

from duraagent.harness.extensions.api import ExtensionRegistry, ExtensionSpec
from duraagent.harness.extensions.builtin.subagents import SubagentsConfig, register, subagents
from tests._support.spec import spec


@spec(
    given="subagents factory and registry",
    when="resolved",
    then="expose tools, hooks, and config",
)
def test_subagents_extension_factory_and_registry():
    ext = subagents()
    assert ext.id == "builtin.subagents"
    assert ext.version == "1"
    assert {tool.definition.name for tool in ext.tools} == {
        "spawn_subagent",
        "get_subagent_status",
        "list_subagents",
        "cleanup_subagent_workspace",
    }
    assert ext.start is not None
    assert ext.stop is not None

    registry = ExtensionRegistry()
    spec = register(registry)
    assert spec == ExtensionSpec(id="builtin.subagents", version="1")

    resolved = registry.resolve(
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
    assert resolved.config == {
        "max_depth": 3,
        "max_concurrent_children": 4,
        "poll_interval_seconds": 0.02,
        "default_max_operations_per_run": 10,
        "default_isolation": "none",
        "worktree_base_dir": None,
        "cleanup_on_complete": False,
    }


@spec(
    given="invalid subagents config",
    when="building SubagentsConfig",
    then="raise ValueError",
)
@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_depth": 0},
        {"max_concurrent_children": 0},
        {"poll_interval_seconds": 0},
        {"default_max_operations_per_run": 0},
        {"default_isolation": "docker"},
        {"worktree_base_dir": "   "},
        {"cleanup_on_complete": "yes"},
    ],
)
def test_subagents_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        SubagentsConfig(**kwargs)
