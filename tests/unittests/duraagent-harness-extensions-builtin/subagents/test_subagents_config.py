"""Contract tests for builtin.subagents configuration."""

from __future__ import annotations

import pytest

from duraagent.harness.extensions.builtin.subagents import SubagentsConfig
from tests._support.spec import spec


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
