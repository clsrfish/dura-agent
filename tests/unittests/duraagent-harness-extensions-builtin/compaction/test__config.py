"""Unit tests for CompactionConfig and extension registration."""

import pytest

from duraagent.harness.extensions.api import ExtensionRegistry, ExtensionSpec
from duraagent.harness.extensions.builtin.compaction import (
    CompactionConfig,
    compaction,
    register,
)
from tests._support.spec import spec


@spec(
    given="compaction factory and registry",
    when="resolving it",
    then="wiring and config match",
)
def test_compaction_extension_registration_and_wiring():
    extension = compaction()
    assert extension.id == "builtin.compaction"
    assert extension.version == "1"
    assert len(extension.model_context) == 1
    (interceptor,) = extension.model_call
    assert interceptor.id == "context-compaction"
    assert interceptor.phases == ("before",)
    assert interceptor.binding == extension.config
    assert extension.tool_call == ()

    registry = ExtensionRegistry()
    spec = register(registry)
    assert spec == ExtensionSpec(id="builtin.compaction", version="1")
    built = registry.resolve(
        ExtensionSpec(
            id="builtin.compaction",
            version="1",
            config={"trigger_ratio": 0.75, "keep_recent_events": 2},
        )
    )
    assert built.config["trigger_ratio"] == 0.75
    assert built.config["keep_recent_events"] == 2


@spec(
    given="invalid compaction config",
    when="building CompactionConfig",
    then="raise ValueError",
)
@pytest.mark.parametrize(
    "kwargs",
    [
        {"trigger_ratio": 0.0},
        {"trigger_ratio": 1.1},
        {"keep_recent_events": 0},
        {"chars_per_token": 0},
        {"max_context_tokens": 0},
        {"summary_prompt": "   "},
    ],
)
def test_compaction_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        CompactionConfig(**kwargs)
