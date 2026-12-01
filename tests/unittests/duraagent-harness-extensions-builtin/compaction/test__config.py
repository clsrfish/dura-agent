"""Unit tests for CompactionConfig and extension registration."""

import pytest

from duraagent.harness.extensions.api import ExtensionRegistry, ExtensionSpec
from duraagent.harness.extensions.builtin.compaction import (
    CompactionConfig,
    compaction,
    register,
)


def test_compaction_extension_registration_and_wiring():
    extension = compaction()
    assert extension.id == "builtin.compaction"
    assert extension.version == "1"
    assert extension.bind_to_session is True
    assert len(extension.model_input) == 1
    (interceptor,) = extension.model_call.interceptors
    assert interceptor.id == "context-compaction"
    assert interceptor.phases == ("before",)
    assert interceptor.binding == extension.config
    assert extension.tool_call.interceptors == ()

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
