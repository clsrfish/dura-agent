"""Unit tests for CompactionConfig and extension registration."""

import math

import pytest

from duraagent.harness.extensions.api import ExtensionRegistry, ExtensionSpec
from duraagent.harness.extensions.builtin.compaction import (
    DEFAULT_SUMMARY_PROMPT,
    CompactionConfig,
    compaction,
    register,
)


def test_compaction_extension_defaults_and_registration():
    extension = compaction()
    assert extension.id == "builtin.compaction"
    assert extension.version == "1"
    assert extension.bind_to_session is True
    assert extension.config == {
        "trigger_ratio": 0.8,
        "keep_recent_events": 4,
        "chars_per_token": 4,
        "max_context_tokens": None,
        "summary_prompt": DEFAULT_SUMMARY_PROMPT,
    }
    assert len(extension.model_input) == 1
    (interceptor,) = extension.model_call.interceptors
    assert interceptor.id == "context-compaction"
    assert interceptor.version == "1"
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
        {"trigger_ratio": -0.2},
        {"trigger_ratio": 1.1},
        {"trigger_ratio": math.nan},
        {"trigger_ratio": math.inf},
        {"trigger_ratio": True},
        {"keep_recent_events": 0},
        {"keep_recent_events": -1},
        {"keep_recent_events": True},
        {"keep_recent_events": 2.5},
        {"chars_per_token": 0},
        {"chars_per_token": -4},
        {"chars_per_token": False},
        {"max_context_tokens": 0},
        {"max_context_tokens": -100},
        {"max_context_tokens": True},
        {"summary_prompt": ""},
        {"summary_prompt": "   "},
    ],
)
def test_compaction_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        CompactionConfig(**kwargs)
