"""Contract tests for builtin.retry configuration and registration."""

from __future__ import annotations

import pytest

from duraagent.harness.extensions.api import ExtensionRegistry, ExtensionSpec
from duraagent.harness.extensions.builtin.retry import (
    DEFAULT_RETRYABLE_STATUS_CODES,
    RetryConfig,
    register,
    retry,
)


def test_retry_config_defaults_and_extension_factory():
    config = RetryConfig()
    assert config.max_attempts == 3
    assert config.initial_delay_seconds == 1.0
    assert config.max_delay_seconds == 60.0
    assert config.multiplier == 2.0
    assert tuple(config.retryable_status_codes) == DEFAULT_RETRYABLE_STATUS_CODES
    assert config.apply_to_model_calls is True
    assert config.apply_to_tool_calls is False

    ext = retry(config)
    assert ext.id == "builtin.retry"
    assert ext.version == "1"
    assert len(ext.model_call.retry_policies) == 1
    assert ext.tool_call.retry_policies == ()


def test_retry_config_supports_tool_calls_and_registry():
    registry = ExtensionRegistry()
    spec = register(registry)
    assert spec.id == "builtin.retry"
    assert spec.version == "1"

    ext = registry.resolve(
        ExtensionSpec(
            id=spec.id,
            version=spec.version,
            config={
                "max_attempts": 4,
                "initial_delay_seconds": 0.5,
                "max_delay_seconds": 10.0,
                "multiplier": 2.0,
                "apply_to_model_calls": True,
                "apply_to_tool_calls": True,
            },
        )
    )
    assert len(ext.model_call.retry_policies) == 1
    assert len(ext.tool_call.retry_policies) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_attempts": 0},
        {"max_attempts": True},
        {"initial_delay_seconds": 0},
        {"initial_delay_seconds": float("inf")},
        {"initial_delay_seconds": 10.0, "max_delay_seconds": 5.0},
        {"multiplier": 0.5},
        {"retryable_status_codes": [429, 429]},
        {"retryable_status_codes": [999]},
        {"apply_to_model_calls": False, "apply_to_tool_calls": False},
    ],
)
def test_retry_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        RetryConfig(**kwargs)
