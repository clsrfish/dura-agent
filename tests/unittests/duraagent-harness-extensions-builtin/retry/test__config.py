"""Contract tests for builtin.retry configuration and registration."""

from __future__ import annotations

import pytest

from duraagent.harness.extensions.api import ExtensionRegistry, ExtensionSpec
from duraagent.harness.extensions.builtin.retry import RetryConfig, register, retry
from tests._support.spec import spec


@spec(
    given="retry factory and registry",
    when="resolving custom config",
    then="wire interceptors",
)
def test_retry_extension_factory_and_registry():
    ext = retry()
    assert ext.id == "builtin.retry"
    assert ext.version == "1"
    assert len(ext.model_call) == 1
    assert ext.model_call[0].phases == ("on_error",)
    assert ext.tool_call == ()

    registry = ExtensionRegistry()
    spec = register(registry)
    assert spec == ExtensionSpec(id="builtin.retry", version="1")

    resolved = registry.resolve(
        ExtensionSpec(
            id=spec.id,
            version=spec.version,
            config={
                "max_attempts": 4,
                "initial_delay_seconds": 0.5,
                "max_delay_seconds": 10.0,
                "apply_to_tool_calls": True,
            },
        )
    )
    assert len(resolved.model_call) == 1
    assert len(resolved.tool_call) == 1


@spec(
    given="invalid retry config values",
    when="building RetryConfig",
    then="raise ValueError",
)
@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_attempts": 0},
        {"initial_delay_seconds": 0},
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
