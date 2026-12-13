"""Contract tests for builtin.retry configuration."""

from __future__ import annotations

import pytest

from duraagent.harness.extensions.builtin.retry import RetryConfig
from tests._support.spec import spec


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
