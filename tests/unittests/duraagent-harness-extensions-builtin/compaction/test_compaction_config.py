"""Unit tests for CompactionConfig."""

import pytest

from duraagent.harness.extensions.builtin.compaction import CompactionConfig
from tests._support.spec import spec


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
