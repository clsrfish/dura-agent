"""Typed telemetry configuration rejects invalid values before exporter construction."""

from dataclasses import replace

import pytest

from duraagent.harness.extensions.api import ExtensionRegistry
from duraagent.harness.extensions.builtin.telemetry import register

pytestmark = pytest.mark.contract


@pytest.mark.parametrize(
    "config",
    [
        {"enabled": 1},
        {"traces": "yes"},
        {"export_timeout": True},
        {"export_timeout": 0},
        {"export_timeout": 31},
        {"capture_content": "yes"},
        {"headers": {"Authorization": "private-token"}},
        {"endpoint": "https://secret@example.com"},
    ],
)
@pytest.mark.requirement("TEL-001", "TEL-002")
def test_typed_telemetry_config_rejects_credentials_and_invalid_values(config):
    """Given invalid observation configuration, when resolved, then reject before construction."""
    registry = ExtensionRegistry()
    spec = register(registry)
    with pytest.raises(ValueError) as caught:
        registry.configure(replace(spec, config=config))
    assert "private-token" not in str(caught.value)
