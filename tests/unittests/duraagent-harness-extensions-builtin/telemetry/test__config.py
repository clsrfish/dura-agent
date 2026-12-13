"""Builtin OpenTelemetry configuration parsing and validation."""

from dataclasses import replace

import pytest

from duraagent.harness.extensions.api import ExtensionRegistry
from duraagent.harness.extensions.builtin.telemetry import register
from tests._support.spec import spec


@spec(
    given="invalid observation configuration",
    when="resolved",
    then="reject before construction",
)
@pytest.mark.contract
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
def test_typed_telemetry_config_rejects_credentials_and_invalid_values(config):
    registry = ExtensionRegistry()
    spec = register(registry)
    with pytest.raises(ValueError) as caught:
        registry.configure(replace(spec, config=config))
    assert "private-token" not in str(caught.value)
