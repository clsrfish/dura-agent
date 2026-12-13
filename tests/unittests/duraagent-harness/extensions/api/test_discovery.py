"""Contract tests for JSON Schema reflection and extension reconciliation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

import pytest

from duraagent.harness.extensions.api import (
    DiscoveredExtension,
    Extension,
    ExtensionConfigOverride,
    ExtensionRegistry,
    ExtensionSpec,
    dataclass_json_schema,
    reconcile_extensions,
)
from tests._support.spec import spec


async def _noop() -> None:
    return None


@dataclass(frozen=True)
class _NestedOption:
    name: str
    retries: int = 2


@dataclass(frozen=True)
class _SampleConfig:
    mode: Literal["fast", "safe"] = field(
        default="safe",
        metadata={"title": "Execution Mode", "description": "How aggressively to run"},
    )
    enabled_tags: list[str] = field(default_factory=lambda: ["a"])
    api_key_env: str | None = field(
        default=None,
        metadata={"secret": True, "description": "Env var holding API key"},
    )
    nested: _NestedOption = field(default_factory=lambda: _NestedOption(name="default"))


@dataclass(frozen=True)
class _RequiredFieldConfig:
    endpoint: str


def _register_sample(registry: ExtensionRegistry) -> ExtensionSpec:
    registry.register(
        "sample",
        "1",
        _SampleConfig,
        lambda cfg: Extension(id="sample", version="1", start=_noop),
    )
    return ExtensionSpec(id="sample", version="1")


def _register_required(registry: ExtensionRegistry) -> ExtensionSpec:
    registry.register(
        "needs-config",
        "1",
        _RequiredFieldConfig,
        lambda cfg: Extension(id="needs-config", version="1", start=_noop),
    )
    return ExtensionSpec(id="needs-config", version="1")


@spec(
    given="a config dataclass",
    when="converted to schema",
    then="types and defaults match",
)
def test_dataclass_json_schema_reflects_types_defaults_and_metadata():
    schema = dataclass_json_schema(_SampleConfig)
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    props = schema["properties"]
    assert isinstance(props, dict)
    assert props["mode"] == {
        "type": "string",
        "enum": ["fast", "safe"],
        "title": "Execution Mode",
        "description": "How aggressively to run",
        "default": "safe",
    }
    enabled_tags = props["enabled_tags"]
    assert isinstance(enabled_tags, dict)
    assert enabled_tags["type"] == "array"
    assert enabled_tags["default"] == ["a"]
    api_key_env = props["api_key_env"]
    assert isinstance(api_key_env, dict)
    assert api_key_env["type"] == ["string", "null"]
    assert api_key_env["x-secret"] is True
    nested = props["nested"]
    assert isinstance(nested, dict)
    assert nested["type"] == "object"
    assert nested["required"] == ["name"]


@spec(
    given="extensions and ghost overrides",
    when="reconciled",
    then="statuses and warnings match",
)
def test_reconcile_extensions_handles_active_disabled_missing_and_required_config(caplog):
    installed = (
        DiscoveredExtension(name="sample", register=_register_sample, entry_point="test:sample"),
        DiscoveredExtension(
            name="needs-config", register=_register_required, entry_point="test:required"
        ),
    )
    overrides = {
        "ghost-active": ExtensionConfigOverride(enabled=True, config={"foo": "bar"}),
        "ghost-disabled": ExtensionConfigOverride(enabled=False, config={"foo": "baz"}),
    }

    with caplog.at_level(logging.WARNING):
        registry, active_specs, records = reconcile_extensions(installed, overrides)

    # Installed with valid defaults activates automatically
    assert [spec.id for spec in active_specs] == ["sample"]
    assert registry.schema("sample", "1")["type"] == "object"
    assert registry.defaults("sample", "1")["mode"] == "safe"

    by_id = {rec.id: rec for rec in records}
    assert set(by_id) == {"sample", "needs-config", "ghost-active"}
    assert by_id["sample"].status == "active"
    assert by_id["sample"].enabled is True
    # Missing + enabled=False is naturally pruned
    assert "ghost-disabled" not in by_id
    # Missing + enabled=True warns and does not block startup
    assert by_id["ghost-active"].status == "missing"
    assert by_id["ghost-active"].warning is not None
    assert "ghost-active" in by_id["ghost-active"].warning
    assert any("ghost-active" in rec.message for rec in caplog.records)
    # Installed with required fields stays disabled with helpful warning instead of crashing
    assert by_id["needs-config"].status == "disabled"
    assert by_id["needs-config"].warning is not None
    assert by_id["needs-config"].config_schema["required"] == ["endpoint"]


@spec(
    given="disable and config overrides",
    when="reconciled",
    then="extension states match",
)
def test_reconcile_extensions_respects_explicit_disable_and_config_override():
    installed = (
        DiscoveredExtension(name="sample", register=_register_sample, entry_point="test:sample"),
        DiscoveredExtension(
            name="needs-config", register=_register_required, entry_point="test:required"
        ),
    )
    overrides = {
        "sample": ExtensionConfigOverride(enabled=False),
        "needs-config": ExtensionConfigOverride(enabled=True, config={"endpoint": "https://x"}),
    }

    _, active_specs, records = reconcile_extensions(installed, overrides)
    assert [spec.id for spec in active_specs] == ["needs-config"]
    by_id = {rec.id: rec for rec in records}
    assert by_id["sample"].status == "disabled"
    assert by_id["sample"].enabled is False
    assert by_id["needs-config"].status == "active"
    assert by_id["needs-config"].config == {"endpoint": "https://x"}


@spec(
    given="an invalid explicit config override",
    when="reconciled",
    then="ValueError is raised",
)
def test_reconcile_extensions_rejects_invalid_explicit_override():
    installed = (
        DiscoveredExtension(name="sample", register=_register_sample, entry_point="test:sample"),
    )
    overrides = {
        "sample": ExtensionConfigOverride(enabled=True, config={"mode": "invalid-mode"}),
    }
    with pytest.raises(ValueError, match="mode"):
        reconcile_extensions(installed, overrides)


@spec(
    given="a multi-spec registrar",
    when="reconciled",
    then="each spec is registered independently",
)
def test_reconcile_extensions_expands_multi_spec_registrar():

    def _register_bundle(registry: ExtensionRegistry) -> tuple[ExtensionSpec, ...]:
        return (_register_sample(registry), _register_required(registry))

    installed = (
        DiscoveredExtension(
            name="bundle",
            register=_register_bundle,
            entry_point="test:register_bundle",
        ),
    )
    _, active_specs, records = reconcile_extensions(installed)
    assert [spec.id for spec in active_specs] == ["sample"]
    by_id = {record.id: record for record in records}
    assert set(by_id) == {"sample", "needs-config"}
    assert by_id["sample"].status == "active"
    assert by_id["needs-config"].status == "disabled"
