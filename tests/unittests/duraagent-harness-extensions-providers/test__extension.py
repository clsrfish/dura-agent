"""Unit tests for provider extension factories and registry registrations."""

from __future__ import annotations

import pytest

from duraagent.harness.extensions.api import ExtensionRegistry, ExtensionSpec
from duraagent.harness.extensions.providers import (
    AnthropicConfig,
    OpenAICompatibleConfig,
    OpenAIConfig,
    anthropic,
    openai,
    openai_compatible,
    register,
)
from tests._support.spec import spec


@spec(
    given="provider configs with keys",
    when="built",
    then="api_key is redacted from config",
)
def test_extension_factories_redact_api_key_from_bound_config():
    oa = openai(OpenAIConfig(api_key="sk-secret", models=["gpt-4o"]))
    assert oa.id == "providers.openai"
    assert "api_key" not in oa.config
    assert oa.providers[0].provider_id == "openai"
    assert oa.providers[0].provider_type == "openai"

    compat = openai_compatible(
        OpenAICompatibleConfig(
            provider_id="vllm",
            vendor="meta",
            base_url="http://127.0.0.1:8000/v1",
            api_key="secret-token",
            models=["llama-3"],
        )
    )
    assert compat.id == "providers.openai-compatible"
    assert "api_key" not in compat.config
    assert compat.providers[0].provider_id == "vllm"
    assert compat.providers[0].provider_type == "openai-compatible"

    ant = anthropic(AnthropicConfig(api_key="sk-ant-secret", models=["claude-sonnet-4-20250514"]))
    assert ant.id == "providers.anthropic"
    assert "api_key" not in ant.config
    assert ant.providers[0].provider_id == "anthropic"
    assert ant.providers[0].provider_type == "anthropic"


@spec(
    given="registered providers",
    when="resolving specs",
    then="all three extensions build",
)
def test_registry_builds_all_three_provider_extensions():
    registry = ExtensionRegistry()
    specs = {spec.id: spec for spec in register(registry)}
    oa_spec = specs["providers.openai"]
    compat_spec = specs["providers.openai-compatible"]
    ant_spec = specs["providers.anthropic"]

    assert (
        registry.resolve(
            ExtensionSpec(id=oa_spec.id, version=oa_spec.version, config={"models": ["gpt-4o"]})
        ).id
        == "providers.openai"
    )
    assert (
        registry.resolve(
            ExtensionSpec(
                id=compat_spec.id,
                version=compat_spec.version,
                config={
                    "provider_id": "ollama",
                    "base_url": "http://127.0.0.1:11434/v1",
                    "models": ["llama3.2"],
                },
            )
        ).id
        == "providers.openai-compatible"
    )
    assert (
        registry.resolve(
            ExtensionSpec(
                id=ant_spec.id,
                version=ant_spec.version,
                config={"models": ["claude-sonnet-4-20250514"]},
            )
        ).id
        == "providers.anthropic"
    )


@spec(
    given="out-of-bounds provider config values",
    when="validated",
    then="ValueError raises",
)
@pytest.mark.parametrize(
    ("factory", "kwargs"),
    [
        (OpenAIConfig, {"base_url": "ftp://example.test/v1"}),
        (OpenAIConfig, {"timeout": 0}),
        (OpenAIConfig, {"models": ["gpt-4o", "gpt-4o"]}),
        (OpenAICompatibleConfig, {"provider_id": "vllm", "base_url": "http://127.0.0.1/v1?x=1"}),
        (AnthropicConfig, {"max_tokens": 0}),
    ],
)
def test_provider_configs_reject_invalid_boundaries(factory, kwargs):
    with pytest.raises(ValueError):
        factory(**kwargs)
