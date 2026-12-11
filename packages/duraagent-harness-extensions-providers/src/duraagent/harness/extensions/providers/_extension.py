"""Extension factories and registry entry points for LLM providers."""

from __future__ import annotations

import httpx

from duraagent.harness.extensions.api import (
    BoundProvider,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
)

from ._anthropic import AnthropicConfig, AnthropicProvider
from ._openai import OpenAICompatibleConfig, OpenAIConfig, OpenAIProvider


def openai(
    config: OpenAIConfig | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Extension:
    """Create a Harness Extension backed by the OpenAI Chat Completions API."""
    settings = OpenAIConfig() if config is None else config
    provider = OpenAIProvider(
        settings,
        provider_type="openai",
        require_api_key=True,
        transport=transport,
    )
    return Extension(
        id="providers.openai",
        version="1",
        config=settings.public_config(),
        providers=(
            BoundProvider(
                provider_id=settings.provider_id,
                provider_type="openai",
                provider=provider,
            ),
        ),
    )


def openai_compatible(
    config: OpenAICompatibleConfig,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Extension:
    """Create a Harness Extension backed by an OpenAI-compatible Chat Completions endpoint."""
    provider = OpenAIProvider(
        config,
        provider_type="openai-compatible",
        require_api_key=False,
        transport=transport,
    )
    return Extension(
        id="providers.openai-compatible",
        version="1",
        config=config.public_config(),
        providers=(
            BoundProvider(
                provider_id=config.provider_id,
                provider_type="openai-compatible",
                provider=provider,
            ),
        ),
    )


def anthropic(
    config: AnthropicConfig | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Extension:
    """Create a Harness Extension backed by the Anthropic Messages API."""
    settings = AnthropicConfig() if config is None else config
    provider = AnthropicProvider(settings, transport=transport)
    return Extension(
        id="providers.anthropic",
        version="1",
        config=settings.public_config(),
        providers=(
            BoundProvider(
                provider_id=settings.provider_id,
                provider_type="anthropic",
                provider=provider,
            ),
        ),
    )


def register(registry: ExtensionRegistry) -> tuple[ExtensionSpec, ...]:
    """Register all LLM provider extensions bundled in duraagent-harness-extensions-providers."""
    registry.register("providers.openai", "1", OpenAIConfig, openai)
    registry.register("providers.openai-compatible", "1", OpenAICompatibleConfig, openai_compatible)
    registry.register("providers.anthropic", "1", AnthropicConfig, anthropic)
    return (
        ExtensionSpec(id="providers.openai", version="1", default_enabled=False),
        ExtensionSpec(id="providers.openai-compatible", version="1", default_enabled=False),
        ExtensionSpec(id="providers.anthropic", version="1", default_enabled=False),
    )
