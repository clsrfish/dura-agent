"""Reusable automatic backoff retry extension for transient provider/transport failures."""

from __future__ import annotations

from dataclasses import asdict

from duraagent.harness.extensions.api import (
    CallContributions,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
)

from ._config import DEFAULT_RETRYABLE_STATUS_CODES, RetryConfig
from ._policy import backoff_retry_policy, parse_retry_after

__all__ = [
    "DEFAULT_RETRYABLE_STATUS_CODES",
    "RetryConfig",
    "backoff_retry_policy",
    "parse_retry_after",
    "register",
    "retry",
]


def retry(config: RetryConfig | None = None) -> Extension:
    """Schedule durable exponential backoff retries for transient failures."""
    settings = RetryConfig() if config is None else config
    settings.__post_init__()
    policy = backoff_retry_policy(settings)
    return Extension(
        id="builtin.retry",
        version="1",
        config=asdict(settings),
        model_call=CallContributions(retry_policies=(policy,))
        if settings.apply_to_model_calls
        else CallContributions(),
        tool_call=CallContributions(retry_policies=(policy,))
        if settings.apply_to_tool_calls
        else CallContributions(),
    )


def register(registry: ExtensionRegistry) -> ExtensionSpec:
    registry.register("builtin.retry", "1", RetryConfig, retry)
    return ExtensionSpec(id="builtin.retry", version="1")
