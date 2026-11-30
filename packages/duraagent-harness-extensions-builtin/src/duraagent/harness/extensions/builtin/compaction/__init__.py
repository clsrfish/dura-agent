"""Durable, projection-based context compaction extension."""

from __future__ import annotations

from dataclasses import asdict

from duraagent.harness.extensions.api import (
    CallContributions,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
)

from ._config import DEFAULT_SUMMARY_PROMPT, CompactionConfig
from ._interceptor import ContextCompaction
from ._projection import COMPACTION_EVENT_NAME, project_compacted_input

__all__ = [
    "COMPACTION_EVENT_NAME",
    "DEFAULT_SUMMARY_PROMPT",
    "CompactionConfig",
    "compaction",
    "register",
]


def compaction(config: CompactionConfig | None = None) -> Extension:
    """Compact older conversation history via durable derived calls and ModelInput projection."""
    settings = CompactionConfig() if config is None else config
    settings.__post_init__()
    return Extension(
        id="builtin.compaction",
        version="1",
        config=asdict(settings),
        model_input=(project_compacted_input,),
        model_call=CallContributions(interceptors=(ContextCompaction(settings),)),
    )


def register(registry: ExtensionRegistry) -> ExtensionSpec:
    registry.register("builtin.compaction", "1", CompactionConfig, compaction)
    return ExtensionSpec(id="builtin.compaction", version="1")
