"""Durable cross-session Memory Harness extension with explicit namespace scoping."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime

from duraagent.harness.extensions.api import (
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
)

from ._models import (
    DEFAULT_CHARS_PER_TOKEN,
    DEFAULT_DB_PATH,
    DEFAULT_MAX_INJECTED_ITEMS,
    DEFAULT_MAX_INJECTED_TOKENS,
    DEFAULT_NAMESPACE,
    DEFAULT_RECALL_LIMIT,
    MAX_RECALL_LIMIT,
    MemoryConfig,
    MemoryEntry,
    MemoryError,
    MemoryNotFoundError,
    MemorySearchHit,
    MemoryValidationError,
    normalize_tags,
    resolve_namespace,
)
from ._projection import build_memory_projector, estimate_tokens, render_memory_section
from ._store import SqliteMemoryStore
from ._tools import build_memory_tools

__all__ = [
    "DEFAULT_CHARS_PER_TOKEN",
    "DEFAULT_DB_PATH",
    "DEFAULT_MAX_INJECTED_ITEMS",
    "DEFAULT_MAX_INJECTED_TOKENS",
    "DEFAULT_NAMESPACE",
    "DEFAULT_RECALL_LIMIT",
    "MAX_RECALL_LIMIT",
    "MemoryConfig",
    "MemoryEntry",
    "MemoryError",
    "MemoryNotFoundError",
    "MemorySearchHit",
    "MemoryValidationError",
    "SqliteMemoryStore",
    "estimate_tokens",
    "memory",
    "normalize_tags",
    "register",
    "render_memory_section",
    "resolve_namespace",
]


def memory(
    config: MemoryConfig | None = None,
    *,
    store: SqliteMemoryStore | None = None,
    now: Callable[[], datetime] | None = None,
) -> Extension:
    """Create the durable cross-session Memory Harness extension."""
    settings = MemoryConfig() if config is None else config
    settings.__post_init__()
    owns_store = store is None
    active_store = (
        SqliteMemoryStore(settings.db_path, now=now) if store is None else store
    )

    async def start() -> None:
        active_store.initialize()

    async def stop() -> None:
        if owns_store:
            active_store.close()

    tools = build_memory_tools(active_store, settings) if settings.expose_tools else ()
    model_input = (
        (build_memory_projector(active_store, settings),)
        if settings.inject_context
        else ()
    )
    return Extension(
        id="builtin.memory",
        version="1",
        config=asdict(settings),
        tools=tools,
        model_input=model_input,
        start=start,
        stop=stop,
        bind_to_session=settings.expose_tools,
    )


def register(registry: ExtensionRegistry) -> ExtensionSpec:
    registry.register("builtin.memory", "1", MemoryConfig, memory)
    return ExtensionSpec(id="builtin.memory", version="1")
