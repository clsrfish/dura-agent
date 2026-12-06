"""Durable cross-session Memory Harness extension with explicit namespace scoping."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime

from duraagent.harness.extensions.api import (
    Extension,
    ExtensionAction,
    ExtensionRegistry,
    ExtensionSpec,
    Json,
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
    active_store = SqliteMemoryStore(settings.db_path, now=now) if store is None else store

    async def start() -> None:
        active_store.initialize()

    async def stop() -> None:
        if owns_store:
            active_store.close()

    tools = build_memory_tools(active_store, settings) if settings.expose_tools else ()
    model_input = (
        (build_memory_projector(active_store, settings),) if settings.inject_context else ()
    )

    def _ns(arguments: dict[str, Json]) -> str:
        raw = arguments.get("namespace")
        if raw is None:
            return settings.namespace
        if not isinstance(raw, str) or not raw.strip():
            raise MemoryValidationError("namespace must be a non-empty string")
        return raw.strip()

    async def list_action(arguments: dict[str, Json]) -> Json:
        namespace = _ns(arguments)
        raw_limit = arguments.get("limit")
        limit = settings.default_recall_limit if raw_limit is None else int(str(raw_limit))
        entries = active_store.list_memories(namespace=namespace, limit=limit)
        return {
            "namespace": namespace,
            "count": len(entries),
            "entries": [entry.to_dict() for entry in entries],
        }

    async def search_action(arguments: dict[str, Json]) -> Json:
        namespace = _ns(arguments)
        query = arguments.get("query")
        raw_limit = arguments.get("limit")
        limit = settings.default_recall_limit if raw_limit is None else int(str(raw_limit))
        hits = active_store.recall(
            namespace=namespace,
            query=query if isinstance(query, str) else None,
            limit=limit,
        )
        return {
            "namespace": namespace,
            "count": len(hits),
            "hits": [hit.to_dict() for hit in hits],
        }

    async def delete_action(arguments: dict[str, Json]) -> Json:
        namespace = _ns(arguments)
        memory_id = arguments.get("memory_id")
        key = arguments.get("key")
        deleted = active_store.forget(
            namespace=namespace,
            memory_id=memory_id if isinstance(memory_id, str) else None,
            key=key if isinstance(key, str) else None,
        )
        return {
            "namespace": namespace,
            "deleted": deleted,
        }

    actions = (
        ExtensionAction(
            name="list",
            description="List durable memories in a namespace.",
            input_schema={
                "type": "object",
                "properties": {
                    "namespace": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": MAX_RECALL_LIMIT},
                },
                "additionalProperties": False,
            },
            handler=list_action,
        ),
        ExtensionAction(
            name="search",
            description="Search durable memories in a namespace by full-text query.",
            input_schema={
                "type": "object",
                "properties": {
                    "namespace": {"type": "string"},
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": MAX_RECALL_LIMIT},
                },
                "additionalProperties": False,
            },
            handler=search_action,
        ),
        ExtensionAction(
            name="delete",
            description="Delete durable memories by memory_id or key in a namespace.",
            input_schema={
                "type": "object",
                "properties": {
                    "namespace": {"type": "string"},
                    "memory_id": {"type": "string"},
                    "key": {"type": "string"},
                },
                "anyOf": [{"required": ["memory_id"]}, {"required": ["key"]}],
                "additionalProperties": False,
            },
            handler=delete_action,
        ),
    )
    return Extension(
        id="builtin.memory",
        version="1",
        config=asdict(settings),
        tools=tools,
        model_input=model_input,
        actions=actions,
        start=start,
        stop=stop,
        bind_to_session=settings.expose_tools,
    )


def register(registry: ExtensionRegistry) -> ExtensionSpec:
    registry.register("builtin.memory", "1", MemoryConfig, memory)
    return ExtensionSpec(id="builtin.memory", version="1")
