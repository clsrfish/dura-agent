"""Harness tools for explicit cross-session Memory operations (remember, recall, forget)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from duraagent.harness.extensions.api import BoundTool, Json, ToolContext, ToolDefinition

from ._models import MAX_RECALL_LIMIT, MemoryConfig, MemoryValidationError, resolve_namespace
from ._store import SqliteMemoryStore


@dataclass(frozen=True)
class RememberArguments:
    content: str
    key: str | None = None
    tags: list[str] | None = None
    importance: float = 0.5
    ttl_seconds: float | None = None
    expires_at: str | None = None
    metadata: dict[str, Json] | None = None


@dataclass(frozen=True)
class RecallArguments:
    query: str | None = None
    tags: list[str] | None = None
    key: str | None = None
    min_importance: float | None = None
    limit: int | None = None


@dataclass(frozen=True)
class ForgetArguments:
    memory_id: str | None = None
    key: str | None = None
    tags: list[str] | None = None


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise MemoryValidationError("expires_at must be an ISO-8601 timestamp string or null")
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError as error:
        raise MemoryValidationError(f"Invalid ISO-8601 expires_at timestamp: {value!r}") from error
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def build_memory_tools(
    store: SqliteMemoryStore,
    config: MemoryConfig,
) -> tuple[BoundTool, ...]:
    """Build namespace-enforced remember, recall, and forget tools."""

    async def remember_handler(arguments: RememberArguments, context: ToolContext) -> Json:
        namespace = resolve_namespace(config, context.session_metadata)
        entry = store.remember(
            namespace=namespace,
            content=arguments.content,
            key=arguments.key,
            tags=() if arguments.tags is None else arguments.tags,
            importance=arguments.importance,
            source_session_id=context.session_id,
            metadata=arguments.metadata,
            ttl_seconds=arguments.ttl_seconds,
            expires_at=_parse_iso_datetime(arguments.expires_at),
        )
        return entry.to_dict()

    async def recall_handler(arguments: RecallArguments, context: ToolContext) -> Json:
        namespace = resolve_namespace(config, context.session_metadata)
        limit = config.default_recall_limit if arguments.limit is None else arguments.limit
        hits = store.recall(
            namespace=namespace,
            query=arguments.query,
            tags=() if arguments.tags is None else arguments.tags,
            key=arguments.key,
            min_importance=arguments.min_importance,
            limit=limit,
        )
        return {
            "namespace": namespace,
            "count": len(hits),
            "memories": [hit.to_dict() for hit in hits],
        }

    async def forget_handler(arguments: ForgetArguments, context: ToolContext) -> Json:
        namespace = resolve_namespace(config, context.session_metadata)
        deleted = store.forget(
            namespace=namespace,
            memory_id=arguments.memory_id,
            key=arguments.key,
            tags=() if arguments.tags is None else arguments.tags,
        )
        return {
            "namespace": namespace,
            "deleted": deleted,
        }

    return (
        BoundTool(
            definition=ToolDefinition(
                name="remember",
                description=(
                    "Store or update a durable cross-session memory fact in the current "
                    "namespace. Supplying an existing key updates that memory in place."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "content": {"type": "string"},
                        "key": {"type": ["string", "null"]},
                        "tags": {
                            "type": ["array", "null"],
                            "items": {"type": "string"},
                        },
                        "importance": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "ttl_seconds": {"type": ["number", "null"], "exclusiveMinimum": 0.0},
                        "expires_at": {"type": ["string", "null"]},
                        "metadata": {"type": ["object", "null"]},
                    },
                    "required": ["content"],
                    "additionalProperties": False,
                },
            ),
            arguments_type=RememberArguments,
            handler=remember_handler,
        ),
        BoundTool(
            definition=ToolDefinition(
                name="recall",
                description=(
                    "Search and retrieve durable cross-session memories in the current "
                    "namespace by full-text query, tags, key, or importance."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": ["string", "null"]},
                        "tags": {
                            "type": ["array", "null"],
                            "items": {"type": "string"},
                        },
                        "key": {"type": ["string", "null"]},
                        "min_importance": {
                            "type": ["number", "null"],
                            "minimum": 0.0,
                            "maximum": 1.0,
                        },
                        "limit": {
                            "type": ["integer", "null"],
                            "minimum": 1,
                            "maximum": MAX_RECALL_LIMIT,
                        },
                    },
                    "additionalProperties": False,
                },
            ),
            arguments_type=RecallArguments,
            handler=recall_handler,
        ),
        BoundTool(
            definition=ToolDefinition(
                name="forget",
                description=(
                    "Delete durable cross-session memories in the current namespace "
                    "matching memory_id, key, or tags."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "memory_id": {"type": ["string", "null"]},
                        "key": {"type": ["string", "null"]},
                        "tags": {
                            "type": ["array", "null"],
                            "items": {"type": "string"},
                        },
                    },
                    "additionalProperties": False,
                },
            ),
            arguments_type=ForgetArguments,
            handler=forget_handler,
        ),
    )
