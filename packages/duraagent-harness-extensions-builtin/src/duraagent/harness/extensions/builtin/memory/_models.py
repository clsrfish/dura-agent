"""Domain models, configuration, and namespace resolution for cross-session Memory."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime

from duraagent.harness.domain._validation import finite_json
from duraagent.harness.extensions.api import Json

DEFAULT_NAMESPACE = "default"
DEFAULT_DB_PATH = "~/.local/share/dura-agent/memory.db"
DEFAULT_MAX_INJECTED_ITEMS = 8
DEFAULT_MAX_INJECTED_TOKENS = 1024
DEFAULT_CHARS_PER_TOKEN = 4
DEFAULT_RECALL_LIMIT = 10
MAX_RECALL_LIMIT = 100


class MemoryError(Exception):
    """Base error for durable cross-session Memory operations."""


class MemoryValidationError(MemoryError, ValueError):
    """Raised when Memory configuration, scope, or arguments are invalid."""


class MemoryNotFoundError(MemoryError, LookupError):
    """Raised when a referenced memory entry does not exist in the active namespace."""


def validate_namespace(namespace: str) -> str:
    if not isinstance(namespace, str) or not namespace.strip():
        raise MemoryValidationError("Memory namespace must be a non-empty string")
    return namespace.strip()


def normalize_tags(tags: Sequence[str] | None) -> tuple[str, ...]:
    if tags is None:
        return ()
    if isinstance(tags, str):
        raise MemoryValidationError("Memory tags must be a sequence of strings")
    cleaned: set[str] = set()
    for tag in tags:
        if not isinstance(tag, str) or not tag.strip():
            raise MemoryValidationError("Each memory tag must be a non-empty string")
        cleaned.add(tag.strip().lower())
    return tuple(sorted(cleaned))


def validate_importance(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MemoryValidationError("Memory importance must be a number between 0.0 and 1.0")
    numeric = float(value)
    if not math.isfinite(numeric) or not (0.0 <= numeric <= 1.0):
        raise MemoryValidationError("Memory importance must be between 0.0 and 1.0")
    return numeric


def validate_limit(limit: int) -> int:
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not (1 <= limit <= MAX_RECALL_LIMIT)
    ):
        raise MemoryValidationError(
            f"Memory recall limit must be an integer between 1 and {MAX_RECALL_LIMIT}"
        )
    return limit


def _format_iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(UTC).isoformat()


@dataclass(frozen=True, kw_only=True)
class MemoryConfig:
    """Configuration for the durable cross-session Memory Harness extension."""

    db_path: str = DEFAULT_DB_PATH
    namespace: str = DEFAULT_NAMESPACE
    namespace_metadata_key: str | None = None
    require_session_namespace: bool = False
    inject_context: bool = True
    max_injected_items: int = DEFAULT_MAX_INJECTED_ITEMS
    max_injected_tokens: int = DEFAULT_MAX_INJECTED_TOKENS
    chars_per_token: int = DEFAULT_CHARS_PER_TOKEN
    default_recall_limit: int = DEFAULT_RECALL_LIMIT
    expose_tools: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.db_path, str) or not self.db_path.strip():
            raise MemoryValidationError("db_path must be a non-empty string")
        normalized_ns = validate_namespace(self.namespace)
        object.__setattr__(self, "namespace", normalized_ns)
        if self.namespace_metadata_key is not None:
            if (
                not isinstance(self.namespace_metadata_key, str)
                or not self.namespace_metadata_key.strip()
            ):
                raise MemoryValidationError(
                    "namespace_metadata_key must be a non-empty string or null"
                )
            object.__setattr__(self, "namespace_metadata_key", self.namespace_metadata_key.strip())
        if type(self.require_session_namespace) is not bool:
            raise MemoryValidationError("require_session_namespace must be a boolean")
        if self.require_session_namespace and self.namespace_metadata_key is None:
            raise MemoryValidationError(
                "require_session_namespace requires namespace_metadata_key to be configured"
            )
        if type(self.inject_context) is not bool:
            raise MemoryValidationError("inject_context must be a boolean")
        if (
            isinstance(self.max_injected_items, bool)
            or not isinstance(self.max_injected_items, int)
            or self.max_injected_items < 1
        ):
            raise MemoryValidationError("max_injected_items must be an integer >= 1")
        if (
            isinstance(self.max_injected_tokens, bool)
            or not isinstance(self.max_injected_tokens, int)
            or self.max_injected_tokens < 1
        ):
            raise MemoryValidationError("max_injected_tokens must be an integer >= 1")
        if (
            isinstance(self.chars_per_token, bool)
            or not isinstance(self.chars_per_token, int)
            or self.chars_per_token < 1
        ):
            raise MemoryValidationError("chars_per_token must be an integer >= 1")
        validate_limit(self.default_recall_limit)
        if type(self.expose_tools) is not bool:
            raise MemoryValidationError("expose_tools must be a boolean")


def resolve_namespace(
    config: MemoryConfig,
    session_metadata: Mapping[str, Json] | None = None,
) -> str:
    """Resolve the active memory namespace from Session metadata or static extension config."""
    key = config.namespace_metadata_key
    if key is not None:
        raw = session_metadata.get(key) if session_metadata is not None else None
        if raw is not None:
            if not isinstance(raw, str) or not raw.strip():
                raise MemoryValidationError(
                    f"Session metadata {key!r} must be a non-empty string for memory namespace"
                )
            return raw.strip()
        if config.require_session_namespace:
            raise MemoryValidationError(
                f"Session metadata must provide non-empty {key!r} for memory namespace"
            )
    return config.namespace


@dataclass(frozen=True, kw_only=True)
class MemoryEntry:
    """A durable memory fact partitioned by namespace."""

    memory_id: str
    namespace: str
    content: str
    key: str | None = None
    tags: tuple[str, ...] = ()
    importance: float = 0.5
    source_session_id: str | None = None
    metadata: dict[str, Json] = field(default_factory=dict)
    created_at: datetime
    updated_at: datetime
    expires_at: datetime | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.memory_id, str) or not self.memory_id.strip():
            raise MemoryValidationError("memory_id must be a non-empty string")
        object.__setattr__(self, "namespace", validate_namespace(self.namespace))
        if not isinstance(self.content, str) or not self.content.strip():
            raise MemoryValidationError("Memory content must be a non-empty string")
        if self.key is not None and (not isinstance(self.key, str) or not self.key.strip()):
            raise MemoryValidationError("Memory key must be a non-empty string or null")
        object.__setattr__(self, "tags", normalize_tags(self.tags))
        object.__setattr__(self, "importance", validate_importance(self.importance))
        if not isinstance(self.metadata, dict):
            raise MemoryValidationError("Memory metadata must be a JSON object")
        finite_json(self.metadata)
        object.__setattr__(self, "metadata", deepcopy(self.metadata))

    def to_dict(self) -> dict[str, Json]:
        return {
            "memory_id": self.memory_id,
            "namespace": self.namespace,
            "content": self.content,
            "key": self.key,
            "tags": list(self.tags),
            "importance": self.importance,
            "source_session_id": self.source_session_id,
            "metadata": deepcopy(self.metadata),
            "created_at": _format_iso(self.created_at),
            "updated_at": _format_iso(self.updated_at),
            "expires_at": _format_iso(self.expires_at),
        }


@dataclass(frozen=True, kw_only=True)
class MemorySearchHit:
    """A ranked memory search match."""

    entry: MemoryEntry
    score: float

    def to_dict(self) -> dict[str, Json]:
        payload = self.entry.to_dict()
        payload["score"] = round(self.score, 6)
        return payload
