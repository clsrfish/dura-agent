"""Unit and contract tests for the builtin cross-session Memory extension."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from duraagent.harness.extensions.api import ExtensionRegistry, ExtensionSpec
from duraagent.harness.extensions.builtin.memory import (
    DEFAULT_NAMESPACE,
    MemoryConfig,
    MemoryValidationError,
    SqliteMemoryStore,
    estimate_tokens,
    memory,
    register,
    render_memory_section,
    resolve_namespace,
)
from tests._support.spec import spec


class _MutableClock:
    def __init__(self, initial: datetime) -> None:
        self.current = initial

    def __call__(self) -> datetime:
        return self.current

    def advance(self, **kwargs: float) -> datetime:
        self.current = self.current + timedelta(**kwargs)
        return self.current


@spec(
    given="default and bad MemoryConfig args",
    when="built",
    then="set defaults or raise error",
)
def test_memory_config_defaults_and_validation():
    default = MemoryConfig()
    assert default.namespace == DEFAULT_NAMESPACE
    assert default.inject_context is True
    assert default.expose_tools is True

    with pytest.raises(MemoryValidationError):
        MemoryConfig(namespace="   ")
    with pytest.raises(MemoryValidationError):
        MemoryConfig(db_path="")
    with pytest.raises(MemoryValidationError):
        MemoryConfig(max_injected_items=0)
    with pytest.raises(MemoryValidationError):
        MemoryConfig(max_injected_tokens=0)
    with pytest.raises(MemoryValidationError):
        MemoryConfig(chars_per_token=0)
    with pytest.raises(MemoryValidationError):
        MemoryConfig(require_session_namespace=True)


@spec(
    given="static or metadata namespace config",
    when="resolved",
    then="return or raise error",
)
def test_resolve_namespace_static_and_session_metadata():
    static_cfg = MemoryConfig(namespace="personal")
    assert resolve_namespace(static_cfg, {"tenant_id": "ignored"}) == "personal"

    dynamic_cfg = MemoryConfig(namespace="fallback", namespace_metadata_key="tenant_id")
    assert resolve_namespace(dynamic_cfg, {"tenant_id": "tenant-a"}) == "tenant-a"
    assert resolve_namespace(dynamic_cfg, {}) == "fallback"
    assert resolve_namespace(dynamic_cfg, None) == "fallback"

    strict_cfg = MemoryConfig(
        namespace="fallback",
        namespace_metadata_key="tenant_id",
        require_session_namespace=True,
    )
    assert resolve_namespace(strict_cfg, {"tenant_id": "tenant-b"}) == "tenant-b"
    with pytest.raises(MemoryValidationError):
        resolve_namespace(strict_cfg, {})
    with pytest.raises(MemoryValidationError):
        resolve_namespace(strict_cfg, {"tenant_id": "   "})
    with pytest.raises(MemoryValidationError):
        resolve_namespace(strict_cfg, {"tenant_id": 123})


@spec(
    given="SqliteMemoryStore",
    when="upserting and forgetting",
    then="CRUD works and empty fails",
)
def test_store_crud_key_upsert_and_forget():
    clock = _MutableClock(datetime(2026, 12, 1, 10, 0, tzinfo=UTC))
    store = SqliteMemoryStore(":memory:", now=clock)
    store.initialize()

    first = store.remember(
        namespace="default",
        key="editor",
        content="User prefers Neovim with Lua config",
        tags=["Preferences", "editor"],
        importance=0.8,
        source_session_id="session-a",
        metadata={"confidence": 0.95},
    )
    assert first.key == "editor"
    assert first.tags == ("editor", "preferences")
    assert store.get(namespace="default", memory_id=first.memory_id) == first
    assert store.get_by_key(namespace="default", key="editor") == first

    # Upserting the same key preserves memory_id and updates content + FTS index.
    clock.advance(minutes=5)
    updated = store.remember(
        namespace="default",
        key="editor",
        content="User switched to Helix editor",
        tags=["preferences", "helix"],
        importance=0.9,
        source_session_id="session-b",
    )
    assert updated.memory_id == first.memory_id
    assert updated.created_at == first.created_at
    assert updated.updated_at > first.updated_at
    assert updated.content == "User switched to Helix editor"
    assert store.recall(namespace="default", query="Neovim") == ()
    hits = store.recall(namespace="default", query="Helix")
    assert len(hits) == 1
    assert hits[0].entry.memory_id == first.memory_id

    # Forgetting with no selector is rejected to prevent accidental namespace wipe.
    with pytest.raises(MemoryValidationError):
        store.forget(namespace="default")

    second = store.remember(
        namespace="default",
        content="Deploy target is eu-central-1",
        tags=["infra", "deploy"],
    )
    assert store.forget(namespace="default", key="editor") == 1
    assert store.get(namespace="default", memory_id=first.memory_id) is None
    assert store.forget(namespace="default", tags=["infra"]) == 1
    assert store.get(namespace="default", memory_id=second.memory_id) is None
    store.close()


@spec(
    given="stored memories",
    when="recalling with filters or FTS punctuation",
    then="rank safely",
)
def test_store_search_ranking_filters_and_fts_punctuation_safety():
    clock = _MutableClock(datetime(2026, 12, 1, 10, 0, tzinfo=UTC))
    store = SqliteMemoryStore(":memory:", now=clock)
    store.initialize()

    low_match = store.remember(
        namespace="default",
        content="SQLite is used for local caching",
        tags=["db"],
        importance=0.3,
    )
    high_match = store.remember(
        namespace="default",
        content="SQLite FTS5 full-text search indexes cross-session memory entries",
        tags=["db", "memory", "fts5"],
        importance=0.9,
    )
    unrelated = store.remember(
        namespace="default",
        content="Weekly standup happens on Mondays",
        tags=["calendar"],
        importance=0.95,
    )

    hits = store.recall(namespace="default", query="SQLite FTS5 memory")
    hit_ids = [hit.entry.memory_id for hit in hits]
    assert hit_ids[0] == high_match.memory_id
    assert low_match.memory_id in hit_ids
    assert unrelated.memory_id not in hit_ids

    # Tag and min_importance filters narrow results accurately.
    filtered = store.recall(
        namespace="default",
        query="SQLite",
        tags=["fts5"],
        min_importance=0.8,
    )
    assert [hit.entry.memory_id for hit in filtered] == [high_match.memory_id]

    # Queries containing FTS5 syntax characters never raise OperationalError.
    safe_hits = store.recall(namespace="default", query='SQLite: "FTS5"* (OR NOT) ---')
    assert safe_hits[0].entry.memory_id == high_match.memory_id
    store.close()


@spec(
    given="TTL and permanent memories",
    when="time passes and purged",
    then="hide and delete TTL",
)
def test_store_expiry_and_purge():
    clock = _MutableClock(datetime(2026, 12, 1, 10, 0, tzinfo=UTC))
    store = SqliteMemoryStore(":memory:", now=clock)
    store.initialize()

    ephemeral = store.remember(
        namespace="default",
        key="otp-hint",
        content="Temporary staging token expires soon",
        ttl_seconds=60.0,
    )
    permanent = store.remember(
        namespace="default",
        key="repo-style",
        content="Keep commits atomic and verified",
    )

    assert store.get(namespace="default", memory_id=ephemeral.memory_id) is not None
    assert len(store.recall(namespace="default", query="staging")) == 1

    clock.advance(seconds=61.0)
    assert store.get(namespace="default", memory_id=ephemeral.memory_id) is None
    assert store.get_by_key(namespace="default", key="otp-hint") is None
    assert store.recall(namespace="default", query="staging") == ()
    assert [entry.memory_id for entry in store.list_memories(namespace="default")] == [
        permanent.memory_id
    ]
    assert store.purge_expired(namespace="default") == 1
    assert (
        store.get(namespace="default", memory_id=ephemeral.memory_id, include_expired=True) is None
    )
    store.close()


@spec(
    given="shared IDs across namespaces",
    when="reading or forgetting",
    then="keep them isolated",
)
def test_store_strict_namespace_isolation():
    store = SqliteMemoryStore(":memory:")
    store.initialize()

    entry_x = store.remember(
        namespace="tenant-x",
        memory_id="shared-id-1",
        key="secret-key",
        content="Tenant X confidential roadmap: Project Orion",
        tags=["confidential"],
        importance=0.9,
    )
    entry_y = store.remember(
        namespace="tenant-y",
        memory_id="shared-id-1",
        key="secret-key",
        content="Tenant Y public note: Project Vega",
        tags=["public"],
        importance=0.8,
    )

    assert store.get(namespace="tenant-x", memory_id="shared-id-1") == entry_x
    assert store.get(namespace="tenant-y", memory_id="shared-id-1") == entry_y
    assert store.recall(namespace="tenant-y", query="Orion") == ()
    assert store.recall(namespace="tenant-x", query="Vega") == ()
    assert [hit.entry.memory_id for hit in store.recall(namespace="tenant-x", query="Project")] == [
        entry_x.memory_id
    ]

    # Deleting in tenant-y never affects tenant-x even with identical key & memory_id.
    assert store.forget(namespace="tenant-y", key="secret-key") == 1
    assert store.get_by_key(namespace="tenant-y", key="secret-key") is None
    assert store.get_by_key(namespace="tenant-x", key="secret-key") == entry_x
    assert store.forget(namespace="tenant-y", tags=["confidential"]) == 0
    assert store.get(namespace="tenant-x", memory_id="shared-id-1") == entry_x
    store.close()


@spec(
    given="memory entries and budgets",
    when="rendering section",
    then="respect item/token caps",
)
def test_render_memory_section_respects_item_and_token_budgets():
    store = SqliteMemoryStore(":memory:")
    store.initialize()
    entries = tuple(
        store.remember(
            namespace="default",
            key=f"fact-{index}",
            content=f"Important persistent fact number {index}: " + ("x" * 120),
            importance=0.9 - index * 0.05,
        )
        for index in range(6)
    )

    # Item budget cap.
    item_capped = render_memory_section(
        entries,
        namespace="default",
        max_items=2,
        max_tokens=2000,
        chars_per_token=4,
    )
    assert item_capped is not None
    assert item_capped.count("\n- (") == 2

    # Token budget cap forces fewer items or truncation while staying within budget.
    token_budget = 50
    token_capped = render_memory_section(
        entries,
        namespace="default",
        max_items=6,
        max_tokens=token_budget,
        chars_per_token=4,
    )
    assert token_capped is not None
    assert estimate_tokens(token_capped, chars_per_token=4) <= token_budget

    # Budget too small for even the header yields None rather than overflowing.
    assert (
        render_memory_section(
            entries,
            namespace="default",
            max_items=6,
            max_tokens=5,
            chars_per_token=4,
        )
        is None
    )
    store.close()


@spec(
    given="memory registry and modes",
    when="resolved",
    then="expose scoped tools or projection",
)
def test_extension_registration_and_tool_surface():
    registry = ExtensionRegistry()
    spec = register(registry)
    assert spec == ExtensionSpec(id="builtin.memory", version="1")

    ext = registry.resolve(
        ExtensionSpec(
            id="builtin.memory",
            version="1",
            config={"db_path": ":memory:", "namespace": "alpha"},
        )
    )
    assert ext.id == "builtin.memory"
    assert ext.version == "1"
    tool_names = [tool.definition.name for tool in ext.tools]
    assert tool_names == ["remember", "recall", "forget"]
    # Namespace must be enforced by extension/session scope, never exposed as a model argument.
    for tool in ext.tools:
        properties = tool.definition.input_schema.get("properties", {})
        assert isinstance(properties, dict)
        assert "namespace" not in properties

    # Tool-less projection-only mode does not force session binding.
    projection_only = memory(
        MemoryConfig(db_path=":memory:", expose_tools=False, inject_context=True)
    )
    assert projection_only.tools == ()
    assert len(projection_only.model_context) == 1
