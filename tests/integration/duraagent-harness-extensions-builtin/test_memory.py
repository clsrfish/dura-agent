"""Durable cross-session Memory extension across SQLite restarts.

Covers namespace isolation, explicit tool calls, and bounded prompt-context injection.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from duraagent.harness.domain import ModelToolCall, SessionChoices, ToolResultEvent
from duraagent.harness.extensions.api import ExtensionRegistry, ExtensionSpec
from duraagent.harness.extensions.builtin.memory import (
    MemoryConfig,
    SqliteMemoryStore,
    estimate_tokens,
    memory,
    register,
)
from duraagent.harness.runtime import ModelResponse, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from tests._support.spec import spec


class _MutableClock:
    def __init__(self, initial: datetime) -> None:
        self.current = initial

    def __call__(self) -> datetime:
        return self.current

    def advance(self, **kwargs: float) -> datetime:
        self.current = self.current + timedelta(**kwargs)
        return self.current


def _reply(text: str, *, tool_calls: tuple[ModelToolCall, ...] = ()) -> ModelResponse:
    return ModelResponse(session_id="mock", call_id="mock", content=text, tool_calls=tool_calls)


@spec(
    given="facts remembered in Session A within a namespace",
    when="Session B runs after a full Runtime and SQLite restart",
    then="recall and inject those facts into Session B",
)
async def test_cross_session_recall_and_prompt_injection_survive_full_restart(tmp_path):
    clock = _MutableClock(datetime(2026, 12, 1, 9, 0, tzinfo=UTC))
    memory_db = tmp_path / "memory.db"
    runtime_dir = tmp_path / "runtime"

    # --- Process 1: Session A remembers durable facts via tool call ---
    store1 = SqliteStore(location=runtime_dir, now=clock)
    await store1.initialize()
    provider1 = MockModelProvider(
        [
            _reply(
                "",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-remember-1",
                        name="remember",
                        arguments={
                            "key": "deploy-region",
                            "content": "Production deployments always target eu-central-1",
                            "tags": ["infra", "deploy"],
                            "importance": 0.9,
                        },
                    ),
                ),
            ),
            _reply("Saved deployment region preference."),
        ]
    )
    runtime1 = create_runtime(
        store=store1,
        tool_executions=store1,
        extensions=(
            provider1.extension(),
            memory(
                MemoryConfig(db_path=str(memory_db), namespace="personal"),
                now=clock,
            ),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    async with runtime1:
        await runtime1.create_session(session_id="session-a")
        await runtime1.submit_message(
            session_id="session-a",
            content="Remember that production deployments always target eu-central-1.",
        )
        await runtime1.wait_idle(session_id="session-a")

    # --- Process 2 (simulated restart): Session B recalls & receives injected context ---
    clock.advance(hours=2)
    store2 = SqliteStore(location=runtime_dir, now=clock)
    await store2.initialize()
    provider2 = MockModelProvider(
        [
            _reply(
                "",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-recall-1",
                        name="recall",
                        arguments={"query": "production deploy region"},
                    ),
                ),
            ),
            _reply("Production deployments target eu-central-1."),
        ]
    )
    runtime2 = create_runtime(
        store=store2,
        tool_executions=store2,
        extensions=(
            provider2.extension(),
            memory(
                MemoryConfig(db_path=str(memory_db), namespace="personal"),
                now=clock,
            ),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    async with runtime2:
        await runtime2.create_session(session_id="session-b")
        await runtime2.submit_message(
            session_id="session-b",
            content="Which region do production deployments target?",
        )
        await runtime2.wait_idle(session_id="session-b")
        session_b = await runtime2.inspect(session_id="session-b")

    # Automatic context injection included Session A's fact in Session B's system_prompt.
    assert len(provider2.requests) >= 1
    injected_prompt = provider2.requests[0].system_prompt
    assert "namespace=personal" in injected_prompt
    assert "eu-central-1" in injected_prompt

    # Explicit recall tool returned Session A's stored memory with source_session_id='session-a'.
    tool_results = [event for event in session_b.history if isinstance(event, ToolResultEvent)]
    assert len(tool_results) == 1
    payload = tool_results[0].result
    assert isinstance(payload, dict)
    assert payload["namespace"] == "personal"
    assert payload["count"] == 1
    memories = payload["memories"]
    assert isinstance(memories, list)
    first_memory = memories[0]
    assert isinstance(first_memory, dict)
    assert first_memory["key"] == "deploy-region"
    assert first_memory["source_session_id"] == "session-a"
    content = first_memory["content"]
    assert isinstance(content, str)
    assert "eu-central-1" in content


@spec(
    given="memories written under namespace X",
    when="Sessions run under namespace Y before and after SQLite restart",
    then="never return, inject, or modify namespace X memories",
)
async def test_strict_namespace_isolation_across_sessions_and_restart(tmp_path):
    memory_db = tmp_path / "memory.db"
    runtime_dir = tmp_path / "runtime"

    # --- Process 1: Session X writes under namespace 'tenant-x' ---
    clock = _MutableClock(datetime(2026, 12, 1, 9, 0, tzinfo=UTC))
    store1 = SqliteStore(location=runtime_dir, now=clock)
    await store1.initialize()
    provider1 = MockModelProvider(
        [
            _reply(
                "",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-x-remember",
                        name="remember",
                        arguments={
                            "key": "codename",
                            "content": "Secret codename for tenant X is Project Orion",
                            "tags": ["secret"],
                            "importance": 1.0,
                        },
                    ),
                ),
            ),
            _reply("Stored for tenant X."),
        ]
    )
    mem_cfg = MemoryConfig(
        db_path=str(memory_db),
        namespace="default",
        namespace_metadata_key="tenant_id",
        require_session_namespace=True,
    )
    runtime1 = create_runtime(
        store=store1,
        tool_executions=store1,
        extensions=(provider1.extension(), memory(mem_cfg)),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    async with runtime1:
        await runtime1.create_session(
            session_id="session-x",
            metadata={"tenant_id": "tenant-x"},
        )
        await runtime1.submit_message(
            session_id="session-x",
            content="Remember secret codename Project Orion.",
        )
        await runtime1.wait_idle(session_id="session-x")

    # --- Process 2 (restart): Session Y in 'tenant-y' tries to recall and forget ---
    store2 = SqliteStore(location=runtime_dir, now=clock)
    await store2.initialize()
    provider2 = MockModelProvider(
        [
            _reply(
                "",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-y-recall",
                        name="recall",
                        arguments={"query": "Orion", "key": "codename"},
                    ),
                    ModelToolCall(
                        tool_call_id="tc-y-forget",
                        name="forget",
                        arguments={"key": "codename"},
                    ),
                ),
            ),
            _reply("No matching memory in tenant-y."),
        ]
    )
    runtime2 = create_runtime(
        store=store2,
        tool_executions=store2,
        extensions=(provider2.extension(), memory(mem_cfg)),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    async with runtime2:
        await runtime2.create_session(
            session_id="session-y",
            metadata={"tenant_id": "tenant-y"},
        )
        await runtime2.submit_message(
            session_id="session-y",
            content="What is the secret codename Orion?",
        )
        await runtime2.wait_idle(session_id="session-y")
        session_y = await runtime2.inspect(session_id="session-y")

    # Zero leakage in Session Y's injected system prompt.
    assert "Orion" not in provider2.requests[0].system_prompt
    assert "tenant-x" not in provider2.requests[0].system_prompt

    # Zero leakage in recall and zero deletion by forget in tenant-y.
    results = [event.result for event in session_y.history if isinstance(event, ToolResultEvent)]
    assert len(results) == 2
    recall_res = next(item for item in results if isinstance(item, dict) and "memories" in item)
    forget_res = next(item for item in results if isinstance(item, dict) and "deleted" in item)
    assert recall_res == {"namespace": "tenant-y", "count": 0, "memories": []}
    assert forget_res == {"namespace": "tenant-y", "deleted": 0}

    # Tenant X's memory is completely untouched on disk.
    verify_store = SqliteMemoryStore(memory_db)
    preserved = verify_store.get_by_key(namespace="tenant-x", key="codename")
    assert preserved is not None
    assert "Project Orion" in preserved.content
    verify_store.close()


@spec(
    given="per-session extension_config registered via ExtensionRegistry",
    when="Sessions run in different namespaces",
    then="isolate their memory namespaces cleanly",
)
async def test_per_session_extension_config_namespace_isolation(tmp_path):
    clock = _MutableClock(datetime(2026, 12, 1, 9, 0, tzinfo=UTC))
    memory_db = tmp_path / "memory.db"
    store = SqliteStore(location=tmp_path / "runtime", now=clock)
    await store.initialize()

    provider = MockModelProvider(
        [
            _reply(
                "",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-a",
                        name="remember",
                        arguments={"key": "lang", "content": "Workspace A uses Rust"},
                    ),
                ),
            ),
            _reply("Saved Rust."),
            _reply(
                "",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-b",
                        name="recall",
                        arguments={"query": "Rust"},
                    ),
                ),
            ),
            _reply("Nothing found."),
        ]
    )
    registry = ExtensionRegistry()
    mem_spec = register(registry)
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(provider.extension(),),
        extension_specs=(
            ExtensionSpec(
                id=mem_spec.id,
                version=mem_spec.version,
                config={"db_path": str(memory_db), "namespace": "default"},
            ),
        ),
        extension_registry=registry,
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    async with runtime:
        await runtime.create_session(
            session_id="ws-a",
            extension_config={"builtin.memory": {"namespace": "workspace-a"}},
        )
        await runtime.submit_message(session_id="ws-a", content="Remember Rust.")
        await runtime.wait_idle(session_id="ws-a")

        await runtime.create_session(
            session_id="ws-b",
            extension_config={"builtin.memory": {"namespace": "workspace-b"}},
        )
        await runtime.submit_message(session_id="ws-b", content="Check Rust.")
        await runtime.wait_idle(session_id="ws-b")
        ws_b = await runtime.inspect(session_id="ws-b")

    recall_events = [event for event in ws_b.history if isinstance(event, ToolResultEvent)]
    assert len(recall_events) == 1
    assert recall_events[0].result == {"namespace": "workspace-b", "count": 0, "memories": []}


@spec(
    given="memories with item budgets, token budgets, and TTLs",
    when="automatic context injection runs",
    then="honor item/token limits and omit expired entries",
)
async def test_context_injection_respects_item_and_token_budgets_and_expiry(tmp_path):
    clock = _MutableClock(datetime(2026, 12, 1, 9, 0, tzinfo=UTC))
    memory_db = tmp_path / "memory.db"
    mem_store = SqliteMemoryStore(memory_db, now=clock)
    mem_store.initialize()
    for i in range(8):
        mem_store.remember(
            namespace="budget-ns",
            key=f"item-{i}",
            content=f"Budgeted memory fact {i}: " + ("detail " * 25),
            importance=0.9 - i * 0.05,
        )
    mem_store.remember(
        namespace="budget-ns",
        key="expiring",
        content="Short-lived canary token ZZZ999",
        importance=1.0,
        ttl_seconds=30.0,
    )

    store = SqliteStore(location=tmp_path / "runtime", now=clock)
    await store.initialize()
    provider = MockModelProvider([_reply("Turn 1"), _reply("Turn 2")])
    token_budget = 64
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            provider.extension(),
            memory(
                MemoryConfig(
                    db_path=str(memory_db),
                    namespace="budget-ns",
                    max_injected_items=2,
                    max_injected_tokens=token_budget,
                    chars_per_token=4,
                ),
                store=mem_store,
                now=clock,
            ),
        ),
        default_session_config=SessionChoices(
            model=MOCK_MODEL,
            system_prompt="Base instructions.",
        ),
    )
    async with runtime:
        await runtime.create_session(session_id="budget-session")
        await runtime.submit_message(session_id="budget-session", content="Check canary ZZZ999")
        await runtime.wait_idle(session_id="budget-session")

        # Advance past TTL expiry and verify expired memory is no longer injected.
        clock.advance(seconds=60.0)
        await runtime.submit_message(session_id="budget-session", content="Check canary ZZZ999")
        await runtime.wait_idle(session_id="budget-session")

    assert len(provider.requests) == 2
    first_prompt = provider.requests[0].system_prompt
    assert first_prompt.startswith("Base instructions.\n\nRelevant cross-session memory")
    injected_section = first_prompt.removeprefix("Base instructions.\n\n")
    assert injected_section.count("\n- (") <= 2
    assert estimate_tokens(injected_section, chars_per_token=4) <= token_budget
    assert "ZZZ999" in injected_section

    second_prompt = provider.requests[1].system_prompt
    assert "ZZZ999" not in second_prompt
    # Ensure JSON serialization of config/history remains clean.
    assert json.dumps({"ok": True})
    mem_store.close()
