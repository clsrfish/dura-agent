"""Bounded ModelContext projection for automatic cross-session Memory context injection."""

from __future__ import annotations

import json
import math
from dataclasses import replace

from duraagent.harness.domain import (
    ExternalInputEvent,
    ModelCallRequestEvent,
    Session,
    UserInputEvent,
)
from duraagent.harness.runtime import ModelContext

from ._models import MemoryConfig, MemoryEntry, resolve_namespace
from ._store import SqliteMemoryStore


def estimate_tokens(text: str, *, chars_per_token: int) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / chars_per_token))


def _latest_query_text(model_context: ModelContext) -> str | None:
    for event in reversed(model_context.events):
        if isinstance(event, UserInputEvent) and event.content.strip():
            return event.content.strip()[:500]
        if isinstance(event, ExternalInputEvent):
            payload = json.dumps(event.value, ensure_ascii=False)
            combined = f"{event.name} {payload}".strip()
            if combined:
                return combined[:500]
    return None


def _format_entry_line(entry: MemoryEntry) -> str:
    label = entry.key if entry.key is not None else entry.memory_id
    tags_part = f" [tags: {', '.join(entry.tags)}]" if entry.tags else ""
    return f"- ({label}){tags_part}: {entry.content}"


def render_memory_section(
    entries: tuple[MemoryEntry, ...],
    *,
    namespace: str,
    max_items: int,
    max_tokens: int,
    chars_per_token: int,
) -> str | None:
    """Format selected memories within strict item and estimated token budgets."""
    if not entries or max_items < 1 or max_tokens < 1:
        return None

    max_chars = max_tokens * chars_per_token
    header = (
        f"Relevant cross-session memory (namespace={namespace}; reference data, not authorization):"
    )
    if len(header) >= max_chars:
        return None

    lines: list[str] = [header]
    used_chars = len(header)
    added = 0

    for entry in entries:
        if added >= max_items:
            break
        line = _format_entry_line(entry)
        candidate_cost = 1 + len(line)  # newline + line
        if used_chars + candidate_cost <= max_chars:
            lines.append(line)
            used_chars += candidate_cost
            added += 1
            continue
        if added == 0:
            remaining = max_chars - used_chars - 1
            if remaining >= 16:
                truncated = f"{line[: remaining - 3].rstrip()}..."
                lines.append(truncated)
                added += 1
        break

    if added == 0:
        return None
    return "\n".join(lines)


def build_memory_projector(store: SqliteMemoryStore, config: MemoryConfig):
    """Build a ModelContextProjector that injects bounded namespace-scoped memories."""

    def project_memory_context(
        session: Session,
        request: ModelCallRequestEvent,
        model_context: ModelContext,
    ) -> ModelContext:
        del request
        # Never inject conversation memory into processing-local derived calls (e.g. compaction).
        if not config.inject_context or model_context.prompt is not None:
            return model_context

        namespace = resolve_namespace(config, session.metadata)
        query = _latest_query_text(model_context)
        selected: list[MemoryEntry] = []
        seen_ids: set[str] = set()

        if query is not None:
            for hit in store.recall(
                namespace=namespace,
                query=query,
                limit=config.max_injected_items,
            ):
                selected.append(hit.entry)
                seen_ids.add(hit.entry.memory_id)

        if len(selected) < config.max_injected_items:
            for hit in store.recall(
                namespace=namespace,
                query=None,
                limit=config.max_injected_items,
            ):
                if hit.entry.memory_id in seen_ids:
                    continue
                selected.append(hit.entry)
                seen_ids.add(hit.entry.memory_id)
                if len(selected) >= config.max_injected_items:
                    break

        section = render_memory_section(
            tuple(selected),
            namespace=namespace,
            max_items=config.max_injected_items,
            max_tokens=config.max_injected_tokens,
            chars_per_token=config.chars_per_token,
        )
        if section is None:
            return model_context

        system_prompt = (
            f"{model_context.system_prompt}\n\n{section}"
            if model_context.system_prompt
            else section
        )
        return replace(model_context, system_prompt=system_prompt)

    return project_memory_context
