"""Pure conversation grouping, token estimation, and ModelContext projection helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

from duraagent.harness.domain import (
    CallStartedEvent,
    ContextCompactedEvent,
    ExternalInputEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    Session,
    ToolCallRequestEvent,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.runtime import (
    ConversationEvent,
    ModelContext,
    canonicalize_conversation_events,
)

INTERCEPTOR_ID = "context-compaction"
INTERCEPTOR_VERSION = "1"
DERIVATION_KEY = "compact"


@dataclass(frozen=True, kw_only=True)
class CompactionRecord:
    event_id: str
    call_id: str
    history_index: int
    through_event_id: str
    summary: str
    summary_call_id: str | None


def is_compaction_request(request: ModelCallRequestEvent) -> bool:
    origin = request.origin
    return (
        origin is not None
        and origin.status == "before"
        and origin.point == INTERCEPTOR_ID
        and origin.key == DERIVATION_KEY
    )


def _to_compaction_record(event: ContextCompactedEvent, history_index: int) -> CompactionRecord:
    return CompactionRecord(
        event_id=event.event_id,
        call_id=event.call_id,
        history_index=history_index,
        through_event_id=event.through_event_id,
        summary=event.summary,
        summary_call_id=event.summary_call_id,
    )


def latest_compaction_for_request(
    session: Session, request: ModelCallRequestEvent
) -> CompactionRecord | None:
    """Return the latest durable compaction applicable to `request`."""
    latest: CompactionRecord | None = None
    seen_request = False
    for index, event in enumerate(session.history):
        if event.event_id == request.event_id:
            seen_request = True
            continue
        if isinstance(event, CallStartedEvent) and event.call_id == request.call_id:
            break
        if isinstance(event, ContextCompactedEvent):
            if seen_request and event.call_id != request.call_id:
                continue
            latest = _to_compaction_record(event, index)
    return latest


def has_compaction_for_call(session: Session, call_id: str) -> bool:
    return any(
        isinstance(event, ContextCompactedEvent) and event.call_id == call_id
        for event in session.history
    )


def conversation_events_before(
    session: Session, request: ModelCallRequestEvent
) -> tuple[ConversationEvent, ...]:
    """Extract conversation events preceding `request` (matching harness canonical order)."""
    raw: list[ConversationEvent] = []
    for event in session.history:
        if event.event_id == request.event_id:
            break
        if isinstance(event, UserInputEvent | ExternalInputEvent) or (
            isinstance(event, ModelResultEvent | ToolCallRequestEvent | ToolResultEvent)
            and session.call_recipient(event.call_id) is None
        ):
            raw.append(event)
    return canonicalize_conversation_events(raw)


def slice_after_event(
    session: Session,
    events: tuple[ConversationEvent, ...],
    through_event_id: str,
) -> tuple[ConversationEvent, ...]:
    """Return events strictly after `through_event_id`, preserving order."""
    for index, event in enumerate(events):
        if event.event_id == through_event_id:
            return events[index + 1 :]
    history_positions = {event.event_id: index for index, event in enumerate(session.history)}
    cutoff = history_positions.get(through_event_id)
    if cutoff is None:
        return events
    return tuple(event for event in events if history_positions.get(event.event_id, -1) > cutoff)


def group_atomic_units(
    events: tuple[ConversationEvent, ...],
) -> tuple[tuple[ConversationEvent, ...], ...]:
    """Partition conversation events into atomic units that never split tool-call pairs."""
    units: list[tuple[ConversationEvent, ...]] = []
    current: list[ConversationEvent] = []
    pending: set[tuple[str, str]] = set()
    requests: dict[str, tuple[str, str]] = {}

    for event in events:
        if isinstance(event, ModelResultEvent):
            if pending:
                current.append(event)
            elif event.tool_calls:
                current = [event]
                pending.update((event.call_id, tool.tool_call_id) for tool in event.tool_calls)
            else:
                units.append((event,))
        elif isinstance(event, ToolCallRequestEvent):
            current.append(event)
            if event.origin is not None:
                requests[event.call_id] = (event.origin.call_id, event.origin.key)
        elif isinstance(event, ToolResultEvent):
            current.append(event)
            key = requests.pop(event.call_id, None)
            if key is not None:
                pending.discard(key)
            if not pending and current:
                units.append(tuple(current))
                current = []
        else:
            if pending:
                current.append(event)
            else:
                units.append((event,))

    if current:
        units.append(tuple(current))
    return tuple(units)


def select_compaction_split(
    events: tuple[ConversationEvent, ...],
    *,
    keep_recent_events: int,
) -> tuple[tuple[ConversationEvent, ...], tuple[ConversationEvent, ...]]:
    """Split events into (to_compact, to_keep) at an atomic boundary."""
    units = group_atomic_units(events)
    if len(units) <= 1:
        return (), events

    kept_count = 0
    split_unit = len(units)
    for index in range(len(units) - 1, -1, -1):
        kept_count += len(units[index])
        split_unit = index
        if kept_count >= keep_recent_events:
            break

    if split_unit <= 0:
        return (), events

    to_compact = tuple(event for unit in units[:split_unit] for event in unit)
    to_keep = tuple(event for unit in units[split_unit:] for event in unit)
    return to_compact, to_keep


def estimate_text_tokens(text: str, *, chars_per_token: int) -> int:
    if not text:
        return 0
    return (len(text) + chars_per_token - 1) // chars_per_token


def estimate_event_tokens(event: ConversationEvent, *, chars_per_token: int) -> int:
    if isinstance(event, UserInputEvent):
        return estimate_text_tokens(event.content, chars_per_token=chars_per_token)
    if isinstance(event, ExternalInputEvent):
        payload = json.dumps(
            {"source": event.source, "name": event.name, "value": event.value},
            ensure_ascii=False,
            sort_keys=True,
        )
        return estimate_text_tokens(payload, chars_per_token=chars_per_token)
    if isinstance(event, ModelResultEvent):
        parts: list[str] = []
        if event.content:
            parts.append(event.content)
        if event.error:
            parts.append(event.error)
        for tool in event.tool_calls:
            parts.append(
                json.dumps(
                    {"name": tool.name, "arguments": tool.arguments},
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        return estimate_text_tokens("\n".join(parts), chars_per_token=chars_per_token)
    if isinstance(event, ToolCallRequestEvent):
        payload = json.dumps(
            {"name": event.name, "arguments": event.arguments},
            ensure_ascii=False,
            sort_keys=True,
        )
        return estimate_text_tokens(payload, chars_per_token=chars_per_token)
    payload = json.dumps(event.result, ensure_ascii=False, sort_keys=True)
    return estimate_text_tokens(payload, chars_per_token=chars_per_token)


def estimate_active_tokens(
    session: Session,
    active_events: tuple[ConversationEvent, ...],
    *,
    last_compaction: CompactionRecord | None,
    chars_per_token: int,
) -> int:
    """Estimate current context tokens using reported ModelResponseMetadata when valid."""
    history_positions = {event.event_id: index for index, event in enumerate(session.history)}
    compaction_index = last_compaction.history_index if last_compaction is not None else -1

    last_reported_idx: int | None = None
    for index, event in enumerate(active_events):
        if (
            isinstance(event, ModelResultEvent)
            and event.metadata.input_tokens is not None
            and history_positions.get(event.event_id, -1) > compaction_index
        ):
            last_reported_idx = index

    if last_reported_idx is not None:
        reported = active_events[last_reported_idx]
        assert isinstance(reported, ModelResultEvent)
        assert reported.metadata.input_tokens is not None
        output_tokens = (
            reported.metadata.output_tokens
            if reported.metadata.output_tokens is not None
            else estimate_event_tokens(reported, chars_per_token=chars_per_token)
        )
        tail_tokens = sum(
            estimate_event_tokens(event, chars_per_token=chars_per_token)
            for event in active_events[last_reported_idx + 1 :]
        )
        return reported.metadata.input_tokens + output_tokens + tail_tokens

    total = estimate_text_tokens(session.config.system_prompt, chars_per_token=chars_per_token)
    if last_compaction is not None:
        total += estimate_text_tokens(last_compaction.summary, chars_per_token=chars_per_token)
    total += sum(
        estimate_event_tokens(event, chars_per_token=chars_per_token) for event in active_events
    )
    return total


def format_compaction_prompt(
    summary_prompt: str,
    events_to_compact: tuple[ConversationEvent, ...],
    *,
    prior_summary: str | None = None,
) -> str:
    """Build a deterministic summarization prompt from optional prior summary and events."""
    lines: list[str] = [summary_prompt.strip(), ""]
    if prior_summary is not None:
        lines.append("Previous compacted summary:")
        lines.append(prior_summary.strip())
        lines.append("")
    lines.append("Conversation segment to compact:")
    for event in events_to_compact:
        if isinstance(event, UserInputEvent):
            lines.append(f"[user] {event.content}")
        elif isinstance(event, ExternalInputEvent):
            payload = json.dumps(event.value, ensure_ascii=False, sort_keys=True)
            lines.append(f"[external:{event.source}/{event.name}] {payload}")
        elif isinstance(event, ModelResultEvent):
            if event.outcome == "succeeded":
                if event.content:
                    lines.append(f"[assistant] {event.content}")
                for tool in event.tool_calls:
                    args = json.dumps(tool.arguments, ensure_ascii=False, sort_keys=True)
                    lines.append(f"[assistant:tool_call {tool.name}] {args}")
            else:
                lines.append(f"[assistant:failed] {event.error}")
        elif isinstance(event, ToolCallRequestEvent):
            continue
        elif isinstance(event, ToolResultEvent):
            result = json.dumps(event.result, ensure_ascii=False, sort_keys=True)
            lines.append(f"[tool:{event.outcome}] {result}")
    return "\n".join(lines)


def project_compacted_input(
    session: Session,
    request: ModelCallRequestEvent,
    model_context: ModelContext,
) -> ModelContext:
    """Strip tools on derived summarization calls; core owns compaction projection."""
    if model_context.prompt is not None and is_compaction_request(request):
        return replace(model_context, tools=())
    return model_context
