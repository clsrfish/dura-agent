"""Pure conversation grouping, token estimation, and ModelInput projection helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

from duraagent.harness.domain import (
    CallStartedEvent,
    ContributedEvent,
    ExternalInputEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    Session,
    ToolCallRequestEvent,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.runtime import ModelInput

INTERCEPTOR_ID = "context-compaction"
INTERCEPTOR_VERSION = "1"
COMPACTION_EVENT_NAME = "context_compacted"
DERIVATION_KEY = "compact"

type ConversationEvent = (
    UserInputEvent | ExternalInputEvent | ModelResultEvent | ToolCallRequestEvent | ToolResultEvent
)


@dataclass(frozen=True, kw_only=True)
class CompactionRecord:
    event_id: str
    call_id: str
    history_index: int
    through_event_id: str
    summary: str
    summary_call_id: str


def is_compaction_request(request: ModelCallRequestEvent) -> bool:
    origin = request.origin
    return (
        origin is not None
        and origin.status == "before"
        and origin.point == INTERCEPTOR_ID
        and origin.key == DERIVATION_KEY
    )


def _parse_compaction_event(event: ContributedEvent, history_index: int) -> CompactionRecord | None:
    if (
        event.origin_id != INTERCEPTOR_ID
        or event.hook != "model_call"
        or event.phase != "before"
        or event.name != COMPACTION_EVENT_NAME
        or not isinstance(event.value, dict)
    ):
        return None
    through_event_id = event.value.get("through_event_id")
    summary = event.value.get("summary")
    summary_call_id = event.value.get("summary_call_id")
    if (
        not isinstance(through_event_id, str)
        or not through_event_id.strip()
        or not isinstance(summary, str)
        or not summary.strip()
        or not isinstance(summary_call_id, str)
        or not summary_call_id.strip()
    ):
        return None
    return CompactionRecord(
        event_id=event.event_id,
        call_id=event.call_id,
        history_index=history_index,
        through_event_id=through_event_id,
        summary=summary,
        summary_call_id=summary_call_id,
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
        if isinstance(event, ContributedEvent):
            if seen_request and event.call_id != request.call_id:
                continue
            record = _parse_compaction_event(event, index)
            if record is not None:
                latest = record
    return latest


def has_compaction_for_call(session: Session, call_id: str) -> bool:
    return any(
        isinstance(event, ContributedEvent)
        and event.call_id == call_id
        and _parse_compaction_event(event, index) is not None
        for index, event in enumerate(session.history)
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
    ordered: list[ConversationEvent] = []
    index = 0
    total = len(raw)
    while index < total:
        event = raw[index]
        if not isinstance(event, ModelResultEvent) or not event.tool_calls:
            ordered.append(event)
            index += 1
            continue
        ordered.append(event)
        expected_keys = [(event.call_id, tool.tool_call_id) for tool in event.tool_calls]
        pending = set(expected_keys)
        requests_by_key: dict[tuple[str, str], ToolCallRequestEvent] = {}
        key_by_call_id: dict[str, tuple[str, str]] = {}
        results_by_key: dict[tuple[str, str], ToolResultEvent] = {}
        deferred_inputs: list[UserInputEvent | ExternalInputEvent] = []
        cursor = index + 1
        while cursor < total and pending:
            item = raw[cursor]
            if isinstance(item, ToolCallRequestEvent) and item.origin is not None:
                key = (item.origin.call_id, item.origin.key)
                if key in pending and key not in requests_by_key:
                    requests_by_key[key] = item
                    key_by_call_id[item.call_id] = key
                    cursor += 1
                    continue
            elif isinstance(item, ToolResultEvent):
                key = key_by_call_id.get(item.call_id)
                if key is not None and key in pending:
                    results_by_key[key] = item
                    pending.discard(key)
                    cursor += 1
                    continue
            elif isinstance(item, UserInputEvent | ExternalInputEvent):
                deferred_inputs.append(item)
                cursor += 1
                continue
            break
        if pending:
            ordered.extend(raw[index + 1 : cursor])
        else:
            for key in expected_keys:
                ordered.append(requests_by_key[key])
                ordered.append(results_by_key[key])
            ordered.extend(deferred_inputs)
        index = cursor
    return tuple(ordered)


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
    model_input: ModelInput,
) -> ModelInput:
    """Project durable compaction summaries into ModelInput without mutating Session history."""
    if model_input.prompt is not None:
        if is_compaction_request(request):
            return replace(model_input, tools=())
        return model_input

    record = latest_compaction_for_request(session, request)
    if record is None:
        return model_input

    remaining = slice_after_event(session, model_input.events, record.through_event_id)
    section = f"Compacted conversation summary:\n{record.summary}"
    system_prompt = (
        f"{model_input.system_prompt}\n\n{section}" if model_input.system_prompt else section
    )
    return replace(model_input, events=remaining, system_prompt=system_prompt)
