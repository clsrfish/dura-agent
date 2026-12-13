"""Execution input projected from an accepted Session for a model invocation."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from duraagent.harness.domain._validation import json_equal, revalidated
from duraagent.harness.domain.aggregate_roots import Session
from duraagent.harness.domain.events import (
    CallStartedEvent,
    ContextCompactedEvent,
    ExternalInputEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ToolCallRequestEvent,
    ToolResultEvent,
    TurnCancelledEvent,
    UserInputEvent,
)
from duraagent.harness.domain.value_objects import ModelSettings, ModelToolCall, ToolDefinition

if TYPE_CHECKING:
    from duraagent.harness.extensions.api._contracts import ModelContextProjector


@dataclass(frozen=True, kw_only=True)
class ModelContext:
    events: tuple[
        UserInputEvent
        | ExternalInputEvent
        | ModelResultEvent
        | ToolCallRequestEvent
        | ToolResultEvent,
        ...,
    ] = ()
    prompt: str | None = None
    system_prompt: str = ""
    model: ModelSettings = field(default_factory=ModelSettings)
    tools: tuple[ToolDefinition, ...] = ()

    def __post_init__(self):
        if not isinstance(self.system_prompt, str) or (
            self.prompt is not None and not isinstance(self.prompt, str)
        ):
            raise ValueError("Model instructions and prompts must be text")
        if not isinstance(self.model, ModelSettings):
            raise ValueError("Model context requires explicit model settings")
        if any(not isinstance(tool, ToolDefinition) for tool in self.tools):
            raise ValueError("Model context requires a validated tool catalog")
        if len({tool.name for tool in self.tools}) != len(self.tools):
            raise ValueError("Model tool names must be unique")
        events = tuple(revalidated(event) for event in self.events)
        sessions = set()
        identities = set()
        pending: dict[tuple[str, str], ModelToolCall] = {}
        requests: dict[str, tuple[str, str]] = {}
        calls: set[str] = set()
        for event in events:
            if not isinstance(
                event,
                UserInputEvent
                | ExternalInputEvent
                | ModelResultEvent
                | ToolCallRequestEvent
                | ToolResultEvent,
            ):
                raise ValueError("Model conversation contains a non-conversation record")
            sessions.add(event.session_id)
            if event.event_id in identities:
                raise ValueError("Duplicate conversation Event")
            identities.add(event.event_id)
            if isinstance(event, ModelResultEvent | ToolCallRequestEvent):
                if event.call_id in calls:
                    raise ValueError("Duplicate conversation Call")
                calls.add(event.call_id)
            if isinstance(event, ModelResultEvent):
                if pending:
                    raise ValueError("Model response arrived before all preceding tool results")
                pending.update(
                    ((event.call_id, tool.tool_call_id), tool) for tool in event.tool_calls
                )
            elif isinstance(event, ToolCallRequestEvent):
                origin = event.origin
                if origin is None or (origin.status, origin.point) != ("completed", "result"):
                    raise ValueError("Conversation tool requests require a model result origin")
                key = (origin.call_id, origin.key)
                tool = pending.get(key)
                if (
                    tool is None
                    or key in requests.values()
                    or event.name != tool.name
                    or not json_equal(event.arguments, tool.arguments)
                ):
                    raise ValueError("Tool request does not match pending model output")
                requests[event.call_id] = key
            elif isinstance(event, ToolResultEvent):
                key = requests.pop(event.call_id, None)
                if key is None or key not in pending:
                    raise ValueError("Unmatched or repeated tool result")
                del pending[key]
        if len(sessions) > 1 or pending:
            raise ValueError("Conversation has mixed owners or missing tool results")
        if self.prompt is not None and self.events:
            raise ValueError("Processing-local input must not inherit conversation")
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "tools", tuple(revalidated(tool) for tool in self.tools))
        object.__setattr__(self, "model", revalidated(self.model))


type ConversationEvent = (
    UserInputEvent | ExternalInputEvent | ModelResultEvent | ToolCallRequestEvent | ToolResultEvent
)


def canonicalize_conversation_events(
    events: Sequence[ConversationEvent],
) -> tuple[ConversationEvent, ...]:
    """Order each settled model tool batch deterministically by ModelResultEvent.tool_calls."""
    ordered: list[ConversationEvent] = []
    index = 0
    total = len(events)
    while index < total:
        event = events[index]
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
            item = events[cursor]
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
            ordered.extend(events[index + 1 : cursor])
        else:
            for key in expected_keys:
                ordered.append(requests_by_key[key])
                ordered.append(results_by_key[key])
            ordered.extend(deferred_inputs)
        index = cursor
    return tuple(ordered)


def _latest_compaction_for_request(
    session: Session, request: ModelCallRequestEvent
) -> ContextCompactedEvent | None:
    latest: ContextCompactedEvent | None = None
    seen_request = False
    for event in session.history:
        if event.event_id == request.event_id:
            seen_request = True
            continue
        if isinstance(event, CallStartedEvent) and event.call_id == request.call_id:
            break
        if isinstance(event, ContextCompactedEvent):
            if seen_request and event.call_id != request.call_id:
                continue
            latest = event
    return latest


def _slice_after_event(
    session: Session,
    events: tuple[ConversationEvent, ...],
    through_event_id: str,
) -> tuple[ConversationEvent, ...]:
    for index, event in enumerate(events):
        if event.event_id == through_event_id:
            return events[index + 1 :]
    history_positions = {event.event_id: index for index, event in enumerate(session.history)}
    cutoff = history_positions.get(through_event_id)
    if cutoff is None:
        return events
    return tuple(event for event in events if history_positions.get(event.event_id, -1) > cutoff)


def prepare_model_context(
    request: ModelCallRequestEvent,
    session: Session,
    tools: tuple[ToolDefinition, ...],
    *,
    projectors: tuple[ModelContextProjector, ...] = (),
) -> ModelContext:
    call = session.calls.get(request.call_id)
    if not isinstance(request, ModelCallRequestEvent) or call is None or call.request != request:
        raise ValueError("Model preparation requires the exact accepted request")
    choices = session.config.tools
    if choices is not None:
        catalog = {tool.name: tool for tool in tools}
        if not set(choices) <= catalog.keys():
            raise ValueError("The Session's selected tools are not available")
        tools = tuple(catalog[name] for name in choices)
    events: list[ConversationEvent] = []
    is_local = call.recipient is not None
    if is_local:
        if not request.prompt or not request.prompt.strip():
            raise ValueError("A processing-local model requires an explicit prompt")
    else:
        open_model_call_id: str | None = None
        deferred_inputs: list[UserInputEvent | ExternalInputEvent] = []
        for event in session.history:
            if event.event_id == request.event_id:
                break
            if (
                isinstance(event, ModelCallRequestEvent)
                and session.call_recipient(event.call_id) is None
            ):
                if deferred_inputs:
                    events.extend(deferred_inputs)
                    deferred_inputs.clear()
                open_model_call_id = event.call_id
                continue
            if isinstance(event, TurnCancelledEvent):
                open_model_call_id = None
                if deferred_inputs:
                    events.extend(deferred_inputs)
                    deferred_inputs.clear()
                continue
            if isinstance(event, UserInputEvent | ExternalInputEvent):
                if open_model_call_id is not None:
                    deferred_inputs.append(event)
                else:
                    events.append(event)
                continue
            if (
                isinstance(event, ModelResultEvent | ToolCallRequestEvent | ToolResultEvent)
                and session.call_recipient(event.call_id) is None
            ):
                events.append(event)
                if isinstance(event, ModelResultEvent) and event.call_id == open_model_call_id:
                    open_model_call_id = None
                    if deferred_inputs:
                        events.extend(deferred_inputs)
                        deferred_inputs.clear()
        if deferred_inputs:
            events.extend(deferred_inputs)
    effective_model = (
        call.start.model
        if call.start is not None and call.start.model is not None
        else session.config_at(call.start.event_id).model
        if call.start is not None
        else session.config.model
    )
    conversation_events = canonicalize_conversation_events(events)
    system_prompt = session.config.system_prompt
    if not is_local:
        compaction = _latest_compaction_for_request(session, request)
        if compaction is not None:
            conversation_events = _slice_after_event(
                session, conversation_events, compaction.through_event_id
            )
            section = f"Compacted conversation summary:\n{compaction.summary}"
            system_prompt = f"{system_prompt}\n\n{section}" if system_prompt else section
    base = ModelContext(
        events=conversation_events,
        prompt=request.prompt if is_local else None,
        system_prompt=system_prompt,
        model=effective_model,
        tools=tools,
    )
    if not projectors:
        return base
    allowed_tools = {tool.name: tool for tool in base.tools}
    baseline_history = session.history
    current = base
    for projector in projectors:
        if not callable(projector):
            raise TypeError("Model context projector must be callable")
        session_copy = deepcopy(session)
        request_copy = deepcopy(request)
        current_copy = deepcopy(current)
        projected = projector(session_copy, request_copy, current_copy)
        if not json_equal(session_copy.history, baseline_history) or not json_equal(
            request_copy, request
        ):
            raise ValueError("ModelContext projector must not mutate Session history or request")
        if not isinstance(projected, ModelContext):
            raise TypeError("ModelContext projector must return a ModelContext")
        projected = revalidated(projected)
        if any(event.session_id != session.session_id for event in projected.events):
            raise ValueError("Projected conversation events must belong to the owning Session")
        if is_local:
            if projected.events:
                raise ValueError("Processing-local input must not inherit conversation")
            if projected.prompt is None or not projected.prompt.strip():
                raise ValueError("A processing-local model requires an explicit prompt")
        elif projected.prompt is not None:
            raise ValueError("Conversation input must not set a processing-local prompt")
        if projected.model != base.model:
            raise ValueError("ModelContext projector must not change Session model settings")
        if any(
            tool.name not in allowed_tools or not json_equal(tool, allowed_tools[tool.name])
            for tool in projected.tools
        ):
            raise ValueError("ModelContext projector introduced or altered an unauthorized tool")
        current = projected
    return current
