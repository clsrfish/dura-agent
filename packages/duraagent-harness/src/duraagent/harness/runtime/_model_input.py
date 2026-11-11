"""Execution input projected from an accepted Session for a model invocation."""

from __future__ import annotations

from dataclasses import dataclass, field

from duraagent.harness.domain._validation import json_equal, revalidated
from duraagent.harness.domain.aggregate_roots import Session
from duraagent.harness.domain.events import (
    ModelCallRequestEvent,
    ModelResultEvent,
    ToolCallRequestEvent,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.domain.value_objects import ModelSettings, ModelToolCall, ToolDefinition


@dataclass(frozen=True, kw_only=True)
class ModelInput:
    events: tuple[
        UserInputEvent | ModelResultEvent | ToolCallRequestEvent | ToolResultEvent, ...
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
            raise ValueError("Model input requires explicit model settings")
        if any(not isinstance(tool, ToolDefinition) for tool in self.tools):
            raise ValueError("Model input requires a validated tool catalog")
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
                event, UserInputEvent | ModelResultEvent | ToolCallRequestEvent | ToolResultEvent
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


def prepare_model_input(
    request: ModelCallRequestEvent, session: Session, tools: tuple[ToolDefinition, ...]
) -> ModelInput:
    call = session.calls.get(request.call_id)
    if not isinstance(request, ModelCallRequestEvent) or call is None or call.request != request:
        raise ValueError("Model preparation requires the exact accepted request")
    choices = session.config.tools
    if choices is not None:
        catalog = {tool.name: tool for tool in tools}
        if not set(choices) <= catalog.keys():
            raise ValueError("The Session's selected tools are not available")
        tools = tuple(catalog[name] for name in choices)
    events = []
    if call.recipient is not None:
        if not request.prompt or not request.prompt.strip():
            raise ValueError("A processing-local model requires an explicit prompt")
    else:
        for event in session.history:
            if event.event_id == request.event_id:
                break
            if isinstance(event, UserInputEvent) or (
                isinstance(event, ModelResultEvent | ToolCallRequestEvent | ToolResultEvent)
                and session.call_recipient(event.call_id) is None
            ):
                events.append(event)
    return ModelInput(
        events=tuple(events),
        prompt=request.prompt if call.recipient is not None else None,
        system_prompt=session.config.system_prompt,
        model=session.config.model,
        tools=tools,
    )
