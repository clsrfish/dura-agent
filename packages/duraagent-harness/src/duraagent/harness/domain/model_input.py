"""Prepared model-input value and pure selection from an accepted Session."""

from __future__ import annotations

from dataclasses import dataclass, field

from ._validation import revalidated
from .aggregate_roots import Session
from .events import ModelCallRequestEvent, ModelResultEvent, ToolResultEvent, UserInputEvent
from .value_objects import ModelSettings, ToolDefinition


@dataclass(frozen=True, kw_only=True)
class ModelInput:
    events: tuple[UserInputEvent | ModelResultEvent | ToolResultEvent, ...] = ()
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
        pending: set[tuple[str, str]] = set()
        for event in events:
            if not isinstance(event, UserInputEvent | ModelResultEvent | ToolResultEvent):
                raise ValueError("Model conversation contains a non-conversation record")
            sessions.add(event.session_id)
            if event.event_id in identities:
                raise ValueError("Duplicate conversation Event")
            identities.add(event.event_id)
            if isinstance(event, ModelResultEvent):
                if pending:
                    raise ValueError("Model response arrived before all preceding tool results")
                pending.update(
                    (event.call_id, proposal.proposal_id) for proposal in event.tool_calls
                )
            elif isinstance(event, ToolResultEvent):
                if event.model_call_id is None or event.proposal_id is None:
                    raise ValueError("Conversation tool results require their proposal origin")
                origin = (event.model_call_id, event.proposal_id)
                if origin not in pending:
                    raise ValueError("Unmatched or repeated tool result")
                pending.remove(origin)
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
                isinstance(event, ModelResultEvent | ToolResultEvent)
                and session.calls[event.call_id].recipient is None
            ):
                events.append(event)
    return ModelInput(
        events=tuple(events),
        prompt=request.prompt if call.recipient is not None else None,
        system_prompt=session.config.system_prompt,
        model=session.config.model,
        tools=tools,
    )
