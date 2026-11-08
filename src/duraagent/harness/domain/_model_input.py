from __future__ import annotations

from dataclasses import dataclass, field

from ._records import ModelCallRequest, ModelResult, ToolResult, UserInput
from ._session import Session
from ._validation import revalidated
from ._values import ModelSettings, ToolDefinition


@dataclass(frozen=True, kw_only=True)
class ModelInput:
    facts: tuple[UserInput | ModelResult | ToolResult, ...] = ()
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
        facts = tuple(revalidated(fact) for fact in self.facts)
        sessions = set()
        identities = set()
        pending: set[tuple[str, str]] = set()
        for fact in facts:
            if not isinstance(fact, UserInput | ModelResult | ToolResult):
                raise ValueError("Model conversation contains a non-conversation record")
            sessions.add(fact.session_id)
            if fact.fact_id in identities:
                raise ValueError("Duplicate conversation Fact")
            identities.add(fact.fact_id)
            if isinstance(fact, ModelResult):
                if pending:
                    raise ValueError("Model response arrived before all preceding tool results")
                pending.update((fact.call_id, proposal.proposal_id) for proposal in fact.tool_calls)
            elif isinstance(fact, ToolResult):
                if fact.model_call_id is None or fact.proposal_id is None:
                    raise ValueError("Conversation tool results require their proposal origin")
                origin = (fact.model_call_id, fact.proposal_id)
                if origin not in pending:
                    raise ValueError("Unmatched or repeated tool result")
                pending.remove(origin)
        if len(sessions) > 1 or pending:
            raise ValueError("Conversation has mixed owners or missing tool results")
        if self.prompt is not None and self.facts:
            raise ValueError("Child input must not inherit conversation")
        object.__setattr__(self, "facts", facts)
        object.__setattr__(self, "tools", tuple(revalidated(tool) for tool in self.tools))
        object.__setattr__(self, "model", revalidated(self.model))


def prepare_model_input(
    request: ModelCallRequest, session: Session, tools: tuple[ToolDefinition, ...]
) -> ModelInput:
    call = session.calls.get(request.call_id)
    if not isinstance(request, ModelCallRequest) or call is None or call.request != request:
        raise ValueError("Model preparation requires the exact accepted request")
    choices = session.config.tools
    if choices is not None:
        catalog = {tool.name: tool for tool in tools}
        if not set(choices) <= catalog.keys():
            raise ValueError("The Session's selected tools are not available")
        tools = tuple(catalog[name] for name in choices)
    facts = []
    if request.parent_request_id is not None:
        if not request.prompt or not request.prompt.strip():
            raise ValueError("A child model requires an explicit prompt")
    else:
        for fact in session.history:
            if fact.fact_id == request.fact_id:
                break
            if isinstance(fact, UserInput) or (
                isinstance(fact, ModelResult | ToolResult)
                and session.calls[fact.call_id].parent is None
            ):
                facts.append(fact)
    return ModelInput(
        facts=tuple(facts),
        prompt=request.prompt if request.parent_request_id is not None else None,
        system_prompt=session.config.system_prompt,
        model=session.config.model,
        tools=tools,
    )
