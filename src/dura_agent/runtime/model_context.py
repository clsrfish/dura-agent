from __future__ import annotations

from dura_agent.core.execution import ModelInputEvent, ModelRequest
from dura_agent.core.session.agent_session import AgentSession
from dura_agent.core.session.events import (
    ModelCallFinishedEvent,
    ModelCallRequestedEvent,
    ToolCallFinishedEvent,
    UserMessageEvent,
)
from dura_agent.core.tools.contracts import ToolDefinition


def build_model_request(
    operation: ModelCallRequestedEvent, session: AgentSession, tools: tuple[ToolDefinition, ...]
) -> ModelRequest:
    """Pin durable calls to their request event, excluding later replies and input."""
    if operation.session_id != session.session_id:
        raise ValueError("model call request belongs to a different Session")
    state = session.operations.get(operation.operation_id)
    prompt = None
    if state is not None and state.requested.parent_event_id is not None:
        if operation.prompt is None:
            raise ValueError("child model operations require an explicit text prompt")
        prompt = operation.prompt
        events: tuple[ModelInputEvent, ...] = ()
    else:
        if operation.prompt is not None:
            raise ValueError("only child model calls accept an explicit prompt")
        events = project_model_events(
            session, through_index=state.requested_event_index if state else None
        )
    request = ModelRequest(
        events=events,
        system_prompt=session.config.system_prompt,
        prompt=prompt,
        tools=tools,
        model=session.config.model,
    ).model_copy(deep=True)
    if state is not None:
        fingerprint = request.fingerprint
        recorded_fingerprints = [waiting.input_fingerprint for waiting in state.waits]
        for recorded in recorded_fingerprints:
            if recorded != fingerprint:
                raise ValueError("model request changed after scheduling")
    return request


def project_model_events(
    session: AgentSession, *, through_index: int | None = None
) -> tuple[ModelInputEvent, ...]:
    """Select conversation facts without translating them into an LLM message protocol."""
    events: list[ModelInputEvent] = []
    for index, event in enumerate(session.history):
        if through_index is not None and index > through_index:
            break
        if (
            isinstance(event, ModelCallFinishedEvent | ToolCallFinishedEvent)
            and session.operations[event.operation_id].requested.parent_event_id is not None
        ):
            continue
        if isinstance(event, UserMessageEvent | ModelCallFinishedEvent | ToolCallFinishedEvent):
            events.append(event.model_copy(deep=True))
    return tuple(events)
