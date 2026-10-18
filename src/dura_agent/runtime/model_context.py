from __future__ import annotations

from dura_agent.core.events import (
    ReasoningEvent,
    SessionStartedEvent,
    ToolCallFinishedEvent,
    UserMessageEvent,
)
from dura_agent.core.model import (
    AssistantModelMessage,
    ModelMessage,
    ModelRequest,
    SystemModelMessage,
    ToolModelMessage,
    UserModelMessage,
)
from dura_agent.core.operations import Operation
from dura_agent.core.session.state import AgentSession
from dura_agent.core.tools.contracts import ToolDefinition


def build_model_request(
    operation: Operation, session: AgentSession, tools: tuple[ToolDefinition, ...]
) -> ModelRequest:
    """Pin durable calls to their request event, excluding later replies and input."""
    state = session.operations.get(operation.operation_id)
    request = ModelRequest(
        messages=tuple(
            project_model_messages(
                session, through_index=state.requested_event_index if state else None
            )
        ),
        tools=tools,
        model=session.record.config.model,
    ).model_copy(deep=True)
    if state is not None:
        fingerprint = request.fingerprint
        for passed in state.passed.values():
            if passed.model_request_fingerprint != fingerprint:
                raise ValueError("model request changed after interception")
    return request


def project_model_messages(
    session: AgentSession, *, through_index: int | None = None
) -> list[ModelMessage]:
    messages: list[ModelMessage] = []
    pending_tools: set[str] = set()
    system_prompt = session.record.config.system_prompt
    if system_prompt:
        messages.append(SystemModelMessage(content=system_prompt))
    for stored in session.history:
        if through_index is not None and stored.event_index > through_index:
            break
        event = stored.event
        match event:
            case SessionStartedEvent():
                continue
            case UserMessageEvent():
                messages.append(UserModelMessage(content=event.content))
            case ReasoningEvent():
                pending_tools.update(call.tool_call_id for call in event.tool_calls)
                messages.append(
                    AssistantModelMessage(content=event.content, tool_calls=event.tool_calls)
                )
            case ToolCallFinishedEvent():
                if event.outcome == "unknown":
                    continue
                messages.append(
                    ToolModelMessage(
                        tool_call_id=event.tool_call_id,
                        outcome=event.outcome,
                        result=event.result,
                    )
                )
                pending_tools.discard(event.tool_call_id)
    return messages
