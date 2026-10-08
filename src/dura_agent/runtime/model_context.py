from __future__ import annotations

import json

from dura_agent.core.events import (
    InputReceivedEvent,
    ReasoningEvent,
    SessionStartedEvent,
    ToolCallFinishedEvent,
    UserMessageEvent,
)
from dura_agent.core.messages import (
    AssistantModelMessage,
    ModelMessage,
    SystemModelMessage,
    ToolModelMessage,
    UserModelMessage,
)
from dura_agent.core.session import AgentSession


def project_model_messages(session: AgentSession) -> list[ModelMessage]:
    messages: list[ModelMessage] = []
    pending_tools: set[str] = set()
    deferred_input: list[UserModelMessage] = []
    system_prompt = session.record.config.system_prompt
    if system_prompt:
        messages.append(SystemModelMessage(content=system_prompt))
    for stored in session.history:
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
                messages.append(
                    ToolModelMessage(
                        tool_call_id=event.tool_call_id,
                        outcome=event.outcome,
                        result=event.result,
                    )
                )
                pending_tools.discard(event.tool_call_id)
                if not pending_tools:
                    messages.extend(deferred_input)
                    deferred_input.clear()
            case InputReceivedEvent():
                if event.operation_id is None:
                    raise ValueError("human input is missing its operation")
                state = session.operations[event.operation_id]
                requested = state.requests[event.response.request_id]
                request = requested.request
                if requested.source == "interceptor" and request.kind != "approval":
                    message = UserModelMessage(
                        content=(
                            f"Human input ({request.prompt}): "
                            + json.dumps(event.response.value, ensure_ascii=False)
                        )
                    )
                    if pending_tools:
                        deferred_input.append(message)
                    else:
                        messages.append(message)
    return messages
