from dura_agent.core.execution import (
    CallContext,
    OperationContext,
    OperationHandler,
    OperationRequest,
    Wait,
)
from dura_agent.core.session.agent_session import AgentSession
from dura_agent.core.session.events import (
    CallRequestedEvent,
    ModelCallFinishedEvent,
    ModelCallRequestedEvent,
    ToolCallDispatchedEvent,
    ToolCallRequestedEvent,
)
from dura_agent.core.tools import ToolDispatch
from dura_agent.runtime.execution.tool_call import perform_tool_call
from dura_agent.runtime.model_context import build_model_request


def model_call_request(*, session_id="session", **fields):
    return ModelCallRequestedEvent(session_id=session_id, **fields)


def tool_call_request(*, session_id="session", **fields):
    return ToolCallRequestedEvent(session_id=session_id, **fields)


def model_result(**fields):
    return ModelCallFinishedEvent(session_id="session", operation_id="model", **fields)


def completed_model_events(session_id, *, content="", tool_calls=()):
    operation = model_call_request(session_id=session_id)
    requested = operation.model_copy(update={"session_id": session_id})
    result = ModelCallFinishedEvent(
        session_id=session_id,
        operation_id=operation.operation_id,
        causation_id=requested.event_id,
        content=content,
        tool_calls=tool_calls,
    )
    return (
        requested,
        result,
    )


def wait_for_child(*, key, operation, events=()):
    return Wait(
        dependencies=(operation.event_id,),
        children=(OperationRequest(key=key, operation=operation),),
        events=events,
    )


def invocation(operation: CallRequestedEvent, session: AgentSession) -> OperationContext:
    operation = operation.model_copy(update={"session_id": session.session_id})
    return OperationContext(
        call=CallContext(
            operation=operation,
            session_id=session.session_id,
            model_request=(
                build_model_request(operation, session, ()) if operation.kind == "model" else None
            ),
        ),
        run_id="test-run",
        event_id="requested",
        attempt_id="attempt",
    )


async def execute_call(handler: OperationHandler, context: OperationContext):
    event = await handler(context)
    if isinstance(event, ToolCallDispatchedEvent):
        assert handler.consume_tool_call is not None
        return await handler.consume_tool_call(event, context)
    return event


async def consume_tool(operation, *, session_id, **kwargs):
    operation = operation.model_copy(update={"session_id": session_id})
    event = ToolCallDispatchedEvent(
        session_id=session_id,
        tool_call_id=operation.operation_id,
        tool_name=operation.name,
        tool_version="1",
        operation_fingerprint=operation.fingerprint,
        request=ToolDispatch(arguments=operation.arguments),
    )
    return await perform_tool_call(event, operation=operation, **kwargs)


def confirmation_operation(prompt="Continue?"):
    return tool_call_request(
        name="ask_user",
        arguments={
            "prompt": prompt,
            "input_schema": {
                "type": "object",
                "properties": {"approved": {"type": "boolean"}},
                "required": ["approved"],
                "additionalProperties": False,
            },
        },
    )


def confirmation_tool(expires_at=None, request_id=None):
    from dura_agent.core.tools import BoundTool
    from dura_agent.extensions.builtin.hitl import AskUserTool, InputConfig

    tool = AskUserTool(InputConfig())

    async def prepare(arguments):
        request = await tool.prepare(arguments)
        if expires_at is not None:
            request = request.model_copy(update={"expires_at": expires_at})
        if request_id is not None:
            request = request.model_copy(update={"request_id": request_id})
        return request

    return BoundTool(
        definition=tool.definition, arguments_type=tool.arguments_type, prepare=prepare
    )


async def submit_confirmation(runtime, *, session_id, request_id, approved, event_id=None):
    history = await runtime.history(session_id=session_id)
    request = next(
        item.event
        for item in history
        if isinstance(item.event, ToolCallDispatchedEvent)
        and item.event.request.request_id == request_id
    )
    return await runtime.submit_tool_result(
        session_id=session_id,
        request_id=request_id,
        tool_call_id=request.tool_call_id,
        result={"approved": approved},
        event_id=event_id,
    )
