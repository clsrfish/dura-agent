from dura_agent.core.events import ToolCallDispatchedEvent
from dura_agent.core.execution import CallContext, OperationContext, OperationHandler
from dura_agent.core.operations import Operation
from dura_agent.core.session.state import AgentSession
from dura_agent.core.tools import ToolDispatch
from dura_agent.runtime.execution.tool_call import perform_tool_call
from dura_agent.runtime.model_context import build_model_request


def invocation(operation: Operation, session: AgentSession) -> OperationContext:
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
    event = ToolCallDispatchedEvent(
        session_id=session_id,
        operation_id=operation.operation_id,
        tool_call_id=operation.operation_id,
        tool_name=operation.name,
        tool_version="1",
        operation_fingerprint=operation.fingerprint,
        request=ToolDispatch(arguments=operation.arguments),
    )
    return await perform_tool_call(event, operation=operation, **kwargs)
