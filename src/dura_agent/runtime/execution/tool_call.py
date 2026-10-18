from __future__ import annotations

from pydantic import JsonValue

from dura_agent.core.events import ToolCallDispatchedEvent, ToolCallFinishedEvent
from dura_agent.core.operations import Operation
from dura_agent.core.session.models import SessionId
from dura_agent.core.storage import ToolExecutionStore
from dura_agent.core.tools import ToolCatalog, ToolDispatch, ToolExecutionError, ToolNotFoundError
from dura_agent.core.tools.contracts import ToolOutcome


async def prepare_tool_call(
    operation: Operation,
    *,
    session_id: SessionId,
    tools: ToolCatalog,
) -> ToolCallDispatchedEvent:
    """Publish every tool through the same protocol; preparation never executes a handler."""
    try:
        tool = tools.get(operation.name)
    except ToolNotFoundError:
        tool = None
    request = ToolDispatch(arguments=operation.arguments)
    if tool is not None:
        request = await tool.prepare(operation.arguments)
    return ToolCallDispatchedEvent(
        session_id=session_id,
        operation_id=operation.operation_id,
        operation_fingerprint=operation.fingerprint,
        tool_call_id=operation.operation_id,
        tool_name=operation.name,
        tool_version=tool.definition.version if tool else "1",
        request=request,
    )


async def perform_tool_call(
    event: ToolCallDispatchedEvent,
    *,
    operation: Operation,
    owner: str,
    tools: ToolCatalog,
    tool_executions: ToolExecutionStore,
) -> ToolCallFinishedEvent | None:
    """Consume a durable call; absence of a registered handler leaves it for another consumer."""
    if not owner:
        raise ValueError("tool execution requires an acquired run lease owner")
    if operation.kind != "tool":
        raise ValueError("tool execution requires a tool operation")
    if (
        event.operation_id != operation.operation_id
        or event.tool_call_id != operation.operation_id
        or event.tool_name != operation.name
        or event.operation_fingerprint != operation.fingerprint
    ):
        raise ValueError("tool dispatch does not match the requested operation")
    try:
        tool = tools.get(event.tool_name)
    except ToolNotFoundError:
        tool = None
    if tool is not None and tool.definition.version != event.tool_version:
        raise ValueError("tool handler version differs from the dispatched call")
    if tool is not None and not tool.has_handler:
        return None
    claim = await tool_executions.claim_tool_call(
        session_id=event.session_id,
        operation=operation,
        owner=owner,
    )
    outcome: ToolOutcome
    result: JsonValue
    if claim.state == "completed":
        outcome, result = claim.outcome, claim.result
    elif claim.state == "uncertain":
        outcome = "unknown"
        result = "tool execution was interrupted before its result was persisted"
    else:
        try:
            if tool is None:
                raise ToolNotFoundError(event.tool_name)
            result = await tool.invoke(event.request.arguments)
            outcome = "succeeded"
        except ToolNotFoundError:
            outcome, result = "failed", f"tool not found: {event.tool_name}"
        except ToolExecutionError as error:
            outcome, result = "failed", str(error)
        completed = await tool_executions.complete_tool_call(
            session_id=event.session_id,
            tool_call_id=event.tool_call_id,
            outcome=outcome,
            result=result,
            owner=owner,
        )
        result = completed.result
    return ToolCallFinishedEvent(
        session_id=event.session_id,
        tool_call_id=event.tool_call_id,
        operation_id=event.operation_id,
        request_id=event.request.request_id,
        actor_id="runtime",
        outcome=outcome,
        result=result,
        causation_id=event.event_id,
        correlation_id=event.correlation_id,
    )
