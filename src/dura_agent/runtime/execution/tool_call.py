from __future__ import annotations

from pydantic import JsonValue

from dura_agent.core.events import InputRequestedEvent, ToolCallFinishedEvent
from dura_agent.core.interaction import InputRequest, validate_response
from dura_agent.core.operations import Operation
from dura_agent.core.session import AgentSession
from dura_agent.core.storage import ToolExecutionStore
from dura_agent.core.tools import ToolCatalog, ToolExecutionError, ToolNotFoundError
from dura_agent.core.tools.contracts import ToolOutcome


async def perform_tool_call(
    operation: Operation,
    *,
    session: AgentSession,
    tools: ToolCatalog,
    tool_executions: ToolExecutionStore,
) -> ToolCallFinishedEvent | InputRequestedEvent:
    if operation.kind != "tool":
        raise ValueError("tool execution requires a tool operation")
    owner = session.run_owner
    if not owner:
        raise ValueError("tool execution requires session.run_owner from an acquired run lease")
    try:
        tool = tools.get(operation.name)
    except ToolNotFoundError:
        tool = None
    if tool is not None and tool.definition.execution == "input":
        state = session.operations[operation.operation_id]
        request = next((item for item in state.requests.values() if item.source == "tool"), None)
        if request is not None:
            if request.source_version != tool.definition.version:
                raise ValueError("waiting input tool version changed")
            received = state.responses.get(request.request.request_id)
            if received is None:
                raise ValueError("input tool cannot resume without a response")
            validate_response(request.request, received.response, now=received.received_at)
            return ToolCallFinishedEvent(
                session_id=session.session_id,
                tool_call_id=operation.operation_id,
                outcome="succeeded",
                result=received.response.value,
            )
        try:
            requested = await tool.invoke(operation.arguments)
        except ToolExecutionError as error:
            return ToolCallFinishedEvent(
                session_id=session.session_id,
                tool_call_id=operation.operation_id,
                outcome="failed",
                result=str(error),
            )
        if not isinstance(requested, InputRequest):
            raise TypeError("input tools must return an InputRequest")
        return InputRequestedEvent(
            session_id=session.session_id,
            operation_id=operation.operation_id,
            operation_fingerprint=state.operation.fingerprint,
            source="tool",
            source_id=operation.name,
            source_version=tool.definition.version,
            request=requested,
        )
    claim = await tool_executions.claim_tool_call(
        session_id=session.session_id,
        operation=operation,
        owner=owner,
    )
    if claim.state == "completed":
        if claim.outcome is None:
            raise ValueError("completed tool claim is missing outcome")
        return ToolCallFinishedEvent(
            session_id=session.session_id,
            tool_call_id=operation.operation_id,
            outcome=claim.outcome,
            result=claim.result,
        )
    if claim.state == "uncertain":
        return ToolCallFinishedEvent(
            session_id=session.session_id,
            tool_call_id=operation.operation_id,
            outcome="unknown",
            result="tool execution was interrupted before its result was persisted",
        )

    outcome: ToolOutcome
    result: JsonValue
    try:
        if tool is None:
            raise ToolNotFoundError(operation.name)
        invoked = await tool.invoke(operation.arguments)
        if isinstance(invoked, InputRequest):
            raise ToolExecutionError("only input tools may return an InputRequest")
        result = invoked
        outcome = "succeeded"
    except ToolNotFoundError:
        outcome = "failed"
        result = f"tool not found: {operation.name}"
    except ToolExecutionError as error:
        outcome = "failed"
        result = str(error)
    completed = await tool_executions.complete_tool_call(
        session_id=session.session_id,
        tool_call_id=operation.operation_id,
        outcome=outcome,
        result=result,
        owner=owner,
    )
    return ToolCallFinishedEvent(
        session_id=session.session_id,
        tool_call_id=operation.operation_id,
        outcome=outcome,
        result=completed.result,
    )
