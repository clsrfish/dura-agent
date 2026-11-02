from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import replace

from dura_agent.core.session.events import (
    ModelCallFinishedEvent,
    ModelCallRequestedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    ToolCallRequestedEvent,
)
from dura_agent.runtime.contracts import (
    CallContext,
    ModelProvider,
    OperationHandler,
)
from dura_agent.runtime.execution.tool_call import perform_tool_call, prepare_tool_call
from dura_agent.runtime.pipeline import PipelineWrapper, compose_pipeline
from dura_agent.runtime.storage import ToolExecutionStore
from dura_agent.runtime.tools import ToolCatalog, ToolNotFoundError


def build_operation_handler(
    *,
    provider: ModelProvider,
    tools: ToolCatalog,
    tool_executions: ToolExecutionStore,
    model_call_wrappers: Sequence[PipelineWrapper[CallContext, ModelCallFinishedEvent]] = (),
    tool_call_wrappers: Sequence[PipelineWrapper[CallContext, ToolCallFinishedEvent]] = (),
) -> OperationHandler:
    async def handle_operation(
        invocation: CallContext,
    ) -> ModelCallFinishedEvent | ToolCallDispatchedEvent:
        expected = replace(deepcopy(invocation), parent=None, children=())
        if expected.operation.session_id != expected.session_id:
            raise ValueError("invocation input must belong to the same Session")
        operation = expected.operation
        request = expected.model_request

        if isinstance(operation, ModelCallRequestedEvent):
            if request is None:
                raise ValueError("model operation requires a prepared request")

            async def call_model(context: CallContext) -> ModelCallFinishedEvent:
                if context != expected:
                    raise ValueError("call wrappers cannot change invocation input")
                return await provider.complete(deepcopy(expected))

            return await compose_pipeline(call_model, model_call_wrappers)(deepcopy(expected))

        return await prepare_tool_call(
            operation,
            tools=tools,
        )

    async def consume_tool_call(
        event: ToolCallDispatchedEvent,
        invocation: CallContext,
    ) -> ToolCallFinishedEvent | None:
        expected = replace(deepcopy(invocation), event_id=event.event_id, parent=None, children=())
        owner = invocation.run_id
        if owner is None:
            raise ValueError("tool execution requires an acquired run lease owner")
        if expected.operation.session_id != expected.session_id:
            raise ValueError("invocation input must belong to the same Session")
        operation = expected.operation
        if (
            not isinstance(operation, ToolCallRequestedEvent)
            or event.session_id != expected.session_id
            or event.operation_id != operation.operation_id
            or event.operation_fingerprint != operation.fingerprint
        ):
            raise ValueError("tool consumer received a different call")
        try:
            registered = tools.get(event.tool_name)
        except ToolNotFoundError:
            registered = None
        if registered is not None and not registered.has_handler:
            return await perform_tool_call(
                event,
                operation=operation,
                owner=owner,
                tools=tools,
                tool_executions=tool_executions,
            )

        async def call_tool(context: CallContext) -> ToolCallFinishedEvent:
            if context != expected:
                raise ValueError("call wrappers cannot change invocation input")
            result = await perform_tool_call(
                event.model_copy(deep=True),
                operation=operation.model_copy(deep=True),
                owner=owner,
                tools=tools,
                tool_executions=tool_executions,
            )
            assert result is not None
            return result

        result = await compose_pipeline(call_tool, tool_call_wrappers)(deepcopy(expected))
        if not isinstance(result, ToolCallFinishedEvent):
            raise TypeError("tool consumers must return a tool result")
        result_call_id = result.tool_call_id
        if result_call_id != operation.operation_id:
            raise ValueError(
                "tool pipeline returned a result for a different call: "
                f"expected {operation.operation_id}, got {result_call_id}"
            )
        return result

    return OperationHandler(
        execute=handle_operation,
        consume_tool_call=consume_tool_call,
        unhandled_tools=tuple(
            definition.name
            for definition in tools.definitions()
            if not tools.get(definition.name).has_handler
        ),
    )
