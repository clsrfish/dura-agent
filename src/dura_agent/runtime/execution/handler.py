from __future__ import annotations

from collections.abc import Sequence

from dura_agent.core.events import InputRequestedEvent, ReasoningEvent
from dura_agent.core.hooks.call import CallContext
from dura_agent.core.hooks.model_call import ModelCallObserver, ModelCallWrapper
from dura_agent.core.hooks.tool_call import ToolCallObserver, ToolCallResult, ToolCallWrapper
from dura_agent.core.operations import Operation
from dura_agent.core.pipeline import compose_pipeline, observer_wrapper
from dura_agent.core.ports.model import ModelProvider
from dura_agent.core.ports.operation import OperationHandler, OperationResult
from dura_agent.core.ports.tools import ToolExecutionStore
from dura_agent.core.session import AgentSession
from dura_agent.core.tools import ToolCatalog
from dura_agent.runtime.execution.model import perform_model_reasoning
from dura_agent.runtime.execution.tool_call import perform_tool_call


def build_operation_handler(
    *,
    provider: ModelProvider,
    tools: ToolCatalog,
    tool_executions: ToolExecutionStore,
    model_call_observers: Sequence[ModelCallObserver] = (),
    model_call_wrappers: Sequence[ModelCallWrapper] = (),
    tool_call_observers: Sequence[ToolCallObserver] = (),
    tool_call_wrappers: Sequence[ToolCallWrapper] = (),
) -> OperationHandler:
    # Observers cover the whole logical call; control wrappers retain declared order.
    model_wrappers: tuple[ModelCallWrapper, ...] = (
        *(observer_wrapper(observer) for observer in model_call_observers),
        *model_call_wrappers,
    )
    tool_wrappers: tuple[ToolCallWrapper, ...] = (
        *(observer_wrapper(observer) for observer in tool_call_observers),
        *tool_call_wrappers,
    )

    async def handle_operation(operation: Operation, session: AgentSession) -> OperationResult:
        expected = operation.model_copy(deep=True)

        def guard(context: CallContext) -> None:
            if context.operation != expected:
                raise ValueError("call wrappers cannot change a persisted operation")
            if context.session is not session:
                raise ValueError("call wrappers cannot replace the execution session")

        if operation.kind == "model":

            async def call_model(context: CallContext) -> ReasoningEvent:
                guard(context)
                return await perform_model_reasoning(session, provider=provider, tools=tools)

            model_pipeline = compose_pipeline(call_model, model_wrappers)
            return await model_pipeline(
                CallContext(operation=operation.model_copy(deep=True), session=session)
            )

        async def call_tool(context: CallContext) -> ToolCallResult:
            guard(context)
            return await perform_tool_call(
                context.operation.model_copy(deep=True),
                session=session,
                tools=tools,
                tool_executions=tool_executions,
            )

        tool_pipeline = compose_pipeline(call_tool, tool_wrappers)
        result = await tool_pipeline(
            CallContext(operation=operation.model_copy(deep=True), session=session)
        )
        result_call_id = (
            result.operation_id if isinstance(result, InputRequestedEvent) else result.tool_call_id
        )
        if result_call_id != expected.operation_id:
            raise ValueError(
                "tool pipeline returned a result for a different call: "
                f"expected {expected.operation_id}, got {result_call_id}"
            )
        return result

    return handle_operation
