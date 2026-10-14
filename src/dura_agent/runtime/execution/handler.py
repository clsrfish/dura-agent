from __future__ import annotations

from collections.abc import Sequence

from dura_agent.core.events import InputRequestedEvent, ReasoningEvent
from dura_agent.core.execution import (
    CallContext,
    CallObservationContext,
    ModelCallObserver,
    ModelCallWrapper,
    OperationHandler,
    OperationResult,
    ToolCallObserver,
    ToolCallResult,
    ToolCallWrapper,
    compose_pipeline,
)
from dura_agent.core.model import ModelProvider
from dura_agent.core.operations import Operation
from dura_agent.core.session import AgentSession
from dura_agent.core.storage import ToolExecutionStore
from dura_agent.core.tools import ToolCatalog
from dura_agent.runtime.execution.model import perform_model_reasoning
from dura_agent.runtime.execution.tool_call import perform_tool_call
from dura_agent.runtime.model_context import build_model_request
from dura_agent.runtime.observation import observe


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
    async def handle_operation(operation: Operation, session: AgentSession) -> OperationResult:
        expected = operation.model_copy(deep=True)
        request = (
            build_model_request(operation, session, tools.definitions())
            if operation.kind == "model"
            else None
        )
        state = session.operations.get(operation.operation_id)
        profile_name = session.metadata.get("agent.profile_name")
        observation_context = CallObservationContext(
            operation=operation.model_copy(deep=True),
            session_id=session.session_id,
            run_id=session.run_owner,
            agent_name=profile_name if isinstance(profile_name, str) else None,
            event_id=state.requested.event_id if state else None,
            attempt_id=state.started.attempt_id if state and state.started else None,
            model=request.model if request else None,
        )
        context = CallContext(operation=operation.model_copy(deep=True), session=session)

        def guard(context: CallContext) -> None:
            if context.operation != expected:
                raise ValueError("call wrappers cannot change a persisted operation")
            if context.session is not session:
                raise ValueError("call wrappers cannot replace the execution session")

        if operation.kind == "model":
            assert request is not None
            model_request = request

            async def call_model(context: CallContext) -> ReasoningEvent:
                guard(context)
                return await perform_model_reasoning(
                    model_request.model_copy(deep=True),
                    provider=provider,
                    session_id=session.session_id,
                )

            model_pipeline = compose_pipeline(call_model, model_call_wrappers)
            return await observe(
                lambda: model_pipeline(context),
                context=observation_context,
                observers=model_call_observers,
            )

        async def call_tool(context: CallContext) -> ToolCallResult:
            guard(context)
            return await perform_tool_call(
                context.operation.model_copy(deep=True),
                session=session,
                tools=tools,
                tool_executions=tool_executions,
            )

        tool_pipeline = compose_pipeline(call_tool, tool_call_wrappers)
        result = await observe(
            lambda: tool_pipeline(context),
            context=observation_context,
            observers=tool_call_observers,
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
