from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy

from dura_agent.core.events import ReasoningEvent, ToolCallDispatchedEvent, ToolCallFinishedEvent
from dura_agent.core.execution import (
    CallContext,
    CallObservationContext,
    ModelCallObserver,
    ModelCallWrapper,
    OperationContext,
    OperationHandler,
    ToolCallObserver,
    ToolCallWrapper,
    compose_pipeline,
)
from dura_agent.core.model import ModelProvider
from dura_agent.core.storage import ToolExecutionStore
from dura_agent.core.tools import ToolCatalog, ToolNotFoundError
from dura_agent.runtime.execution.model import perform_model_reasoning
from dura_agent.runtime.execution.tool_call import perform_tool_call, prepare_tool_call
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
    async def handle_operation(
        invocation: OperationContext,
    ) -> ReasoningEvent | ToolCallDispatchedEvent:
        expected = deepcopy(invocation.call)
        operation = expected.operation
        request = expected.model_request
        observation_context = CallObservationContext(
            operation=operation.model_copy(deep=True),
            session_id=expected.session_id,
            run_id=invocation.run_id,
            agent_name=invocation.agent_name,
            event_id=invocation.event_id,
            attempt_id=invocation.attempt_id,
            model=request.model if request else None,
        )
        context = deepcopy(expected)

        def guard(context: CallContext) -> None:
            if context != expected:
                raise ValueError("call wrappers cannot change invocation input")

        if operation.kind == "model":
            if request is None:
                raise ValueError("model operation requires a prepared request")
            model_request = request

            async def call_model(context: CallContext) -> ReasoningEvent:
                guard(context)
                return await perform_model_reasoning(
                    model_request.model_copy(deep=True),
                    provider=provider,
                    session_id=expected.session_id,
                )

            model_pipeline = compose_pipeline(call_model, model_call_wrappers)
            return await observe(
                lambda: model_pipeline(context),
                context=observation_context,
                observers=model_call_observers,
            )

        return await prepare_tool_call(
            operation,
            session_id=expected.session_id,
            tools=tools,
        )

    async def consume_tool_call(
        event: ToolCallDispatchedEvent,
        invocation: OperationContext,
    ) -> ToolCallFinishedEvent | None:
        expected = deepcopy(invocation.call)
        operation = expected.operation
        if (
            event.session_id != expected.session_id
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
                owner=invocation.run_id,
                tools=tools,
                tool_executions=tool_executions,
            )
        observation_context = CallObservationContext(
            operation=operation.model_copy(deep=True),
            session_id=expected.session_id,
            run_id=invocation.run_id,
            agent_name=invocation.agent_name,
            event_id=event.event_id,
            attempt_id=invocation.attempt_id,
        )

        async def call_tool(context: CallContext) -> ToolCallFinishedEvent:
            if context != expected:
                raise ValueError("call wrappers cannot change invocation input")
            result = await perform_tool_call(
                event.model_copy(deep=True),
                operation=operation.model_copy(deep=True),
                owner=invocation.run_id,
                tools=tools,
                tool_executions=tool_executions,
            )
            assert result is not None
            return result

        tool_pipeline = compose_pipeline(call_tool, tool_call_wrappers)
        result = await observe(
            lambda: tool_pipeline(deepcopy(expected)),
            context=observation_context,
            observers=tool_call_observers,
        )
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
