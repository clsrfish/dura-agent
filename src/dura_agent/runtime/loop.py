from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from functools import partial
from uuid import uuid4

from pydantic import JsonValue

from dura_agent.core.events import (
    Event,
    InputRequestedEvent,
    InterceptionFailedEvent,
    InterceptionPassedEvent,
    InterceptionRejectedEvent,
    OperationCompletedEvent,
    OperationRequestedEvent,
    OperationStartedEvent,
    ReasoningEvent,
    ToolCallFinishedEvent,
    ToolOutcome,
)
from dura_agent.core.interception import Continue, Interceptor, InterceptorContext, Reject, Suspend
from dura_agent.core.operations import Operation
from dura_agent.core.ports.operation import OperationHandler, OperationResult
from dura_agent.core.ports.runtime import RunLeaseLostError
from dura_agent.core.session import AgentSession
from dura_agent.core.session.state import OperationState
from dura_agent.core.task_lifecycle import cancel_and_join


async def run_loop(
    session: AgentSession,
    *,
    execute_operation: OperationHandler,
    record_events: Callable[[Sequence[Event]], Awaitable[None]],
    promote_response: Callable[[str], Awaitable[bool]],
    model_call_interceptors: Sequence[Interceptor],
    tool_call_interceptors: Sequence[Interceptor],
    lease_lost: asyncio.Event,
    operation_timeout_seconds: float,
    max_operations: int,
) -> int:
    """Advance durable operations; callbacks own persistence and session projection."""
    if max_operations < 1:
        raise ValueError("max_operations must be positive")
    if operation_timeout_seconds <= 0:
        raise ValueError("operation_timeout_seconds must be positive")

    operations_completed = 0
    while operations_completed < max_operations:
        _check_lease(session, lease_lost)
        active = session.active_operation
        if active is None:
            operation = session.next_operation()
            if operation is None:
                break
            previous = session.last_event
            await record_events(
                (
                    OperationRequestedEvent(
                        operation=operation,
                        operation_id=operation.operation_id,
                        causation_id=previous.event_id if previous else None,
                        correlation_id=previous.correlation_id if previous else None,
                    ),
                )
            )
            active = session.operations[operation.operation_id]
        if active.blocked:
            break
        waiting = active.waiting
        if waiting is not None and not await promote_response(waiting.request.request_id):
            break
        try:
            decision = (
                Reject(reason="input request expired")
                if active.expired is not None
                else await _intercept(
                    session,
                    active,
                    record_events,
                    model_call_interceptors
                    if active.operation.kind == "model"
                    else tool_call_interceptors,
                    lease_lost,
                    operation_timeout_seconds,
                )
            )
        except (asyncio.CancelledError, RunLeaseLostError):
            raise
        except Exception as error:
            failure_cause = session.last_event or active.requested
            await record_events(
                (
                    InterceptionFailedEvent(
                        operation_id=active.operation.operation_id,
                        causation_id=failure_cause.event_id,
                        correlation_id=active.requested.correlation_id,
                        error=f"{type(error).__name__}: {error}",
                    ),
                )
            )
            raise
        if isinstance(decision, Suspend):
            break
        operation = active.operation
        cause = session.last_event
        started = OperationStartedEvent(
            operation_id=operation.operation_id,
            attempt_id=str(uuid4()),
            causation_id=cause.event_id if cause else None,
            correlation_id=active.requested.correlation_id,
        )
        await record_events((started,))
        try:
            if isinstance(decision, Reject):
                result: OperationResult = (
                    ToolCallFinishedEvent(
                        tool_call_id=operation.operation_id,
                        outcome="failed",
                        result=decision.reason,
                    )
                    if operation.kind == "tool"
                    else ReasoningEvent(content=f"Operation rejected: {decision.reason}")
                )
            else:
                result = await _await_with_lease(
                    partial(execute_operation, operation.model_copy(deep=True), session),
                    session,
                    lease_lost,
                    operation_timeout_seconds,
                )
            _validate_result(operation, result)
            session.validate_events((result,))
        except (asyncio.CancelledError, RunLeaseLostError):
            raise
        except Exception as error:
            await record_events(
                (
                    OperationCompletedEvent(
                        operation_id=operation.operation_id,
                        attempt_id=started.attempt_id,
                        outcome="unknown" if operation.kind == "tool" else "failed",
                        error=f"{type(error).__name__}: {error}",
                        causation_id=started.event_id,
                        correlation_id=started.correlation_id,
                    ),
                )
            )
            raise

        if isinstance(result, InputRequestedEvent):
            await record_events(
                (
                    result.model_copy(
                        update={
                            "causation_id": started.event_id,
                            "correlation_id": started.correlation_id,
                        }
                    ),
                )
            )
            break

        outcome: ToolOutcome = "failed" if isinstance(decision, Reject) else "succeeded"
        error_text = None
        details: JsonValue = None
        if isinstance(result, ToolCallFinishedEvent):
            outcome = result.outcome
            if outcome == "unknown":
                details = result.model_dump(mode="json")
        elif result.stop_reason in ("max_tokens", "length"):
            outcome = "failed"
            error_text = f"model response truncated: {result.stop_reason}"
            details = {"partial_response": result.model_dump(mode="json")}
        persisted: list[Event] = []
        # Uncertain or truncated output is diagnostic, never executable session state.
        if outcome != "unknown" and error_text is None:
            persisted.append(
                result.model_copy(
                    update={
                        "operation_id": operation.operation_id,
                        "causation_id": started.event_id,
                        "correlation_id": started.correlation_id,
                    }
                )
            )
        persisted.append(
            OperationCompletedEvent(
                operation_id=operation.operation_id,
                attempt_id=started.attempt_id,
                outcome=outcome,
                error=error_text,
                details=details,
                causation_id=persisted[-1].event_id if persisted else started.event_id,
                correlation_id=started.correlation_id,
            )
        )
        await record_events(persisted)
        operations_completed += 1

    return operations_completed


def _validate_result(operation: Operation, result: OperationResult) -> None:
    if operation.kind == "model":
        if not isinstance(result, ReasoningEvent):
            raise ValueError("model operation must produce a ReasoningEvent")
    elif isinstance(result, InputRequestedEvent):
        if (
            result.source != "tool"
            or result.source_id != operation.name
            or result.operation_fingerprint != operation.fingerprint
            or result.operation_id != operation.operation_id
        ):
            raise ValueError("tool input request does not match the requested operation")
    elif not isinstance(result, ToolCallFinishedEvent):
        raise ValueError("tool operation must produce a tool result or input request")
    elif result.tool_call_id != operation.operation_id:
        raise ValueError("tool operation returned a result for a different operation")
    if result.operation_id not in (None, operation.operation_id):
        raise ValueError("result operation_id does not match the requested operation")


async def _intercept(
    session: AgentSession,
    state: OperationState,
    record_events: Callable[[Sequence[Event]], Awaitable[None]],
    interceptors: Sequence[Interceptor],
    lease_lost: asyncio.Event,
    operation_timeout_seconds: float,
) -> Continue | Reject | Suspend:
    if state.rejected is not None:
        return Reject(reason=state.rejected.reason)
    for interceptor in interceptors:
        passed = state.passed.get(interceptor.id)
        if passed is not None:
            if passed.interceptor_version != interceptor.version:
                raise ValueError("interceptor version changed during operation")
            continue
        request = next(
            (
                item
                for item in state.requests.values()
                if item.source == "interceptor" and item.source_id == interceptor.id
            ),
            None,
        )
        response = state.responses.get(request.request.request_id) if request else None
        if request is not None and request.source_version != interceptor.version:
            raise ValueError("waiting interceptor version changed")
        context = InterceptorContext(
            session_id=session.session_id,
            agent_id=session.agent_id,
            operation=state.operation.model_copy(deep=True),
            request=request.request.model_copy(deep=True) if request else None,
            response=response.response.model_copy(deep=True) if response else None,
            responded_at=response.received_at if response else None,
            tool_calls_completed=sum(
                1
                for envelope in session.history
                if envelope.event_index >= session.run_start_event_index
                and isinstance(envelope.event, ToolCallFinishedEvent)
            ),
        )
        decision = await _await_with_lease(
            partial(interceptor.intercept, context),
            session,
            lease_lost,
            operation_timeout_seconds,
        )
        if context.operation.fingerprint != state.operation.fingerprint:
            raise ValueError("interceptors cannot mutate an operation")
        cause = response or request or state.requested
        if isinstance(decision, Continue):
            await record_events(
                (
                    InterceptionPassedEvent(
                        operation_id=state.operation.operation_id,
                        causation_id=cause.event_id,
                        correlation_id=state.requested.correlation_id,
                        interceptor_id=interceptor.id,
                        interceptor_version=interceptor.version,
                        operation_fingerprint=state.operation.fingerprint,
                    ),
                )
            )
        elif isinstance(decision, Suspend):
            if request is not None:
                raise ValueError("an interceptor cannot suspend the same operation twice")
            await record_events(
                (
                    InputRequestedEvent(
                        operation_id=state.operation.operation_id,
                        causation_id=cause.event_id,
                        correlation_id=state.requested.correlation_id,
                        request=decision.request,
                        source="interceptor",
                        source_id=interceptor.id,
                        source_version=interceptor.version,
                        operation_fingerprint=state.operation.fingerprint,
                    ),
                )
            )
            return decision
        elif isinstance(decision, Reject):
            await record_events(
                (
                    InterceptionRejectedEvent(
                        operation_id=state.operation.operation_id,
                        causation_id=cause.event_id,
                        correlation_id=state.requested.correlation_id,
                        interceptor_id=interceptor.id,
                        interceptor_version=interceptor.version,
                        operation_fingerprint=state.operation.fingerprint,
                        reason=decision.reason,
                    ),
                )
            )
            return decision
        else:
            raise TypeError(f"unsupported interception decision: {type(decision).__name__}")
    return Continue()


def _check_lease(session: AgentSession, lease_lost: asyncio.Event) -> None:
    if lease_lost.is_set():
        raise RunLeaseLostError(f"run lease lost for {session.session_id}/{session.agent_id}")


async def _await_with_lease[ResultT](
    callback: Callable[[], Awaitable[ResultT]],
    session: AgentSession,
    lease_lost: asyncio.Event,
    timeout_seconds: float,
) -> ResultT:
    async def execute() -> ResultT:
        _check_lease(session, lease_lost)
        return await callback()

    _check_lease(session, lease_lost)
    execution = asyncio.create_task(execute())
    lost = asyncio.create_task(lease_lost.wait())
    try:
        done, _ = await asyncio.wait(
            (execution, lost), timeout=timeout_seconds, return_when=asyncio.FIRST_COMPLETED
        )
        _check_lease(session, lease_lost)
        if execution not in done:
            raise TimeoutError("operation timed out")
        return execution.result()
    finally:
        # Do not release resources while a callback is still unwinding its finally blocks.
        await cancel_and_join(execution, lost)
