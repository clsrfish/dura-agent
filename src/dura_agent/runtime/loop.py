from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from functools import partial
from typing import Literal
from uuid import uuid4

from pydantic import JsonValue

from dura_agent.core._async import cancel_and_join
from dura_agent.core.events import (
    ApprovalRequestedEvent,
    Event,
    ExtensionArtifact,
    ExtensionArtifactRecordedEvent,
    InterceptionFailedEvent,
    InterceptionPassedEvent,
    InterceptionRejectedEvent,
    OperationCompletedEvent,
    OperationRequestedEvent,
    OperationStartedEvent,
    ReasoningEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
)
from dura_agent.core.execution import (
    AfterInterception,
    BeforeInterception,
    CallContext,
    Continue,
    Interceptor,
    InterceptorContext,
    OperationContext,
    OperationHandler,
    OperationResult,
    Reject,
    RunContext,
    Suspend,
)
from dura_agent.core.model import ModelRequest
from dura_agent.core.operations import Operation
from dura_agent.core.session.state import AgentSession, OperationState
from dura_agent.core.storage import RunLeaseLostError
from dura_agent.core.tools.contracts import ToolDefinition, ToolExecutionError, ToolOutcome
from dura_agent.runtime.model_context import build_model_request
from dura_agent.runtime.observation import business_deadline


async def run_loop(
    session: AgentSession,
    *,
    run: RunContext,
    execute_operation: OperationHandler,
    consume_tool_call: Callable[[ToolCallDispatchedEvent, OperationContext], Awaitable[None]],
    record_events: Callable[[Sequence[Event]], Awaitable[None]],
    promote_response: Callable[[str], Awaitable[bool]],
    model_call_interceptors: Sequence[Interceptor],
    tool_call_interceptors: Sequence[Interceptor],
    lease_lost: asyncio.Event,
    operation_timeout_seconds: float,
    max_operations: int,
    model_tools: tuple[ToolDefinition, ...] = (),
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
                        session_id=session.session_id,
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
            if not isinstance(waiting, ToolCallDispatchedEvent):
                break
            started_call = active.started
            assert started_call is not None
            try:
                await _await_with_lease(
                    partial(
                        consume_tool_call,
                        waiting.model_copy(deep=True),
                        OperationContext(
                            call=CallContext(
                                operation=active.operation.model_copy(deep=True),
                                session_id=session.session_id,
                            ),
                            run_id=run.run_id,
                            agent_name=run.agent_name,
                            event_id=waiting.event_id,
                            attempt_id=started_call.attempt_id,
                        ),
                    ),
                    session,
                    lease_lost,
                    operation_timeout_seconds,
                )
            except (asyncio.CancelledError, RunLeaseLostError):
                raise
            except Exception as error:
                await record_events(
                    (
                        OperationCompletedEvent(
                            session_id=session.session_id,
                            operation_id=active.operation.operation_id,
                            attempt_id=started_call.attempt_id,
                            outcome="unknown",
                            error=f"{type(error).__name__}: {error}",
                            causation_id=waiting.event_id,
                            correlation_id=waiting.correlation_id,
                        ),
                    )
                )
                raise
            if not await promote_response(waiting.request.request_id):
                break
        try:
            model_request = (
                build_model_request(active.operation, session, model_tools)
                if active.operation.kind == "model"
                else None
            )
            decision = (
                Reject(reason="approval request expired")
                if active.expired is not None
                else await _intercept_before(
                    session,
                    active,
                    record_events,
                    model_call_interceptors
                    if active.operation.kind == "model"
                    else tool_call_interceptors,
                    lease_lost,
                    operation_timeout_seconds,
                    model_request,
                    run,
                )
            )
        except (asyncio.CancelledError, RunLeaseLostError):
            raise
        except Exception as error:
            failure_cause = session.last_event or active.requested
            await record_events(
                (
                    InterceptionFailedEvent(
                        session_id=session.session_id,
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
        # Every tool result is already committed; resume settlement, never execution.
        saved_result = active.tool_result
        started = active.started if operation.kind == "tool" else None
        if started is None:
            started = OperationStartedEvent(
                session_id=session.session_id,
                operation_id=operation.operation_id,
                attempt_id=str(uuid4()),
                causation_id=cause.event_id if cause else None,
                correlation_id=active.requested.correlation_id,
            )
            await record_events((started,))
        result: OperationResult | None = None
        preparation_failed = False
        completion_artifacts: tuple[ExtensionArtifactRecordedEvent, ...] = ()
        try:
            if saved_result is not None:
                result = saved_result
            elif isinstance(decision, Reject):
                result = (
                    ToolCallFinishedEvent(
                        session_id=session.session_id,
                        tool_call_id=operation.operation_id,
                        outcome="failed",
                        result=decision.reason,
                    )
                    if operation.kind == "tool"
                    else ReasoningEvent(
                        session_id=session.session_id,
                        content=f"Operation rejected: {decision.reason}",
                    )
                )
            else:
                invocation = OperationContext(
                    call=CallContext(
                        operation=operation.model_copy(deep=True),
                        session_id=session.session_id,
                        model_request=model_request.model_copy(deep=True)
                        if model_request
                        else None,
                    ),
                    run_id=run.run_id,
                    agent_name=run.agent_name,
                    event_id=active.requested.event_id,
                    attempt_id=started.attempt_id,
                )
                try:
                    result = await _await_with_lease(
                        partial(execute_operation, invocation),
                        session,
                        lease_lost,
                        operation_timeout_seconds,
                    )
                except ToolExecutionError as error:
                    if operation.kind != "tool":
                        raise
                    # Validation rejected delivery; no tool consumer has been called.
                    preparation_failed = True
                    result = ToolCallFinishedEvent(
                        session_id=session.session_id,
                        tool_call_id=operation.operation_id,
                        outcome="failed",
                        result=str(error),
                    )
                if (
                    operation.kind == "tool"
                    and not preparation_failed
                    and not isinstance(result, ToolCallDispatchedEvent)
                ):
                    raise ValueError(
                        "tool operations must dispatch a call before receiving a result"
                    )
            _validate_result(operation, result)
            if saved_result is None:
                session.validate_events((result,))
            if (
                not isinstance(result, ToolCallDispatchedEvent)
                and not isinstance(decision, Reject)
                and not preparation_failed
                and not (isinstance(result, ToolCallFinishedEvent) and result.outcome == "unknown")
            ):
                completion_artifacts = await _await_with_lease(
                    partial(
                        _intercept_after,
                        session,
                        operation,
                        result,
                        model_call_interceptors
                        if operation.kind == "model"
                        else tool_call_interceptors,
                        result.model_copy(update={"correlation_id": started.correlation_id}),
                        model_request,
                        run,
                    ),
                    session,
                    lease_lost,
                    operation_timeout_seconds,
                )
        except (asyncio.CancelledError, RunLeaseLostError):
            raise
        except Exception as error:
            await record_events(
                (
                    OperationCompletedEvent(
                        session_id=session.session_id,
                        operation_id=operation.operation_id,
                        attempt_id=started.attempt_id,
                        outcome="unknown" if operation.kind == "tool" else "failed",
                        error=f"{type(error).__name__}: {error}",
                        details=(
                            {"committed_result_id": saved_result.event_id}
                            if saved_result is not None
                            else {"uncommitted_result": result.model_dump(mode="json")}
                            if result is not None
                            else None
                        ),
                        causation_id=started.event_id,
                        correlation_id=started.correlation_id,
                    ),
                )
            )
            raise

        if isinstance(result, ToolCallDispatchedEvent):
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
            continue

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
        if saved_result is None and outcome != "unknown" and error_text is None:
            persisted.append(
                result.model_copy(
                    update={
                        "operation_id": operation.operation_id,
                        "causation_id": started.event_id,
                        "correlation_id": started.correlation_id,
                    }
                )
            )
        persisted.extend(completion_artifacts)
        persisted.append(
            OperationCompletedEvent(
                session_id=session.session_id,
                operation_id=operation.operation_id,
                attempt_id=started.attempt_id,
                outcome=outcome,
                error=error_text,
                details=details,
                causation_id=persisted[-1].event_id
                if persisted
                else (saved_result or started).event_id,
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
    elif isinstance(result, ToolCallDispatchedEvent):
        if (
            result.tool_call_id != operation.operation_id
            or result.tool_name != operation.name
            or result.operation_fingerprint != operation.fingerprint
            or result.operation_id != operation.operation_id
        ):
            raise ValueError("tool dispatch does not match the requested operation")
    elif not isinstance(result, ToolCallFinishedEvent):
        raise ValueError("tool operation must produce a tool result or dispatch")
    elif result.tool_call_id != operation.operation_id:
        raise ValueError("tool operation returned a result for a different operation")
    if result.operation_id not in (None, operation.operation_id):
        raise ValueError("result operation_id does not match the requested operation")


async def _intercept_before(
    session: AgentSession,
    state: OperationState,
    record_events: Callable[[Sequence[Event]], Awaitable[None]],
    interceptors: Sequence[Interceptor],
    lease_lost: asyncio.Event,
    operation_timeout_seconds: float,
    model_request: ModelRequest | None,
    run: RunContext,
) -> Continue | Reject | Suspend:
    if state.rejected is not None:
        return Reject(reason=state.rejected.reason)
    for interceptor in interceptors:
        if "before" not in interceptor.phases:
            continue
        passed = state.passed.get(interceptor.id)
        if passed is not None:
            if passed.interceptor_version != interceptor.version:
                raise ValueError("interceptor version changed during operation")
            continue
        request = next(
            (item for item in state.requests.values() if item.interceptor_id == interceptor.id),
            None,
        )
        response = state.responses.get(request.request.request_id) if request else None
        if request is not None and request.interceptor_version != interceptor.version:
            raise ValueError("waiting interceptor version changed")
        context = BeforeInterception(
            session_id=session.session_id,
            operation=state.operation.model_copy(deep=True),
            source_event_index=session.next_event_index - 1,
            request=request.request.model_copy(deep=True) if request else None,
            response=response.response.model_copy(deep=True) if response else None,
            responded_at=response.received_at if response else None,
            tool_calls_completed=_tool_calls_completed(session, run),
            model_request=model_request.model_copy(deep=True) if model_request else None,
            artifacts=tuple(event.model_copy(deep=True) for event in session.artifacts),
        )
        decision = await _await_with_lease(
            partial(interceptor.intercept, context),
            session,
            lease_lost,
            operation_timeout_seconds,
        )
        _validate_interceptor_context(context, state.operation, model_request)
        cause = response or request or state.requested
        if not isinstance(decision, Continue | Suspend | Reject):
            raise TypeError(f"unsupported interception decision: {type(decision).__name__}")
        artifacts = _artifact_events(
            decision.artifacts,
            interceptor,
            state.operation,
            "interception",
            cause,
            session.next_event_index - 1,
        )
        if isinstance(decision, Continue):
            await record_events(
                (
                    *artifacts,
                    InterceptionPassedEvent(
                        session_id=session.session_id,
                        operation_id=state.operation.operation_id,
                        causation_id=cause.event_id,
                        correlation_id=state.requested.correlation_id,
                        interceptor_id=interceptor.id,
                        interceptor_version=interceptor.version,
                        operation_fingerprint=state.operation.fingerprint,
                        model_request_fingerprint=(
                            model_request.fingerprint if model_request else None
                        ),
                    ),
                )
            )
        elif isinstance(decision, Suspend):
            if request is not None:
                raise ValueError("an interceptor cannot suspend the same operation twice")
            await record_events(
                (
                    *artifacts,
                    ApprovalRequestedEvent(
                        session_id=session.session_id,
                        operation_id=state.operation.operation_id,
                        causation_id=cause.event_id,
                        correlation_id=state.requested.correlation_id,
                        request=decision.request,
                        interceptor_id=interceptor.id,
                        interceptor_version=interceptor.version,
                        operation_fingerprint=state.operation.fingerprint,
                    ),
                )
            )
            return decision
        elif isinstance(decision, Reject):
            await record_events(
                (
                    *artifacts,
                    InterceptionRejectedEvent(
                        session_id=session.session_id,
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


async def _intercept_after(
    session: AgentSession,
    operation: Operation,
    result: ReasoningEvent | ToolCallFinishedEvent,
    interceptors: Sequence[Interceptor],
    cause: Event,
    model_request: ModelRequest | None,
    run: RunContext,
) -> tuple[ExtensionArtifactRecordedEvent, ...]:
    events: list[ExtensionArtifactRecordedEvent] = []
    for interceptor in interceptors:
        if "after" not in interceptor.phases:
            continue
        context = AfterInterception(
            session_id=session.session_id,
            operation=operation.model_copy(deep=True),
            phase="after",
            tool_calls_completed=_tool_calls_completed(session, run),
            result=result.model_copy(deep=True),
            source_event_index=session.next_event_index - 1,
            model_request=model_request.model_copy(deep=True) if model_request else None,
            artifacts=tuple(event.model_copy(deep=True) for event in session.artifacts),
        )
        decision = await interceptor.intercept(context)
        _validate_interceptor_context(context, operation, model_request)
        if context.result != result:
            raise ValueError("interceptors cannot mutate a call result")
        if not isinstance(decision, Continue):
            raise TypeError("after-call interceptors must return Continue")
        events.extend(
            _artifact_events(
                decision.artifacts,
                interceptor,
                operation,
                "completion",
                cause,
                session.next_event_index - 1,
            )
        )
    return tuple(events)


def _validate_interceptor_context(
    context: InterceptorContext, operation: Operation, model_request: ModelRequest | None
) -> None:
    if context.operation.fingerprint != operation.fingerprint:
        raise ValueError("interceptors cannot mutate an operation")
    if context.model_request != model_request:
        raise ValueError("interceptors cannot mutate a model request")


def _tool_calls_completed(session: AgentSession, run: RunContext) -> int:
    return sum(
        1
        for envelope in session.history
        if envelope.event_index >= run.start_event_index
        and isinstance(envelope.event, ToolCallFinishedEvent)
    )


def _artifact_events(
    proposals: Sequence[ExtensionArtifact],
    interceptor: Interceptor,
    operation: Operation,
    phase: Literal["interception", "completion"],
    cause: Event,
    source_index: int,
) -> tuple[ExtensionArtifactRecordedEvent, ...]:
    events: list[ExtensionArtifactRecordedEvent] = []
    for proposal in proposals:
        artifact = ExtensionArtifact.model_validate(proposal.model_dump(mode="json"))
        covered = artifact.covers_through_event_index
        if covered is not None and covered > source_index:
            raise ValueError("artifact cannot cover future events")
        events.append(
            ExtensionArtifactRecordedEvent(
                session_id=cause.session_id,
                source_id=interceptor.id,
                source_version=interceptor.version,
                hook="model_call" if operation.kind == "model" else "tool_call",
                phase=phase,
                artifact=artifact,
                operation_id=operation.operation_id,
                causation_id=cause.event_id,
                correlation_id=cause.correlation_id,
            )
        )
    return tuple(events)


def _check_lease(session: AgentSession, lease_lost: asyncio.Event) -> None:
    if lease_lost.is_set():
        raise RunLeaseLostError(f"run lease lost for {session.session_id}")


async def _await_with_lease[ResultT](
    callback: Callable[[], Awaitable[ResultT]],
    session: AgentSession,
    lease_lost: asyncio.Event,
    timeout_seconds: float,
) -> ResultT:
    async def execute() -> ResultT:
        _check_lease(session, lease_lost)
        async with business_deadline(timeout_seconds):
            return await callback()

    _check_lease(session, lease_lost)
    execution = asyncio.create_task(execute())
    lost = asyncio.create_task(lease_lost.wait())
    try:
        done, _ = await asyncio.wait((execution, lost), return_when=asyncio.FIRST_COMPLETED)
        _check_lease(session, lease_lost)
        if execution not in done:
            raise TimeoutError("operation timed out")
        return execution.result()
    finally:
        # Do not release resources while a callback is still unwinding its finally blocks.
        await cancel_and_join(execution, lost)
