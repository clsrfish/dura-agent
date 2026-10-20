from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from copy import deepcopy
from dataclasses import replace
from functools import partial
from typing import Literal
from uuid import uuid4

from pydantic import JsonValue

from dura_agent.core._async import business_deadline, cancel_and_join
from dura_agent.core.execution import (
    AfterInterception,
    BeforeInterception,
    CallContext,
    ChildOperationState,
    Continue,
    Interceptor,
    InterceptorContext,
    ModelRequest,
    OperationContext,
    OperationHandler,
    OperationResult,
    Reject,
    RunContext,
    Wait,
)
from dura_agent.core.pipeline import PipelineHandler, PipelineWrapper, compose_pipeline
from dura_agent.core.session.agent_session import AgentSession, OperationState
from dura_agent.core.session.events import (
    EVENT_ADAPTER,
    CallAwaitingEvent,
    CallRequestedEvent,
    CallResultEvent,
    Event,
    ExtensionEvent,
    ModelCallAwaitingEvent,
    ModelCallFinishedEvent,
    ModelCallRequestedEvent,
    ToolCallAwaitingEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
)
from dura_agent.core.storage import RunLeaseLostError
from dura_agent.core.tools.contracts import ToolDefinition, ToolExecutionError
from dura_agent.runtime.model_context import build_model_request


async def run_loop(
    current_session: Callable[[], AgentSession],
    *,
    run: RunContext,
    execute_operation: OperationHandler,
    consume_tool_call: Callable[
        [ToolCallDispatchedEvent, OperationContext], Awaitable[Wait | None]
    ],
    record_events: Callable[[Sequence[Event]], Awaitable[None]],
    pending_result: Callable[[str], Awaitable[CallResultEvent | None]],
    stage_result: Callable[[CallResultEvent], Awaitable[CallResultEvent]],
    finish_result: Callable[[CallResultEvent, Sequence[Event]], Awaitable[None]],
    promote_response: Callable[[str], Awaitable[bool]],
    model_call_interceptors: Sequence[Interceptor],
    tool_call_interceptors: Sequence[Interceptor],
    lease_lost: asyncio.Event,
    operation_timeout_seconds: float,
    max_operations: int,
    model_tools: tuple[ToolDefinition, ...] = (),
) -> None:
    """Run calls to Finished; execution output stays in the inbox until the chain succeeds."""
    if max_operations < 1:
        raise ValueError("max_operations must be positive")
    if operation_timeout_seconds <= 0:
        raise ValueError("operation_timeout_seconds must be positive")

    operations_processed = 0
    while operations_processed < max_operations:
        session = current_session()
        _check_lease(session, lease_lost)
        active = session.active_operation
        if active is None:
            operation = session.next_operation()
            if operation is None:
                break
            previous = session.last_event
            await record_events(
                (
                    operation.model_copy(
                        update={
                            "causation_id": previous.event_id if previous else None,
                            "correlation_id": previous.correlation_id if previous else None,
                        }
                    ),
                )
            )
            session = current_session()
            active = session.operations[operation.operation_id]
        if active.blocked:
            break
        if active.finished:
            raise ValueError("a finished operation cannot remain active")
        for request_id in session.scheduler.reply_dependencies:
            await promote_response(request_id)
        session = current_session()
        active = session.active_operation
        assert active is not None
        if active.waiting_on is not None:
            break
        saved_result = await pending_result(active.requested.operation_id)
        waiting = active.waiting
        if waiting is not None and saved_result is None:
            try:
                dependency = execute_operation.pending_dependency(_child_states(session, active))
                if dependency is not None:
                    await _record_decision(session, active, dependency, record_events)
                    operations_processed += 1
                    continue
                suspension = await _await_with_lease(
                    partial(
                        consume_tool_call,
                        waiting.model_copy(deep=True),
                        OperationContext(
                            call=CallContext(
                                operation=active.requested.model_copy(deep=True),
                                session_id=session.session_id,
                            ),
                            run_id=run.run_id,
                            agent_name=run.agent_name,
                            event_id=waiting.event_id,
                            attempt_id=str(uuid4()),
                            parent=deepcopy(session.parent_request(active.requested)),
                            children=_child_states(session, active),
                        ),
                    ),
                    session,
                    lease_lost,
                    operation_timeout_seconds,
                )
                if suspension is not None:
                    await _record_decision(session, active, suspension, record_events)
                    operations_processed += 1
                    continue
            except (asyncio.CancelledError, RunLeaseLostError):
                raise
            except Exception as error:
                await record_events(
                    (
                        _awaiting_result(
                            active,
                            error=f"{type(error).__name__}: {error}",
                            cause=waiting,
                        ),
                    )
                )
                raise
            saved_result = await pending_result(active.requested.operation_id)
            if saved_result is None:
                break
        try:
            model_request = (
                build_model_request(active.requested, session, model_tools)
                if active.requested.kind == "model"
                else None
            )
            decision = await _intercept_before(
                current_session,
                active.requested.operation_id,
                record_events,
                ()
                if saved_result is not None or active.dispatch is not None
                else model_call_interceptors
                if active.requested.kind == "model"
                else tool_call_interceptors,
                lease_lost,
                operation_timeout_seconds,
                model_request,
                run,
                execute_operation,
            )
        except (asyncio.CancelledError, RunLeaseLostError):
            raise
        except Exception as error:
            session = current_session()
            active = session.operations[active.requested.operation_id]
            failure_cause = session.last_event or active.requested
            if saved_result is not None or active.dispatch is not None:
                await record_events(
                    (
                        _awaiting_result(
                            active,
                            cause=failure_cause,
                            error=f"{type(error).__name__}: {error}",
                            details={"pending_result_id": saved_result.event_id}
                            if saved_result is not None
                            else None,
                        ),
                    )
                )
            else:
                await record_events(
                    _failed_events(
                        session,
                        active,
                        error=f"{type(error).__name__}: {error}",
                        cause=failure_cause,
                    )
                )
            raise
        if isinstance(decision, Wait):
            operations_processed += 1
            continue
        if isinstance(decision, Reject):
            operations_processed += 1
            continue
        session = current_session()
        active = session.operations[active.requested.operation_id]
        operation = active.requested
        cause = session.last_event or active.requested
        result: OperationResult | None = None
        preparation_failed = (
            saved_result is not None and operation.kind == "tool" and active.dispatch is None
        )
        try:
            if saved_result is not None:
                result = saved_result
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
                    attempt_id=str(uuid4()),
                    parent=deepcopy(session.parent_request(active.requested)),
                    children=_child_states(session, active),
                )
                try:
                    output = await _await_with_lease(
                        partial(execute_operation, invocation),
                        session,
                        lease_lost,
                        operation_timeout_seconds,
                    )
                    if isinstance(output, Wait):
                        await _record_decision(
                            session, active, output, record_events, model_request=model_request
                        )
                        operations_processed += 1
                        continue
                    result = output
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
            result = _validate_result(operation, result)
            if isinstance(result, ToolCallDispatchedEvent):
                await record_events(
                    (
                        result.model_copy(
                            update={
                                "causation_id": cause.event_id,
                                "correlation_id": active.requested.correlation_id,
                            }
                        ),
                    )
                )
                continue
            if saved_result is None:
                result = result.model_copy(
                    update={
                        "causation_id": cause.event_id,
                        "correlation_id": active.requested.correlation_id,
                    }
                )
                session.apply(result)
                saved_result = await stage_result(result)
            if isinstance(result, ToolCallFinishedEvent) and result.outcome == "unknown":
                await record_events(
                    (
                        _awaiting_result(
                            active,
                            error="tool execution outcome is unknown",
                            details={"pending_result_id": saved_result.event_id},
                            cause=active.dispatch or active.requested,
                        ),
                    )
                )
                break
            if isinstance(result, ModelCallFinishedEvent) and result.stop_reason in (
                "max_tokens",
                "length",
            ):
                await record_events(
                    (
                        _awaiting_result(
                            active,
                            error=f"model response truncated: {result.stop_reason}",
                            details={
                                "pending_result_id": saved_result.event_id,
                                "partial_response": result.model_dump(mode="json"),
                            },
                            cause=active.requested,
                            input_fingerprint=model_request.fingerprint if model_request else None,
                        ),
                    )
                )
                break
            facts: tuple[ExtensionEvent, ...] = ()
            if not preparation_failed:
                facts = await _await_with_lease(
                    partial(
                        _intercept_after,
                        session,
                        operation,
                        result,
                        model_call_interceptors
                        if operation.kind == "model"
                        else tool_call_interceptors,
                        active.dispatch or active.requested,
                        model_request,
                        run,
                    ),
                    session,
                    lease_lost,
                    operation_timeout_seconds,
                )
            await finish_result(result, facts)
        except (asyncio.CancelledError, RunLeaseLostError):
            raise
        except Exception as error:
            if saved_result is None:
                # Staging can fail after its transaction has committed.
                saved_result = await pending_result(operation.operation_id)
            if saved_result is not None or active.dispatch is not None:
                await record_events(
                    (
                        _awaiting_result(
                            active,
                            error=f"{type(error).__name__}: {error}",
                            details=(
                                {"pending_result_id": saved_result.event_id}
                                if saved_result is not None
                                else None
                            ),
                            cause=active.dispatch or active.requested,
                            input_fingerprint=model_request.fingerprint if model_request else None,
                        ),
                    )
                )
            else:
                await record_events(
                    _failed_events(
                        session, active, error=f"{type(error).__name__}: {error}", cause=cause
                    )
                )
            raise

        operations_processed += 1


def _awaiting_result(
    state: OperationState,
    *,
    error: str,
    cause: Event,
    details: JsonValue = None,
    input_fingerprint: str | None = None,
) -> CallAwaitingEvent:
    return (ModelCallAwaitingEvent if state.requested.kind == "model" else ToolCallAwaitingEvent)(
        session_id=state.requested.session_id,
        operation_id=state.requested.operation_id,
        operation_fingerprint=state.requested.fingerprint,
        input_fingerprint=input_fingerprint,
        dependencies=(state.requested.event_id,),
        error=error,
        details=details,
        causation_id=cause.event_id,
        correlation_id=state.requested.correlation_id,
    )


def _failed_events(
    session: AgentSession, state: OperationState, *, error: str, cause: Event
) -> tuple[Event, ...]:
    result = (
        ModelCallFinishedEvent(
            session_id=session.session_id,
            operation_id=state.requested.operation_id,
            outcome="failed",
            error=error,
            causation_id=cause.event_id,
            correlation_id=state.requested.correlation_id,
        )
        if state.requested.kind == "model"
        else ToolCallFinishedEvent(
            session_id=session.session_id,
            tool_call_id=state.requested.operation_id,
            outcome="failed",
            result=error,
            causation_id=cause.event_id,
            correlation_id=state.requested.correlation_id,
        )
    )
    return failed_call_events(session, result, reason=error)


def failed_call_events(
    session: AgentSession, result: CallResultEvent, *, reason: str
) -> tuple[CallResultEvent, ...]:
    """Close queued children with the failed parent in one event batch."""
    if result.outcome != "failed":
        raise ValueError("child failure cleanup requires a failed parent result")
    children = (
        ModelCallFinishedEvent(
            session_id=session.session_id,
            operation_id=request.operation_id,
            outcome="failed",
            error=reason,
            causation_id=result.event_id,
            correlation_id=result.correlation_id,
        )
        if request.kind == "model"
        else ToolCallFinishedEvent(
            session_id=session.session_id,
            tool_call_id=request.operation_id,
            outcome="failed",
            result=reason,
            causation_id=result.event_id,
            correlation_id=result.correlation_id,
        )
        for request in session.operations[result.operation_id].children
        if not session.operations[request.operation_id].finished
    )
    return result, *children


def _validate_result(operation: CallRequestedEvent, result: OperationResult) -> OperationResult:
    validated = EVENT_ADAPTER.validate_python(result.model_dump(mode="python"), strict=True)
    if not isinstance(
        validated, ModelCallFinishedEvent | ToolCallDispatchedEvent | ToolCallFinishedEvent
    ):
        raise ValueError("execution must return a call result or dispatch")
    result = validated
    if isinstance(operation, ModelCallRequestedEvent):
        if not isinstance(result, ModelCallFinishedEvent):
            raise ValueError("model operation must produce a ModelCallFinishedEvent")
    elif isinstance(result, ToolCallDispatchedEvent):
        if (
            result.tool_call_id != operation.operation_id
            or result.tool_name != operation.name
            or result.operation_fingerprint != operation.fingerprint
        ):
            raise ValueError("tool dispatch does not match the requested operation")
    elif not isinstance(result, ToolCallFinishedEvent):
        raise ValueError("tool operation must produce a tool result or dispatch")
    elif result.tool_call_id != operation.operation_id:
        raise ValueError("tool operation returned a result for a different operation")
    if result.operation_id != operation.operation_id:
        raise ValueError("result operation_id does not match the requested operation")
    return result


async def _intercept_before(
    current_session: Callable[[], AgentSession],
    operation_id: str,
    record_events: Callable[[Sequence[Event]], Awaitable[None]],
    interceptors: Sequence[Interceptor],
    lease_lost: asyncio.Event,
    operation_timeout_seconds: float,
    model_request: ModelRequest | None,
    run: RunContext,
    terminal: OperationHandler,
) -> Continue | Reject | Wait:
    def step(
        interceptor: Interceptor,
    ) -> PipelineWrapper[str, Continue | Reject | Wait]:
        async def intercept(
            operation_id: str,
            call_next: PipelineHandler[str, Continue | Reject | Wait],
        ) -> Continue | Reject | Wait:
            session = current_session()
            current = session.operations[operation_id]
            context = _before_context(session, current, interceptor.id, model_request, run)
            if context.source_version != interceptor.version:
                raise ValueError("interceptor implementation does not match Session binding")
            original = deepcopy(context)
            decision = await _await_with_lease(
                partial(interceptor.intercept, context),
                session,
                lease_lost,
                operation_timeout_seconds,
            )
            _validate_interceptor_context(context, current.requested, model_request)
            if context != original:
                raise ValueError("interceptors cannot mutate their continuation context")
            if not isinstance(decision, Continue | Wait | Reject):
                raise TypeError(f"unsupported interception decision: {type(decision).__name__}")
            await _record_decision(
                session, current, decision, record_events, context.source_id, model_request
            )
            return await call_next(operation_id) if isinstance(decision, Continue) else decision

        return intercept

    async def execute(operation_id: str) -> Continue | Reject | Wait:
        session = current_session()
        current = session.operations[operation_id]
        decision = await terminal.intercept(
            _before_context(session, current, None, model_request, run)
        )
        if isinstance(decision, Wait):
            await _record_decision(
                session, current, decision, record_events, model_request=model_request
            )
        return decision

    return await compose_pipeline(
        execute,
        tuple(step(item) for item in interceptors if "before" in item.phases),
    )(operation_id)


def _before_context(
    session: AgentSession,
    state: OperationState,
    source_id: str | None,
    model_request: ModelRequest | None,
    run: RunContext,
) -> BeforeInterception:
    cause = session.last_event or state.requested
    return BeforeInterception(
        session_id=session.session_id,
        operation=state.requested.model_copy(deep=True),
        source_event_index=session.next_event_index - 1,
        source_event_id=cause.event_id,
        correlation_id=state.requested.correlation_id,
        parent=deepcopy(session.parent_request(state.requested)),
        children=_child_states(session, state),
        tool_calls_completed=_tool_calls_completed(session, run),
        model_request=model_request.model_copy(deep=True) if model_request else None,
        events=tuple(event.model_copy(deep=True) for event in session.extension_events),
        source_id=source_id,
        source_version=session.binding.interceptor_version(
            hook="model_call" if state.requested.kind == "model" else "tool_call",
            source_id=source_id,
            phase="before",
        )
        if source_id is not None
        else None,
    )


def _child_states(session: AgentSession, state: OperationState) -> tuple[ChildOperationState, ...]:
    results: list[ChildOperationState] = []
    for requested in state.children:
        assert requested.child_key is not None
        child = session.operations[requested.operation_id]
        results.append(
            ChildOperationState(
                key=requested.child_key,
                operation=child.requested.model_copy(deep=True),
                status="completed" if child.finished else "blocked" if child.blocked else "pending",
                outcome=child.outcome,
                result=child.result.model_copy(deep=True) if child.result is not None else None,
                source_id=requested.source_id,
            )
        )
    return tuple(results)


async def _record_decision(
    session: AgentSession,
    state: OperationState,
    decision: Continue | Reject | Wait,
    record_events: Callable[[Sequence[Event]], Awaitable[None]],
    source_id: str | None = None,
    model_request: ModelRequest | None = None,
) -> None:
    if source_id is None and decision.events:
        raise ValueError("extension events require an interceptor source")
    if isinstance(decision, Reject) and decision.children:
        raise ValueError("a rejected operation cannot request children")
    cause = session.last_event or state.requested
    source_version = (
        session.binding.interceptor_version(
            hook="model_call" if state.requested.kind == "model" else "tool_call",
            source_id=source_id,
            phase="before",
        )
        if source_id is not None
        else None
    )
    events: list[Event] = list(
        _extension_events(
            decision.events,
            source_id,
            source_version,
            state.requested,
            "interception",
            cause,
            session.next_event_index - 1,
        )
    )
    for request in decision.children:
        if request.operation.session_id != session.session_id:
            raise ValueError("child request belongs to a different Session")
        ancestor = state.requested
        while (parent := session.parent_request(ancestor)) is not None:
            if (
                source_id is not None
                and ancestor.source_id == source_id
                and parent.kind == state.requested.kind
                and ancestor.child_key == request.key
            ):
                raise ValueError("recursive interceptor child dependency")
            ancestor = parent
        child = request.operation.model_copy(
            deep=True,
            update={
                "parent_event_id": state.requested.event_id,
                "child_key": request.key,
                "source_id": source_id,
                "causation_id": cause.event_id,
                "correlation_id": state.requested.correlation_id,
            },
        )
        validated = EVENT_ADAPTER.validate_python(child.model_dump(mode="python"), strict=True)
        if not isinstance(validated, CallRequestedEvent):
            raise ValueError("children must be concrete call requests")
        events.append(validated)
    if isinstance(decision, Wait):
        events.append(
            (ModelCallAwaitingEvent if state.requested.kind == "model" else ToolCallAwaitingEvent)(
                session_id=session.session_id,
                operation_id=state.requested.operation_id,
                dependencies=decision.dependencies,
                source_id=source_id,
                operation_fingerprint=state.requested.fingerprint,
                input_fingerprint=model_request.fingerprint if model_request else None,
                causation_id=events[-1].event_id if events else cause.event_id,
                correlation_id=state.requested.correlation_id,
            )
        )
    elif isinstance(decision, Reject):
        if source_id is None:
            raise ValueError("rejection requires an interceptor source")
        result: ModelCallFinishedEvent | ToolCallFinishedEvent = (
            ToolCallFinishedEvent(
                session_id=session.session_id,
                tool_call_id=state.requested.operation_id,
                outcome="failed",
                result=decision.reason,
            )
            if state.requested.kind == "tool"
            else ModelCallFinishedEvent(
                session_id=session.session_id,
                operation_id=state.requested.operation_id,
                outcome="failed",
                error=decision.reason,
            )
        )
        result = result.model_copy(
            update={
                "causation_id": events[-1].event_id if events else cause.event_id,
                "correlation_id": state.requested.correlation_id,
            }
        )
        events.extend(failed_call_events(session, result, reason=decision.reason))
    if events:
        await record_events(events)


async def _intercept_after(
    session: AgentSession,
    operation: CallRequestedEvent,
    result: ModelCallFinishedEvent | ToolCallFinishedEvent,
    interceptors: Sequence[Interceptor],
    cause: Event,
    model_request: ModelRequest | None,
    run: RunContext,
) -> tuple[ExtensionEvent, ...]:
    def step(
        interceptor: Interceptor,
    ) -> PipelineWrapper[AfterInterception, tuple[ExtensionEvent, ...]]:
        async def intercept(
            original: AfterInterception,
            call_next: PipelineHandler[AfterInterception, tuple[ExtensionEvent, ...]],
        ) -> tuple[ExtensionEvent, ...]:
            context = replace(
                deepcopy(original),
                source_id=interceptor.id,
                source_version=session.binding.interceptor_version(
                    hook="model_call" if operation.kind == "model" else "tool_call",
                    source_id=interceptor.id,
                    phase="after",
                ),
            )
            if context.source_version != interceptor.version:
                raise ValueError("interceptor implementation does not match Session binding")
            expected = deepcopy(context)
            decision = await interceptor.intercept(context)
            _validate_interceptor_context(context, operation, model_request)
            if context.result != result:
                raise ValueError("interceptors cannot mutate a call result")
            if context != expected:
                raise ValueError("interceptors cannot mutate their event context")
            if not isinstance(decision, Continue) or decision.children:
                raise TypeError("after-call interceptors must return Continue")
            events = _extension_events(
                decision.events,
                context.source_id,
                context.source_version,
                operation,
                "completion",
                cause,
                session.next_event_index - 1,
            )
            return (*events, *await call_next(original))

        return intercept

    async def no_events(context: AfterInterception) -> tuple[ExtensionEvent, ...]:
        return ()

    context = AfterInterception(
        session_id=session.session_id,
        operation=operation.model_copy(deep=True),
        parent=deepcopy(session.parent_request(operation)),
        tool_calls_completed=_tool_calls_completed(session, run),
        result=result.model_copy(deep=True),
        source_event_index=session.next_event_index - 1,
        model_request=model_request.model_copy(deep=True) if model_request else None,
        events=tuple(event.model_copy(deep=True) for event in session.extension_events),
        source_event_id=cause.event_id,
        correlation_id=cause.correlation_id,
    )
    return await compose_pipeline(
        no_events, tuple(step(item) for item in interceptors if "after" in item.phases)
    )(context)


def _validate_interceptor_context(
    context: InterceptorContext, operation: CallRequestedEvent, model_request: ModelRequest | None
) -> None:
    if context.operation.fingerprint != operation.fingerprint:
        raise ValueError("interceptors cannot mutate an operation")
    if context.model_request != model_request:
        raise ValueError("interceptors cannot mutate a model request")


def _tool_calls_completed(session: AgentSession, run: RunContext) -> int:
    completed = 0
    for index, event in enumerate(session.history):
        if index < run.start_event_index or not isinstance(event, ToolCallFinishedEvent):
            continue
        parent = session.parent_request(session.operations[event.operation_id].requested)
        if parent is not None:
            parent_result = session.operations[parent.operation_id].result
            if parent_result is not None and event.causation_id == parent_result.event_id:
                # Queued children closed by a failed parent never ran their own chain.
                continue
        completed += 1
    return completed


def _extension_events(
    proposals: Sequence[ExtensionEvent],
    source_id: str | None,
    source_version: str | None,
    operation: CallRequestedEvent,
    phase: Literal["interception", "completion"],
    cause: Event,
    source_index: int,
) -> tuple[ExtensionEvent, ...]:
    events: list[ExtensionEvent] = []
    for proposal in proposals:
        event = ExtensionEvent.model_validate(proposal.model_dump(mode="python"), strict=True)
        if (
            source_id is None
            or event.source_id != source_id
            or event.source_version != source_version
            or event.session_id != cause.session_id
            or event.operation_id != operation.operation_id
            or event.hook != f"{operation.kind}_call"
            or event.phase != phase
            or event.causation_id != cause.event_id
            or event.correlation_id != cause.correlation_id
        ):
            raise ValueError("extension event does not match its interceptor context")
        covered = event.covers_through_event_index
        if covered is not None and covered > source_index:
            raise ValueError("extension event cannot cover future events")
        events.append(event)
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
