"""Per-Session execution under host-supplied authority and capabilities."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass, replace

from duraagent.harness.domain import (
    CallAttemptFailedEvent,
    CallReportTransformedEvent,
    CallRetryScheduledEvent,
    CallStartedEvent,
    ContributedEvent,
    ExternalInputEvent,
    ModelCall,
    ModelCallRequestEvent,
    ModelResultEvent,
    ResumeRequestedEvent,
    Session,
    ToolCall,
    ToolResponse,
    TurnLimitReachedEvent,
    UserInputEvent,
)
from duraagent.harness.domain._validation import Json, json_equal, matches_schema, revalidated
from duraagent.harness.domain.events import CallRequestEvent, Event
from duraagent.harness.domain.repositories import HistoryEntry
from duraagent.harness.domain.value_objects import ModelSettings, ToolResultSpec
from duraagent.harness.extensions.api._composition import Composition
from duraagent.harness.extensions.api._contracts import (
    BoundTool,
    InvocationObserver,
    ToolContext,
    ToolRuntimeHandle,
    Wrapper,
)
from duraagent.harness.extensions.api._registry import typed_value

from ._contracts import (
    Await,
    Continue,
    Decision,
    EphemeralUpdate,
    ExecutionPoint,
    InvocationContext,
    InvocationResult,
    ModelInvocation,
    ModelResponse,
    ObservationContext,
    ReceiptPendingError,
    Reject,
    Report,
    RetryDecision,
    RunLeaseLostError,
    SessionVersionConflictError,
    StagedResult,
    ToolInvocation,
    parse_model_selector,
)
from ._model_input import prepare_model_input
from ._observation import _bind_observation_context
from ._ports import RuntimeStore, ToolExecutions
from ._providers import resolve_provider

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _BeforeOutcome:
    session: Session
    model: ModelSettings | None = None
    arguments: dict[str, Json] | None = None


class _IncompleteModelResponse(ValueError):
    def __init__(self, report: ModelResponse):
        super().__init__("Execution report is not definitive")
        self.report = ModelResponse(
            session_id=report.session_id,
            call_id=report.call_id,
            outcome="failed",
            error=str(self),
            metadata=report.metadata,
            stop_reason=report.stop_reason,
        )


async def _invoke(
    context: object,
    wrappers: list[tuple[str, Wrapper]],
    terminal: Callable[[object], Awaitable[object]],
) -> object:
    async def step(index: int, current: object) -> object:
        current = deepcopy(current)
        baseline = deepcopy(current)
        if index == len(wrappers):
            result = await terminal(current)
        else:

            async def call_next(proposed: object) -> object:
                if not json_equal(proposed, baseline):
                    raise ValueError("Wrapper changed fixed invocation input")
                return await step(index + 1, proposed)

            result = await wrappers[index][1](current, call_next)
        if not json_equal(current, baseline):
            raise ValueError("Invocation changed fixed input")
        return result

    return await step(0, context)


async def _observe_event(
    composition: Composition, entry: HistoryEntry, *, context: ObservationContext
) -> None:
    async def publish(index: int, envelope: object) -> object:
        wrappers = composition.wrappers["event_commit"]
        if index == len(wrappers):
            return None

        async def next_observer(current: object) -> object:
            return await publish(index + 1, current)

        return await wrappers[index][1](envelope, next_observer)

    with _bind_observation_context(context):
        try:
            await publish(0, deepcopy(entry))
        except Exception:
            logger.exception("Post-commit observer failed")


async def _observe_invocation[T: Report](
    context: InvocationContext,
    observers: list[InvocationObserver],
    terminal: Callable[[], Awaitable[T]],
) -> T:
    completions: list[Callable[[InvocationResult], None]] = []
    outcome = InvocationResult()
    try:
        for observer in observers:
            try:
                completion = observer(deepcopy(context))
                if not callable(completion):
                    raise TypeError("Invocation observer must return a completion callback")
                completions.append(completion)
            except Exception as error:
                logger.warning(
                    "Invocation observer initialization failed (%s)", type(error).__name__
                )
        report = await terminal()
        outcome = InvocationResult(report=report)
        return report
    except BaseException as error:
        outcome = InvocationResult(
            report=error.report if isinstance(error, _IncompleteModelResponse) else None,
            error_type=f"{type(error).__module__}.{type(error).__qualname__}",
            cancelled=isinstance(error, asyncio.CancelledError),
        )
        raise
    finally:
        cancellation: asyncio.CancelledError | None = None
        for completion in reversed(completions):
            try:
                completion(deepcopy(outcome))
            except asyncio.CancelledError as error:
                if cancellation is None:
                    cancellation = error
            except Exception as error:
                logger.warning("Invocation observer completion failed (%s)", type(error).__name__)
        if cancellation is not None and not outcome.cancelled:
            raise cancellation


class SessionExecution:
    def __init__(
        self,
        *,
        store: RuntimeStore,
        tool_executions: ToolExecutions,
        composition: Composition,
        restore: Callable[[], Awaitable[Session]],
        lease_seconds: float,
        observation_context: ObservationContext,
        tool_runtime: ToolRuntimeHandle | None = None,
        ephemeral_emit: Callable[[EphemeralUpdate], None] | None = None,
        on_inputs_consumed: Callable[[], Awaitable[None]] | None = None,
    ):
        self.store = store
        self.tool_executions = tool_executions
        self.composition = composition
        self._restore = restore
        self.lease_seconds = lease_seconds
        self.observation_context = observation_context
        self._tool_runtime = tool_runtime
        self._ephemeral_emit = ephemeral_emit
        self._on_inputs_consumed = on_inputs_consumed
        self._commit_lock = asyncio.Lock()

    @staticmethod
    def _sibling_tool_source(call: ModelCall | ToolCall) -> str | None:
        if not isinstance(call, ToolCall):
            return None
        origin = call.request.origin
        if origin is None or (origin.status, origin.point) != ("completed", "result"):
            return None
        return origin.call_id

    @staticmethod
    def _unaccepted_tool_requests(session: Session) -> tuple[CallRequestEvent, ...]:
        from duraagent.harness.domain import ToolCallRequestEvent

        for call in session.calls.values():
            if not isinstance(call, ModelCall) or call.result is None or not call.result.tool_calls:
                continue
            accepted = {
                child.request.origin.key
                for child in call.derived
                if isinstance(child, ToolCall)
                and child.request.origin is not None
                and (child.request.origin.status, child.request.origin.point)
                == ("completed", "result")
            }
            pending = tuple(
                call.derive(
                    ToolCallRequestEvent(
                        session_id=session.session_id,
                        name=tool.name,
                        arguments=tool.arguments,
                    ),
                    point="result",
                    key=tool.tool_call_id,
                )
                for tool in call.result.tool_calls
                if tool.tool_call_id not in accepted
            )
            if pending:
                return pending
        return ()

    async def run(self, session_id: str, owner: str) -> None:
        while True:
            try:
                await self._run_turn(session_id, owner)
                return
            except SessionVersionConflictError:
                logger.debug("Concurrent admission requires a fresh Session decision")

    async def _run_turn(self, session_id: str, owner: str) -> None:
        session = await self._restore()
        previous = await self.store.read_turn(session_id=session_id)
        if (
            previous is not None
            and not previous.exhausted
            and previous.operations >= session.config.max_operations_per_run
            and not previous.inflight_call_ids
        ):
            session = await self._commit(
                session,
                (
                    TurnLimitReachedEvent(
                        session_id=session_id,
                        turn_id=previous.turn_id,
                        operations=previous.operations,
                        limit=session.config.max_operations_per_run,
                    ),
                ),
                owner,
            )
        turn = await self.store.begin_turn(session_id=session_id, owner=owner)
        if turn.exhausted:
            await self.store.mark_idle(session_id=session_id, owner=owner)
            return
        inputs = await self.store.pending_inputs(session_id=session_id)
        ordinary = tuple(
            event
            for event in inputs
            if isinstance(event, UserInputEvent | ResumeRequestedEvent | ExternalInputEvent)
        )
        if ordinary and turn.operations == 0:
            retries = []
            if any(isinstance(event, ResumeRequestedEvent) for event in ordinary):
                for call in session.calls.values():
                    if (
                        call.finished
                        or call.attempt_failure is None
                        or call.retry is not None
                        or await self.store.read_response(
                            session_id=session_id, call_id=call.request.call_id
                        )
                        is not None
                    ):
                        continue
                    evidence = (
                        await self.tool_executions.read_tool_call(
                            session_id=session_id, call_id=call.request.call_id
                        )
                        if isinstance(call, ToolCall)
                        else None
                    )
                    if evidence is not None and evidence.state == "completed":
                        continue
                    retries.append(
                        CallRetryScheduledEvent(
                            session_id=session_id,
                            call_id=call.request.call_id,
                            causation_id=call.attempt_failure.event_id,
                            retry_at=self.store.now(),
                        )
                    )
            session = await self._commit(
                session,
                tuple(retries),
                owner,
                consume_inputs=tuple(event.event_id for event in ordinary),
            )
        while True:
            turn = await self.store.read_turn(session_id=session_id)
            if turn is None:
                raise ValueError("Missing durable processing turn")
            if (
                turn.operations >= session.config.max_operations_per_run
                and not turn.inflight_call_ids
            ):
                await self._commit(
                    session,
                    (
                        TurnLimitReachedEvent(
                            session_id=session_id,
                            turn_id=turn.turn_id,
                            operations=turn.operations,
                            limit=session.config.max_operations_per_run,
                        ),
                    ),
                    owner,
                )
                break
            remaining = max(0, session.config.max_operations_per_run - turn.operations)
            if turn.inflight_call_ids:
                inflight = [session.calls[call_id] for call_id in turn.inflight_call_ids]
                if len(inflight) > 1:
                    runnable_inflight = tuple(
                        [
                            call
                            for call in inflight
                            if not call.finished and not call.waiting and await self._runnable(call)
                        ]
                    )
                    if not runnable_inflight:
                        break
                    progressed = await self._run_tool_batch(session_id, runnable_inflight, owner)
                    session = await self._restore()
                    if not progressed:
                        break
                    continue
                call = inflight[0]
                if call.waiting or not await self._runnable(call):
                    break
                await self.store.begin_operation(
                    session_id=session_id,
                    owner=owner,
                    call_id=call.request.call_id,
                    expected_next_index=session.version,
                )
                progressed = await self._advance(session, call, owner)
                await self.store.finish_operation(
                    session_id=session_id, owner=owner, call_id=call.request.call_id
                )
                session = await self._restore()
                if not progressed:
                    break
                continue
            candidates = [
                call for call in session.calls.values() if not call.finished and not call.waiting
            ]
            runnable_existing = [call for call in candidates if await self._runnable(call)]
            unaccepted_tools = self._unaccepted_tool_requests(session)
            if unaccepted_tools:
                source_id = (
                    unaccepted_tools[0].origin.call_id
                    if unaccepted_tools[0].origin is not None
                    else None
                )
                has_other_runnable = any(
                    self._sibling_tool_source(call) != source_id for call in runnable_existing
                )
                if not has_other_runnable:
                    existing_same_source = [
                        call
                        for call in runnable_existing
                        if self._sibling_tool_source(call) == source_id
                    ]
                    slots = max(0, remaining - len(existing_same_source))
                    if slots > 0:
                        session = await self._commit(session, unaccepted_tools[:slots], owner)
                        candidates = [
                            call
                            for call in session.calls.values()
                            if not call.finished and not call.waiting
                        ]
                        runnable_existing = [
                            call for call in candidates if await self._runnable(call)
                        ]
            if runnable_existing:
                first = runnable_existing[0]
                first_source = self._sibling_tool_source(first)
                if first_source is not None:
                    batch = tuple(
                        call
                        for call in runnable_existing
                        if self._sibling_tool_source(call) == first_source
                    )[:remaining]
                    if len(batch) > 1:
                        progressed = await self._run_tool_batch(session_id, batch, owner)
                        session = await self._restore()
                        if not progressed:
                            break
                        continue
                call = first
                await self.store.begin_operation(
                    session_id=session_id,
                    owner=owner,
                    call_id=call.request.call_id,
                    expected_next_index=session.version,
                )
                progressed = await self._advance(session, call, owner)
                await self.store.finish_operation(
                    session_id=session_id, owner=owner, call_id=call.request.call_id
                )
                session = await self._restore()
                if not progressed:
                    break
                continue
            request = session.next_request()
            if request is None:
                break
            if request.call_id not in session.calls:
                consume_inputs: tuple[str, ...] = ()
                if isinstance(request, ModelCallRequestEvent) and request.origin is None:
                    pending_inputs = (
                        await self.store.read_snapshot(session_id=session_id)
                    ).pending_inputs
                    accepted_ids = {event.event_id for event in session.history}
                    consume_inputs = tuple(
                        event.event_id
                        for event in pending_inputs
                        if isinstance(
                            event,
                            UserInputEvent | ResumeRequestedEvent | ExternalInputEvent,
                        )
                        and event.event_id in accepted_ids
                    )
                session = await self._commit(
                    session,
                    (request,),
                    owner,
                    consume_inputs=consume_inputs,
                )
            call = session.calls[request.call_id]
            if call.waiting:
                break
            if not await self._runnable(call):
                break
            await self.store.begin_operation(
                session_id=session_id,
                owner=owner,
                call_id=request.call_id,
                expected_next_index=session.version,
            )
            progressed = await self._advance(session, call, owner)
            await self.store.finish_operation(
                session_id=session_id, owner=owner, call_id=request.call_id
            )
            session = await self._restore()
            if not progressed:
                break
        await self.store.mark_idle(session_id=session_id, owner=owner)

    async def _run_tool_batch(
        self,
        session_id: str,
        batch: tuple[ModelCall | ToolCall, ...],
        owner: str,
    ) -> bool:
        session = await self._restore()
        for call in batch:
            await self.store.begin_operation(
                session_id=session_id,
                owner=owner,
                call_id=call.request.call_id,
                expected_next_index=session.version,
            )
        deferred_idle = [False]

        tasks = [
            asyncio.create_task(
                self._advance_concurrent_tool(
                    session_id, call.request.call_id, owner, deferred_idle=deferred_idle
                )
            )
            for call in batch
        ]
        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)
        except asyncio.CancelledError:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        lease_error: RunLeaseLostError | None = None
        primary_error: BaseException | None = None
        conflict_error: SessionVersionConflictError | None = None
        any_progressed = False
        for result in results:
            if isinstance(result, RunLeaseLostError):
                if lease_error is None:
                    lease_error = result
            elif isinstance(result, SessionVersionConflictError):
                if conflict_error is None:
                    conflict_error = result
            elif isinstance(result, BaseException):
                if primary_error is None:
                    primary_error = result
            elif result:
                any_progressed = True
        error_to_raise = lease_error or primary_error or conflict_error
        if deferred_idle[0] and lease_error is None:
            await self.store.mark_idle(session_id=session_id, owner=owner)
        if error_to_raise is not None:
            raise error_to_raise
        return any_progressed

    async def _advance_concurrent_tool(
        self,
        session_id: str,
        call_id: str,
        owner: str,
        *,
        deferred_idle: list[bool],
    ) -> bool:
        override_arguments: dict[str, Json] | None = None
        async with self._commit_lock:
            session = await self._restore()
            call = session.calls[call_id]
            if call.finished or call.waiting:
                await self.store.finish_operation(
                    session_id=session_id, owner=owner, call_id=call_id
                )
                return True
            staged = await self.store.staged_result(
                session_id=session_id,
                call_id=call_id,
                owner=owner,
                lease_seconds=self.lease_seconds,
            )
            if staged is not None:
                await self._finalize(session, call, staged, owner)
                await self.store.finish_operation(
                    session_id=session_id, owner=owner, call_id=call_id
                )
                return True
            if call.status == "before":
                prepared = await self._before(session, call, owner)
                if prepared is None:
                    await self.store.finish_operation(
                        session_id=session_id, owner=owner, call_id=call_id
                    )
                    return True
                session = prepared.session
                override_arguments = prepared.arguments
                call = session.calls[call_id]
            if not isinstance(call, ToolCall):
                raise ValueError("Concurrent execution requires a Tool Call")
            request = call.request
            tool = self.composition.tools.get(request.name)
            if tool is None or (
                session.config.tools is not None and request.name not in session.config.tools
            ):
                await self._fail(session, call, owner, f"Unavailable tool: {request.name}")
                raise LookupError(f"Unavailable tool: {request.name}")
            newly_started = call.start is None
            if newly_started:
                try:
                    raw_arguments = (
                        override_arguments if override_arguments is not None else request.arguments
                    )
                    arguments = self._arguments(tool, raw_arguments)
                    result_spec = (
                        await tool.prepare(arguments)
                        if tool.prepare is not None
                        else ToolResultSpec()
                    )
                    start = CallStartedEvent(
                        session_id=session.session_id,
                        call_id=request.call_id,
                        result_spec=result_spec,
                        arguments=override_arguments,
                    )
                    session.accept(start)
                except Exception as error:
                    await self._fail(session, call, owner, str(error) or type(error).__name__)
                    raise
                session = await self._commit(session, (start,), owner)
                call = session.calls[request.call_id]
            start = call.start
            if start is None or start.result_spec is None:
                raise ValueError("Missing accepted Tool execution start")
            result_spec = start.result_spec
            report = await self.store.read_response(
                session_id=session.session_id, call_id=request.call_id
            )
            execution = await self.tool_executions.read_tool_call(
                session_id=session.session_id, call_id=request.call_id
            )
            if report is None and execution is not None and execution.state == "completed":
                if execution.outcome is None:
                    raise ValueError("Completed tool effect lacks a definitive report")
                deadline = result_spec.expires_at
                if (
                    deadline is not None
                    and execution.received_at is not None
                    and execution.received_at >= deadline
                ):
                    await self._fail(
                        session, call, owner, "Tool execution expired before its durable report"
                    )
                    await self.store.finish_operation(
                        session_id=session_id, owner=owner, call_id=call_id
                    )
                    return True
                report = ToolResponse(
                    session_id=session.session_id,
                    call_id=request.call_id,
                    outcome=execution.outcome,
                    result=execution.result,
                    received_at=execution.received_at,
                )
            if report is not None:
                await self._stage(session, call, report, owner)
                await self.store.finish_operation(
                    session_id=session_id, owner=owner, call_id=call_id
                )
                return True
            deadline = result_spec.expires_at
            if deadline is not None and self.store.now() >= deadline:
                await self._fail(session, call, owner, "Tool execution expired")
                await self.store.finish_operation(
                    session_id=session_id, owner=owner, call_id=call_id
                )
                return True
            if tool.handler is None:
                await self.store.finish_operation(
                    session_id=session_id, owner=owner, call_id=call_id
                )
                return newly_started
            try:
                claim = await self.tool_executions.claim_tool_call(
                    session_id=session.session_id, request=request, owner=owner
                )
            except ReceiptPendingError as error:
                raise SessionVersionConflictError(
                    "Concurrent receipt superseded the tool progression snapshot"
                ) from error
            if claim.state != "claimed":
                if claim.state != "completed":
                    raise ValueError("Execution claim has an invalid state")
                raise SessionVersionConflictError("Known tool output superseded invocation")
            session_snapshot = session
            call_snapshot = call

        produced: ToolResponse | None = None
        invoked = False
        boundary_error: Exception | None = None

        async def consume() -> ToolResponse:
            nonlocal produced, invoked, boundary_error
            if boundary_error is not None:
                raise boundary_error
            if invoked:
                raise ValueError("A tool continuation cannot perform its effect twice")
            try:
                async with self._commit_lock:
                    fresh = await self._restore()
                    fresh_call = fresh.calls.get(request.call_id)
                    if fresh_call is None or fresh_call.finished or fresh_call.waiting:
                        raise SessionVersionConflictError(
                            "Concurrent update superseded tool invocation"
                        )
                    await self.store.begin_operation(
                        session_id=session_snapshot.session_id,
                        owner=owner,
                        call_id=request.call_id,
                        expected_next_index=fresh.version,
                    )
                    current = await self.tool_executions.claim_tool_call(
                        session_id=session_snapshot.session_id, request=request, owner=owner
                    )
                    if current.state == "completed":
                        raise ReceiptPendingError("Known tool output superseded invocation")
                    if current.state != "claimed":
                        raise ValueError("Execution claim has an invalid state")
            except Exception as error:
                boundary_error = error
                raise
            invoked = True
            if tool.handler is None:
                raise TypeError("Local consumption requires a handler")

            async def perform() -> ToolResponse:
                assert tool.handler is not None
                effective_arguments = (
                    start.arguments if start.arguments is not None else request.arguments
                )
                typed_arguments = self._arguments(tool, effective_arguments)
                cancel_event = asyncio.Event()
                tool_context = ToolContext(
                    session_id=session_snapshot.session_id,
                    call_id=request.call_id,
                    session_metadata=session_snapshot.metadata,
                    session_config=session_snapshot.config,
                    cancelled=cancel_event,
                    runtime=self._tool_runtime,
                    _emit=self._ephemeral_emit,
                )
                handler_task = asyncio.create_task(tool.handler(typed_arguments, tool_context))
                try:
                    value = await asyncio.shield(handler_task)
                except asyncio.CancelledError:
                    cancel_event.set()
                    if handler_task.done():
                        if handler_task.cancelled():
                            handler_task.result()
                        else:
                            error = handler_task.exception()
                            if error is not None:
                                logger.error(
                                    "Tool handler failed on cancellation boundary",
                                    exc_info=error,
                                )
                        raise
                    handler_task.cancel()
                    try:
                        await asyncio.wait_for(handler_task, timeout=2.0)
                    except (asyncio.CancelledError, TimeoutError):
                        pass
                    except Exception:
                        logger.exception("Tool handler cleanup failed after cancellation")
                    raise
                matches_schema(value, result_spec.result_schema)
                return ToolResponse(
                    session_id=session_snapshot.session_id,
                    call_id=request.call_id,
                    result=value,
                )

            origin = request.origin
            source = session_snapshot.calls.get(origin.call_id) if origin is not None else None
            model_tool_call_id = (
                origin.key
                if origin is not None
                and (origin.status, origin.point) == ("completed", "result")
                and isinstance(source, ModelCall)
                else None
            )
            response = await _observe_invocation(
                ToolInvocation(
                    request=request,
                    definition=tool.definition,
                    model_tool_call_id=model_tool_call_id,
                ),
                self.composition.observers["tool_call"],
                perform,
            )
            produced = deepcopy(response)
            return response

        try:
            outcome = await self._invoke_call(session_snapshot, call_snapshot, consume)
            if boundary_error is not None:
                raise boundary_error
            if isinstance(outcome, Await):
                if invoked:
                    raise ValueError("A consumer cannot suspend after invoking its effect")
                session_snapshot.accept(
                    *self._derived_additions(session_snapshot, call_snapshot, outcome)
                )
            else:
                if not isinstance(outcome, ToolResponse):
                    raise TypeError("Tool consumers must return a ToolResponse or derived requests")
                outcome = revalidated(outcome)
                self._check_report_owner(outcome, call_snapshot)
                if outcome.outcome == "unknown":
                    raise ValueError("Execution report is not definitive")
                if outcome.outcome == "succeeded":
                    matches_schema(outcome.result, result_spec.result_schema)
        except Exception as error:
            if boundary_error is not None:
                if isinstance(boundary_error, ReceiptPendingError):
                    raise SessionVersionConflictError(
                        "Concurrent receipt superseded the tool progression snapshot"
                    ) from boundary_error
                raise
            async with self._commit_lock:
                fresh = await self._restore()
                fresh_call = fresh.calls[call_id]
                if produced is not None:
                    await self.tool_executions.complete_tool_call(
                        session_id=fresh.session_id,
                        request=request,
                        owner=owner,
                        outcome=produced.outcome,
                        result=produced.result,
                    )
                else:
                    try:
                        retry_decision = self._classify_retry(fresh, fresh_call, error)
                    except Exception as policy_error:
                        if await self._fail_or_retain(
                            fresh,
                            fresh_call,
                            owner,
                            policy_error,
                            reason=str(policy_error) or type(policy_error).__name__,
                            context="Consumer",
                            mark_idle=False,
                        ):
                            deferred_idle[0] = True
                        raise policy_error from error
                    if retry_decision.retryable:
                        await self._attempt_failed(
                            fresh_call,
                            owner,
                            error,
                            decision=retry_decision,
                            mark_idle=False,
                        )
                        deferred_idle[0] = True
                    else:
                        if await self._fail_or_retain(
                            fresh,
                            fresh_call,
                            owner,
                            error,
                            reason=retry_decision.reason or str(error) or type(error).__name__,
                            context="Consumer",
                            mark_idle=False,
                        ):
                            deferred_idle[0] = True
            raise
        async with self._commit_lock:
            fresh = await self._restore()
            fresh_call = fresh.calls[call_id]
            if isinstance(outcome, Await):
                await self._accept_await(fresh, fresh_call, outcome, owner)
            else:
                await self.tool_executions.complete_tool_call(
                    session_id=fresh.session_id,
                    request=request,
                    owner=owner,
                    outcome=outcome.outcome,
                    result=outcome.result,
                )
                await self._stage(fresh, fresh_call, outcome, owner)
            await self.store.finish_operation(session_id=session_id, owner=owner, call_id=call_id)
        return True

    async def _runnable(self, call: ModelCall | ToolCall) -> bool:
        if call.attempt_failure is not None:
            if (
                await self.store.read_response(
                    session_id=call.request.session_id, call_id=call.request.call_id
                )
                is not None
            ):
                return True
            evidence = (
                await self.tool_executions.read_tool_call(
                    session_id=call.request.session_id, call_id=call.request.call_id
                )
                if isinstance(call, ToolCall)
                else None
            )
            if evidence is not None and evidence.state == "completed":
                return True
            if call.retry is None or self.store.now() < call.retry.retry_at:
                return False
        start = call.start
        if start is None or not isinstance(call, ToolCall):
            return True
        request = call.request
        if start.result_spec is None:
            raise ValueError("Tool execution has no result specification")
        tool = self.composition.tools.get(request.name)
        if tool is None or tool.handler is not None:
            return True
        return await self.store.read_response(
            session_id=call.request.session_id, call_id=call.request.call_id
        ) is not None or (
            start.result_spec.expires_at is not None
            and self.store.now() >= start.result_spec.expires_at
        )

    async def _advance(self, session: Session, call: ModelCall | ToolCall, owner: str) -> bool:
        staged = await self.store.staged_result(
            session_id=session.session_id,
            call_id=call.request.call_id,
            owner=owner,
            lease_seconds=self.lease_seconds,
        )
        if staged is not None:
            await self._finalize(session, call, staged, owner)
            return True
        override_model: ModelSettings | None = None
        override_arguments: dict[str, Json] | None = None
        if call.status == "before":
            prepared = await self._before(session, call, owner)
            if prepared is None:
                return True
            session = prepared.session
            override_model = prepared.model
            override_arguments = prepared.arguments
            call = session.calls[call.request.call_id]
        if isinstance(call, ModelCall):
            if call.start is None:
                session = await self._commit(
                    session,
                    (
                        CallStartedEvent(
                            session_id=session.session_id,
                            call_id=call.request.call_id,
                            model=override_model,
                        ),
                    ),
                    owner,
                )
                call = session.calls[call.request.call_id]
            response = await self.store.read_response(
                session_id=session.session_id, call_id=call.request.call_id
            )
            supplied = response if isinstance(response, ModelResponse) else None
            produced: ModelResponse | None = None
            rejected: ModelResponse | None = None
            invoked = False
            boundary_error: Exception | None = None

            async def invoke() -> ModelResponse:
                nonlocal produced, invoked, boundary_error
                if boundary_error is not None:
                    raise boundary_error
                if invoked:
                    raise ValueError("A model continuation cannot invoke its provider twice")
                existing = await self.store.read_response(
                    session_id=session.session_id, call_id=call.request.call_id
                )
                if isinstance(existing, ModelResponse):
                    produced = deepcopy(existing)
                    return existing
                try:
                    await self.store.begin_operation(
                        session_id=session.session_id,
                        owner=owner,
                        call_id=call.request.call_id,
                        expected_next_index=session.version,
                    )
                except Exception as error:
                    boundary_error = error
                    raise
                invoked = True
                request = call.request
                if not isinstance(request, ModelCallRequestEvent):
                    raise TypeError("Model execution requires a model request")
                model_input = prepare_model_input(
                    request,
                    session,
                    tuple(tool.definition for tool in self.composition.tools.values()),
                    projectors=tuple(self.composition.model_input_projectors),
                )
                provider = resolve_provider(self.composition.providers, model_input.model.name)
                binding = self.composition.providers[
                    parse_model_selector(model_input.model.name)[0]
                ]

                async def complete() -> ModelResponse:
                    nonlocal rejected
                    response = await provider.complete(
                        model_input, session_id=session.session_id, call_id=request.call_id
                    )
                    if not isinstance(response, ModelResponse):
                        raise TypeError("The terminal Provider must return a ModelResponse")
                    response = revalidated(response)
                    self._check_report_owner(response, call)
                    if not response.definitive:
                        error = _IncompleteModelResponse(response)
                        rejected = error.report
                        raise error
                    return response

                response = await _observe_invocation(
                    ModelInvocation(
                        request=request,
                        model_input=model_input,
                        provider_id=binding.provider_id,
                        provider_type=binding.provider_type,
                    ),
                    self.composition.observers["model_call"],
                    complete,
                )
                produced = deepcopy(response)
                return response

            try:
                report = (
                    supplied
                    if supplied is not None
                    else await self._invoke_call(session, call, invoke)
                )
                if boundary_error is not None:
                    raise boundary_error
                if isinstance(report, Await):
                    if invoked:
                        raise ValueError(
                            "A model wrapper cannot suspend after invoking its provider"
                        )
                    session.accept(*self._derived_additions(session, call, report))
                else:
                    if not isinstance(report, ModelResponse):
                        raise TypeError("Provider must return a ModelResponse")
                    report = revalidated(report)
                    self._check_report_owner(report, call)
                    if not report.definitive:
                        raise _IncompleteModelResponse(report)
            except Exception as error:
                if boundary_error is not None:
                    raise
                if rejected is None and isinstance(error, _IncompleteModelResponse):
                    rejected = error.report
                if produced is not None:
                    await self._receive(session, produced, owner)
                elif rejected is None:
                    try:
                        retry_decision = self._classify_retry(session, call, error)
                    except Exception as policy_error:
                        await self._fail_or_retain(
                            session,
                            call,
                            owner,
                            policy_error,
                            reason=str(policy_error) or type(policy_error).__name__,
                            context="Model",
                        )
                        raise policy_error from error
                    if retry_decision.retryable:
                        await self._attempt_failed(call, owner, error, decision=retry_decision)
                    else:
                        await self._fail_or_retain(
                            session,
                            call,
                            owner,
                            error,
                            reason=retry_decision.reason or str(error) or type(error).__name__,
                            model_report=rejected,
                            context="Model",
                        )
                else:
                    await self._fail_or_retain(
                        session,
                        call,
                        owner,
                        error,
                        reason=str(error) or type(error).__name__,
                        model_report=rejected,
                        context="Model",
                    )
                raise
            if isinstance(report, Await):
                await self._accept_await(session, call, report, owner)
            else:
                await self._stage(session, call, report, owner)
            return True
        try:
            return await self._tool(session, call, owner, override_arguments=override_arguments)
        except ReceiptPendingError as error:
            raise SessionVersionConflictError(
                "Concurrent receipt superseded the tool progression snapshot"
            ) from error

    async def _invoke_call(
        self,
        session: Session,
        call: ModelCall | ToolCall,
        terminal: Callable[[], Awaitable[object]],
    ) -> object:
        hook = f"{call.request.kind}_call"
        wrappers = self.composition.wrappers[hook]

        async def step(index: int) -> object:
            if index == len(wrappers):
                return await terminal()
            name, wrapper = wrappers[index]
            origin_id, version = self.composition.wrapper_origins[name]
            point = ExecutionPoint(
                origin_id=origin_id,
                origin_version=version,
                hook=hook,
                phase="execution",
                point=name,
            )
            forwarded = []

            async def call_next() -> object:
                result = await step(index + 1)
                forwarded.append(result)
                return result

            baseline = session.history, deepcopy(point)
            result = await wrapper(session, call.request.call_id, point, call_next)
            if not json_equal((session.history, point), baseline):
                raise ValueError("Wrapper changed fixed invocation input")
            if isinstance(result, Await) and not any(result is value for value in forwarded):
                self._derived_additions(session, call, result, point)
            return result

        return await step(0)

    def _classify_retry(
        self, session: Session, call: ModelCall | ToolCall, error: Exception
    ) -> RetryDecision:
        hook = f"{call.request.kind}_call"
        now = self.store.now()
        for policy in self.composition.retry_policies[hook]:
            decision = policy(deepcopy(session), call.request.call_id, error, now)
            if decision is None:
                continue
            if not isinstance(decision, RetryDecision):
                raise TypeError("Retry policy must return a RetryDecision or None")
            return revalidated(decision)
        return RetryDecision(retryable=isinstance(error, ConnectionError | TimeoutError))

    async def _fail_or_retain(
        self,
        session: Session,
        call: ModelCall | ToolCall,
        owner: str,
        error: Exception,
        *,
        reason: str,
        model_report: ModelResponse | None = None,
        context: str,
        mark_idle: bool = True,
    ) -> bool:
        try:
            await self._fail(
                session,
                call,
                owner,
                reason,
                model_report=model_report,
            )
            return False
        except ReceiptPendingError:
            await self._attempt_failed(call, owner, error, mark_idle=mark_idle)
            logger.warning(
                "%s failure retained alongside a pending receipt", context, exc_info=True
            )
            return True

    async def _attempt_failed(
        self,
        call: ModelCall | ToolCall,
        owner: str,
        error: Exception,
        *,
        decision: RetryDecision | None = None,
        mark_idle: bool = True,
    ) -> None:
        reason = (
            decision.reason
            if decision is not None and decision.reason is not None
            else str(error) or type(error).__name__
        )
        failure = CallAttemptFailedEvent(
            session_id=call.request.session_id,
            call_id=call.request.call_id,
            reason=reason,
        )
        events: tuple[Event, ...] = (failure,)
        if decision is not None and decision.retry_at is not None:
            events = (
                failure,
                CallRetryScheduledEvent(
                    session_id=call.request.session_id,
                    call_id=call.request.call_id,
                    causation_id=failure.event_id,
                    retry_at=decision.retry_at,
                ),
            )
        while True:
            session = await self._restore()
            try:
                await self._commit(session, events, owner)
                if mark_idle:
                    await self.store.mark_idle(session_id=session.session_id, owner=owner)
                return
            except SessionVersionConflictError:
                logger.debug("Revalidating observed attempt failure after concurrent admission")

    async def _before(
        self, session: Session, call: ModelCall | ToolCall, owner: str
    ) -> _BeforeOutcome | None:
        proposed: list[Event] = []
        working = session
        decision: Decision = Continue()
        override_model: ModelSettings | None = None
        override_arguments: dict[str, Json] | None = None
        try:
            for interceptor in self.composition.interceptors[f"{call.request.kind}_call"]:
                if "before" not in interceptor.phases:
                    continue
                current = working.calls[call.request.call_id]
                point = ExecutionPoint(
                    origin_id=interceptor.id,
                    origin_version=interceptor.version,
                    hook=f"{current.request.kind}_call",
                    phase="before",
                    point=interceptor.id,
                )
                baseline = working.history, deepcopy(point)
                decision = await interceptor.intercept(working, current.request.call_id, point)
                if not json_equal((working.history, point), baseline):
                    raise ValueError("Interceptor changed fixed execution input")
                if not isinstance(decision, Continue | Reject | Await):
                    raise TypeError("Interceptor returned an unsupported decision")
                if isinstance(decision, Continue):
                    if decision.report is not None:
                        raise ValueError("Before Interceptor cannot transform a report")
                    if decision.model is not None:
                        if not isinstance(current, ModelCall):
                            raise ValueError(
                                "Only Model Call before interceptors may override model settings"
                            )
                        override_model = decision.model
                    if decision.arguments is not None:
                        if not isinstance(current, ToolCall):
                            raise ValueError(
                                "Only Tool Call before interceptors may override tool arguments"
                            )
                        override_arguments = decision.arguments
                additions = list(decision.events)
                self._check_contributions(additions, current, point)
                if isinstance(decision, Await):
                    additions.extend(self._derived_additions(working, current, decision, point))
                working = working.accept(*additions)
                proposed.extend(additions)
                if isinstance(decision, Reject):
                    proposed.extend(
                        working.failure_results(current.request.call_id, decision.reason)
                    )
                    break
                if isinstance(decision, Await):
                    break
            session.accept(*proposed)
        except Exception as error:
            await self._fail(session, call, owner, str(error) or type(error).__name__)
            raise
        if proposed:
            session = await self._commit(session, tuple(proposed), owner)
        if not isinstance(decision, Continue):
            return None
        return _BeforeOutcome(
            session=session,
            model=override_model,
            arguments=override_arguments,
        )

    @staticmethod
    def _derived_additions(
        session: Session,
        call: ModelCall | ToolCall,
        decision: Await,
        point: ExecutionPoint | None = None,
    ) -> tuple[CallRequestEvent, ...]:
        if decision.events and (point is None or point.phase not in {"before", "after"}):
            raise ValueError("Execution derivation cannot impersonate an interceptor contribution")
        additions = []
        for request in decision.calls:
            origin = request.origin
            if (
                origin is None
                or (origin.call_id, origin.status)
                != (
                    call.request.call_id,
                    call.status,
                )
                or (point is not None and origin.point != point.point)
            ):
                raise ValueError("Derived request changed its bound processing coordinates")
            existing = session.calls.get(request.call_id)
            if existing is None:
                additions.append(request)
            elif existing.request != request:
                raise ValueError("Derived request changed its accepted work")
        return tuple(additions)

    async def _accept_await(
        self, session: Session, call: ModelCall | ToolCall, decision: Await, owner: str
    ) -> None:
        additions = self._derived_additions(session, call, decision)
        if additions:
            await self._commit(session, additions, owner)

    @staticmethod
    def _check_contributions(
        events: list[Event], call: ModelCall | ToolCall, point: ExecutionPoint
    ) -> None:
        for event in events:
            if type(event) is not ContributedEvent:
                raise ValueError(
                    "Interceptor may contribute descriptive Events, not lifecycle commands"
                )
            if (
                event.session_id != call.request.session_id
                or event.call_id != call.request.call_id
                or event.origin_id != point.origin_id
                or event.origin_version != point.origin_version
                or event.hook != point.hook
                or event.phase != point.phase
            ):
                raise ValueError("Interceptor contribution changed its bound origin")

    @staticmethod
    def _check_report_owner(report: Report, call: ModelCall | ToolCall) -> None:
        if (report.session_id, report.call_id) != (call.request.session_id, call.request.call_id):
            raise ValueError("Execution report belongs to another Call")
        if isinstance(report, ModelResponse) != isinstance(call, ModelCall):
            raise ValueError("Execution report has the wrong Call family")
        if isinstance(report, ToolResponse):
            start = call.start
            if start is None:
                raise ValueError("Tool report requires an accepted start")

    async def _fail(
        self,
        session: Session,
        call: ModelCall | ToolCall,
        owner: str,
        reason: str,
        *,
        model_report: ModelResponse | None = None,
    ) -> Session:
        while True:
            try:
                facts = session.failure_results(call.request.call_id, reason)
                if model_report is not None:
                    facts = tuple(
                        replace(
                            fact,
                            metadata=model_report.metadata,
                            stop_reason=model_report.stop_reason,
                        )
                        if isinstance(fact, ModelResultEvent)
                        and fact.call_id == call.request.call_id
                        else fact
                        for fact in facts
                    )
                current = session.call(call.request.call_id)
                if current.start is not None:
                    facts = (
                        CallAttemptFailedEvent(
                            session_id=session.session_id,
                            call_id=call.request.call_id,
                            reason=reason,
                        ),
                        *facts,
                    )
                return await self._commit(session, facts, owner)
            except SessionVersionConflictError:
                session = await self._restore()

    async def _tool(
        self,
        session: Session,
        call: ModelCall | ToolCall,
        owner: str,
        *,
        override_arguments: dict[str, Json] | None = None,
    ) -> bool:
        if not isinstance(call, ToolCall):
            raise ValueError("Tool execution requires a Tool Call")
        request = call.request
        tool = self.composition.tools.get(request.name)
        if tool is None or (
            session.config.tools is not None and request.name not in session.config.tools
        ):
            await self._fail(session, call, owner, f"Unavailable tool: {request.name}")
            raise LookupError(f"Unavailable tool: {request.name}")
        newly_started = call.start is None
        if newly_started:
            try:
                raw_arguments = (
                    override_arguments if override_arguments is not None else request.arguments
                )
                arguments = self._arguments(tool, raw_arguments)
                result_spec = (
                    await tool.prepare(arguments) if tool.prepare is not None else ToolResultSpec()
                )
                start = CallStartedEvent(
                    session_id=session.session_id,
                    call_id=request.call_id,
                    result_spec=result_spec,
                    arguments=override_arguments,
                )
                session.accept(start)
            except Exception as error:
                await self._fail(session, call, owner, str(error) or type(error).__name__)
                raise
            session = await self._commit(session, (start,), owner)
            call = session.calls[request.call_id]
        start = call.start
        if start is None or start.result_spec is None:
            raise ValueError("Missing accepted Tool execution start")
        result_spec = start.result_spec
        report = await self.store.read_response(
            session_id=session.session_id, call_id=request.call_id
        )
        execution = await self.tool_executions.read_tool_call(
            session_id=session.session_id, call_id=request.call_id
        )
        if report is None and execution is not None and execution.state == "completed":
            if execution.outcome is None:
                raise ValueError("Completed tool effect lacks a definitive report")
            deadline = result_spec.expires_at
            if (
                deadline is not None
                and execution.received_at is not None
                and execution.received_at >= deadline
            ):
                await self._fail(
                    session, call, owner, "Tool execution expired before its durable report"
                )
                return True
            report = ToolResponse(
                session_id=session.session_id,
                call_id=request.call_id,
                outcome=execution.outcome,
                result=execution.result,
                received_at=execution.received_at,
            )
        if report is not None:
            await self._stage(session, call, report, owner)
            return True
        deadline = result_spec.expires_at
        if deadline is not None and self.store.now() >= deadline:
            await self._fail(session, call, owner, "Tool execution expired")
            return True
        if tool.handler is None:
            return newly_started
        claim = await self.tool_executions.claim_tool_call(
            session_id=session.session_id, request=request, owner=owner
        )
        if claim.state != "claimed":
            if claim.state != "completed":
                raise ValueError("Execution claim has an invalid state")
            raise ReceiptPendingError("Known tool output superseded invocation")
        produced: ToolResponse | None = None
        invoked = False
        boundary_error: Exception | None = None

        async def consume() -> ToolResponse:
            nonlocal produced, invoked, boundary_error
            if boundary_error is not None:
                raise boundary_error
            if invoked:
                raise ValueError("A tool continuation cannot perform its effect twice")
            try:
                await self.store.begin_operation(
                    session_id=session.session_id,
                    owner=owner,
                    call_id=request.call_id,
                    expected_next_index=session.version,
                )
                current = await self.tool_executions.claim_tool_call(
                    session_id=session.session_id, request=request, owner=owner
                )
                if current.state == "completed":
                    raise ReceiptPendingError("Known tool output superseded invocation")
                if current.state != "claimed":
                    raise ValueError("Execution claim has an invalid state")
            except Exception as error:
                boundary_error = error
                raise
            invoked = True
            if tool.handler is None:
                raise TypeError("Local consumption requires a handler")

            async def perform() -> ToolResponse:
                assert tool.handler is not None
                effective_arguments = (
                    start.arguments if start.arguments is not None else request.arguments
                )
                typed_arguments = self._arguments(tool, effective_arguments)
                cancel_event = asyncio.Event()
                tool_context = ToolContext(
                    session_id=session.session_id,
                    call_id=request.call_id,
                    session_metadata=session.metadata,
                    session_config=session.config,
                    cancelled=cancel_event,
                    runtime=self._tool_runtime,
                    _emit=self._ephemeral_emit,
                )
                handler_task = asyncio.create_task(tool.handler(typed_arguments, tool_context))
                try:
                    value = await asyncio.shield(handler_task)
                except asyncio.CancelledError:
                    cancel_event.set()
                    if handler_task.done():
                        if handler_task.cancelled():
                            handler_task.result()
                        else:
                            error = handler_task.exception()
                            if error is not None:
                                logger.error(
                                    "Tool handler failed on cancellation boundary",
                                    exc_info=error,
                                )
                        raise
                    handler_task.cancel()
                    try:
                        await asyncio.wait_for(handler_task, timeout=2.0)
                    except (asyncio.CancelledError, TimeoutError):
                        pass
                    except Exception:
                        logger.exception("Tool handler cleanup failed after cancellation")
                    raise
                matches_schema(value, result_spec.result_schema)
                return ToolResponse(
                    session_id=session.session_id,
                    call_id=request.call_id,
                    result=value,
                )

            origin = request.origin
            source = session.calls.get(origin.call_id) if origin is not None else None
            model_tool_call_id = (
                origin.key
                if origin is not None
                and (origin.status, origin.point) == ("completed", "result")
                and isinstance(source, ModelCall)
                else None
            )
            response = await _observe_invocation(
                ToolInvocation(
                    request=request,
                    definition=tool.definition,
                    model_tool_call_id=model_tool_call_id,
                ),
                self.composition.observers["tool_call"],
                perform,
            )
            produced = deepcopy(response)
            return response

        try:
            outcome = await self._invoke_call(session, call, consume)
            if boundary_error is not None:
                raise boundary_error
            if isinstance(outcome, Await):
                if invoked:
                    raise ValueError("A consumer cannot suspend after invoking its effect")
                session.accept(*self._derived_additions(session, call, outcome))
            else:
                if not isinstance(outcome, ToolResponse):
                    raise TypeError("Tool consumers must return a ToolResponse or derived requests")
                outcome = revalidated(outcome)
                self._check_report_owner(outcome, call)
                if outcome.outcome == "unknown":
                    raise ValueError("Execution report is not definitive")
                if outcome.outcome == "succeeded":
                    matches_schema(outcome.result, result_spec.result_schema)
        except Exception as error:
            if boundary_error is not None:
                raise
            if produced is not None:
                await self.tool_executions.complete_tool_call(
                    session_id=session.session_id,
                    request=request,
                    owner=owner,
                    outcome=produced.outcome,
                    result=produced.result,
                )
            else:
                try:
                    retry_decision = self._classify_retry(session, call, error)
                except Exception as policy_error:
                    await self._fail_or_retain(
                        session,
                        call,
                        owner,
                        policy_error,
                        reason=str(policy_error) or type(policy_error).__name__,
                        context="Consumer",
                    )
                    raise policy_error from error
                if retry_decision.retryable:
                    await self._attempt_failed(call, owner, error, decision=retry_decision)
                else:
                    await self._fail_or_retain(
                        session,
                        call,
                        owner,
                        error,
                        reason=retry_decision.reason or str(error) or type(error).__name__,
                        context="Consumer",
                    )
            raise
        if isinstance(outcome, Await):
            await self._accept_await(session, call, outcome, owner)
        else:
            await self.tool_executions.complete_tool_call(
                session_id=session.session_id,
                request=request,
                owner=owner,
                outcome=outcome.outcome,
                result=outcome.result,
            )
            await self._stage(session, call, outcome, owner)
        return True

    @staticmethod
    def _arguments(tool: BoundTool, arguments: dict[str, Json]) -> object:
        matches_schema(arguments, tool.definition.input_schema)
        return typed_value(tool.arguments_type, arguments)

    async def _stage(
        self, session: Session, call: ModelCall | ToolCall, report: Report, owner: str
    ) -> None:
        staged = await self._receive(session, report, owner)
        session = await self._restore()
        call = session.call(call.request.call_id)
        await self._finalize(session, call, staged, owner)

    async def _receive(self, session: Session, report: Report, owner: str) -> StagedResult:
        return await self.store.stage_result(
            session_id=session.session_id,
            owner=owner,
            lease_seconds=self.lease_seconds,
            response=report,
        )

    def _validated_transformed_report(
        self, call: ModelCall | ToolCall, original: Report, proposed: Report
    ) -> Report:
        proposed = revalidated(proposed)
        self._check_report_owner(proposed, call)
        if isinstance(proposed, ModelResponse):
            if not proposed.definitive:
                raise ValueError("Transformed report is not definitive")
            return proposed
        if proposed.outcome == "unknown":
            raise ValueError("Transformed report is not definitive")
        if not isinstance(original, ToolResponse):
            raise ValueError("Execution report has the wrong Call family")
        if proposed.received_at is None:
            proposed = replace(proposed, received_at=original.received_at)
        elif proposed.received_at != original.received_at:
            raise ValueError("After Interceptor cannot change tool report receipt time")
        if proposed.outcome == "succeeded":
            if (
                not isinstance(call, ToolCall)
                or call.start is None
                or call.start.result_spec is None
            ):
                raise ValueError("Tool report requires an accepted start")
            matches_schema(proposed.result, call.start.result_spec.result_schema)
        return proposed

    async def _finalize(
        self, session: Session, call: ModelCall | ToolCall, staged: StagedResult, owner: str
    ) -> None:
        current_report = staged.response
        session.accept(current_report.final_result())
        events: list[Event] = []
        working = session
        decision: Decision = Continue()
        for interceptor in self.composition.interceptors[f"{call.request.kind}_call"]:
            if "after" not in interceptor.phases:
                continue
            point = ExecutionPoint(
                origin_id=interceptor.id,
                origin_version=interceptor.version,
                phase="after",
                hook=f"{call.request.kind}_call",
                point=f"after:{interceptor.id}",
            )
            supplied = deepcopy(current_report)
            baseline = working.history, deepcopy(point), deepcopy(supplied)
            decision = await interceptor.intercept(
                working, call.request.call_id, point, report=supplied
            )
            if not json_equal((working.history, point, supplied), baseline):
                raise ValueError("After Interceptor changed the received result or fixed input")
            if isinstance(decision, Reject):
                raise ValueError("After Interceptor cannot reject an already produced result")
            if not isinstance(decision, Continue | Await):
                raise TypeError("Interceptor returned an unsupported decision")
            additions = list(decision.events)
            self._check_contributions(additions, call, point)
            if isinstance(decision, Continue):
                if decision.model is not None or decision.arguments is not None:
                    raise ValueError("After Interceptor cannot override execution start parameters")
                working = working.accept(*additions)
                events.extend(additions)
                if decision.report is not None:
                    transformed = self._validated_transformed_report(
                        call, staged.response, decision.report
                    )
                    transform_event = CallReportTransformedEvent(
                        session_id=call.request.session_id,
                        call_id=call.request.call_id,
                        origin_id=point.origin_id,
                        origin_version=point.origin_version,
                        hook=point.hook,
                        report=transformed,
                    )
                    working.accept(transform_event)
                    events.append(transform_event)
                    current_report = transformed
            else:
                additions.extend(self._derived_additions(working, call, decision, point))
                working = working.accept(*additions)
                events.extend(additions)
                break
        if isinstance(decision, Await):
            await_events = tuple(
                event for event in events if not isinstance(event, CallReportTransformedEvent)
            )
            if await_events:
                await self._commit(session, await_events, owner)
            return
        final = current_report.final_result()
        await self._commit(session, (*events, final), owner, consume_result=staged.result_id)

    async def _commit(
        self,
        session: Session,
        events: tuple[Event, ...],
        owner: str,
        *,
        consume_result: str | None = None,
        consume_inputs: tuple[str, ...] = (),
    ) -> Session:
        prepared = session.accept(*events)
        try:
            await self.store.append(
                session_id=session.session_id,
                owner=owner,
                lease_seconds=self.lease_seconds,
                expected_next_index=len(session.history),
                events=events,
                consume_result=consume_result,
                consume_inputs=consume_inputs,
            )
        except RunLeaseLostError, ReceiptPendingError, SessionVersionConflictError:
            raise
        except Exception:
            snapshot = await self.store.read_snapshot(session_id=session.session_id)
            committed = tuple(entry.event for entry in snapshot.history)
            pending = {event.event_id for event in snapshot.pending_inputs}
            if (
                committed[session.version : prepared.version] != events
                or bool(pending.intersection(consume_inputs))
                or (consume_result is not None and consume_result in pending)
            ):
                raise
            logger.warning(
                "Commit acknowledgement failed; verified the complete durable transition",
                exc_info=True,
            )
        history = await self.store.read_history(session_id=session.session_id)
        for entry in history[session.version : prepared.version]:
            await self._observe(entry)
        if consume_inputs and self._on_inputs_consumed is not None:
            await self._on_inputs_consumed()
        return await self._restore()

    async def _observe(self, entry: HistoryEntry) -> None:
        await _observe_event(self.composition, entry, context=self.observation_context)
