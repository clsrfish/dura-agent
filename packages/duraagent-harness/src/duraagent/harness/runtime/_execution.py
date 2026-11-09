"""Per-Session execution under host-supplied authority and capabilities."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import replace

from duraagent.harness.domain import (
    CallStartedEvent,
    ContributedEvent,
    ExternalInputEvent,
    ModelCall,
    ModelCallRequestEvent,
    ModelReportedEvent,
    ModelResultEvent,
    ResumeRequestedEvent,
    Session,
    ToolCall,
    ToolCallRequestEvent,
    ToolResponse,
    ToolResultEvent,
    TurnLimitReachedEvent,
    UserInputEvent,
)
from duraagent.harness.domain._validation import json_equal, matches_schema, revalidated
from duraagent.harness.domain.events import CallRequestEvent, Event
from duraagent.harness.domain.model_input import prepare_model_input
from duraagent.harness.domain.repositories import HistoryEntry
from duraagent.harness.domain.value_objects import ToolResultSpec
from duraagent.harness.extensions.api._composition import Composition
from duraagent.harness.extensions.api._contracts import BoundTool, Wrapper
from duraagent.harness.extensions.api._registry import typed_value

from ._contracts import (
    Await,
    CallContext,
    Continue,
    Decision,
    ModelResponse,
    Provider,
    ReceiptPendingError,
    Reject,
    Report,
    RunLeaseLostError,
    StagedResult,
)
from ._ports import RuntimeStore, ToolExecutions

logger = logging.getLogger(__name__)


def _same_context(left: object, right: object) -> bool:
    if isinstance(left, CallContext) and isinstance(right, CallContext):
        return (
            all(
                json_equal(getattr(left, field), getattr(right, field))
                for field in (
                    "session_id",
                    "request",
                    "start",
                    "model_input",
                    "result",
                    "events",
                    "origin_id",
                    "origin_version",
                    "phase",
                    "point",
                    "execution_id",
                )
            )
            and left.derived == right.derived
            and left._call == right._call
        )
    return left == right


async def _invoke(
    context: object,
    wrappers: tuple[Wrapper, ...] | list[Wrapper],
    terminal: Callable[[object], Awaitable[object]],
    *,
    points: tuple[str, ...] | list[str] = (),
) -> object:
    if isinstance(context, CallContext) and len(points) != len(wrappers):
        raise ValueError("Every Call wrapper requires a bound processing point")

    async def step(index: int, current: object) -> object:
        current = deepcopy(current)
        if isinstance(current, CallContext):
            point = points[index] if index < len(wrappers) else "execution"
            if current._call is None:
                raise ValueError("Call invocation requires its accepted Call")
            current = replace(current, point=point, derived=current._call.received(point))
        baseline = deepcopy(current)
        forwarded: list[object] = []
        if index == len(wrappers):
            result = await terminal(current)
        else:

            async def call_next(proposed: object) -> object:
                if not _same_context(proposed, baseline):
                    raise ValueError("Wrapper changed fixed invocation input")
                result = await step(index + 1, proposed)
                forwarded.append(result)
                return result

            result = await wrappers[index](current, call_next)
        if not _same_context(current, baseline):
            raise ValueError("Invocation changed fixed input")
        if (
            isinstance(result, Await)
            and not any(result is value for value in forwarded)
            and (
                not isinstance(current, CallContext)
                or any(
                    request.origin is None or request.origin.point != current.point
                    for request in result.calls
                )
            )
        ):
            raise ValueError("Execution derivation changed its bound processing point")
        return result

    return await step(0, deepcopy(context))


class SessionExecution:
    def __init__(
        self,
        *,
        store: RuntimeStore,
        tool_executions: ToolExecutions,
        provider: Provider,
        composition: Composition,
        restore: Callable[[], Awaitable[Session]],
        lease_seconds: float,
    ):
        self.store = store
        self.tool_executions = tool_executions
        self.provider = provider
        self.composition = composition
        self._restore = restore
        self.lease_seconds = lease_seconds

    async def run(self, session_id: str, owner: str) -> None:
        session = await self._restore()
        previous = await self.store.read_turn(session_id=session_id)
        if (
            previous is not None
            and not previous.exhausted
            and previous.operations == session.config.max_operations_per_run
            and previous.inflight_call_id is None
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
        if ordinary:
            session = await self._commit(session, ordinary, owner)
        while True:
            turn = await self.store.read_turn(session_id=session_id)
            if turn is None:
                raise ValueError("Missing durable processing turn")
            if (
                turn.operations == session.config.max_operations_per_run
                and not turn.inflight_call_id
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
            request = (
                session.calls[turn.inflight_call_id].request
                if turn.inflight_call_id
                else session.next_request()
            )
            if request is None:
                break
            if request.call_id not in session.calls:
                session = await self._commit(session, (request,), owner)
            call = session.calls[request.call_id]
            if call.waiting:
                break
            if turn.inflight_call_id is None and not await self._runnable(call):
                break
            await self.store.begin_operation(
                session_id=session_id, owner=owner, call_id=request.call_id
            )
            progressed = await self._advance(session, call, owner)
            await self.store.finish_operation(
                session_id=session_id, owner=owner, call_id=request.call_id
            )
            session = await self._restore()
            if not progressed:
                break
        await self.store.mark_idle(session_id=session_id, owner=owner)

    async def _runnable(self, call: ModelCall | ToolCall) -> bool:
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
            session_id=call.request.session_id, execution_id=start.execution_id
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
        if call.status == "before":
            prepared = await self._before(session, call, owner)
            if prepared is None:
                return True
            session = prepared
            call = session.calls[call.request.call_id]
        if isinstance(call, ModelCall):
            if call.start is None:
                session = await self._commit(
                    session,
                    (
                        CallStartedEvent(
                            session_id=session.session_id,
                            call_id=call.request.call_id,
                        ),
                    ),
                    owner,
                )
                call = session.calls[call.request.call_id]
            supplied = next(
                (
                    event.report
                    for event in await self.store.pending_inputs(session_id=session.session_id)
                    if isinstance(event, ModelReportedEvent)
                    and event.report.call_id == call.request.call_id
                ),
                None,
            )
            context = self._context(session, call)

            async def invoke(current: object) -> ModelResponse | Await:
                if not isinstance(current, CallContext):
                    raise TypeError("Model invocation requires a Call context")
                return await self.provider.complete(current)

            try:
                report = (
                    supplied
                    if supplied is not None
                    else await _invoke(
                        context,
                        self.composition.wrappers["model_call"],
                        invoke,
                        points=self.composition.wrapper_points["model_call"],
                    )
                )
                if isinstance(report, Await):
                    await self._accept_await(session, call, report, owner)
                    return True
                if not isinstance(report, ModelResponse):
                    raise TypeError("Provider must return a ModelResponse")
                report = revalidated(report)
                self._check_report_owner(report, call)
                if not report.definitive:
                    raise ValueError("Execution report is not definitive")
            except (ConnectionError, TimeoutError):
                raise
            except Exception as error:
                await self._fail(session, call, owner, str(error) or type(error).__name__)
                raise
            staged = await self.store.stage_result(
                session_id=session.session_id,
                owner=owner,
                lease_seconds=self.lease_seconds,
                response=report,
            )
            await self._finalize(session, call, staged, owner)
            return True
        try:
            return await self._tool(session, call, owner)
        except ReceiptPendingError:
            logger.debug("Concurrent receipt superseded the tool progression snapshot")
            return True

    def _context(
        self,
        session: Session,
        call: ModelCall | ToolCall,
        *,
        origin_id: str | None = None,
        origin_version: str | None = None,
        phase: str = "before",
        report: Report | None = None,
    ) -> CallContext:
        request = call.request
        return CallContext(
            session_id=session.session_id,
            request=request,
            derived=call.received(origin_id or "execution"),
            execution_id=call.execution_id,
            _call=call,
            point=origin_id or "execution",
            start=call.start,
            model_input=prepare_model_input(
                request, session, tuple(tool.definition for tool in self.composition.tools.values())
            )
            if isinstance(request, ModelCallRequestEvent)
            else None,
            result=deepcopy(report),
            origin_id=origin_id,
            origin_version=origin_version,
            phase=phase,
            events=tuple(
                event
                for event in session.contributed_events
                if event.call_id == request.call_id and event.origin_id == origin_id
            ),
        )

    async def _before(
        self, session: Session, call: ModelCall | ToolCall, owner: str
    ) -> Session | None:
        proposed: list[Event] = []
        working = session
        decision: Decision = Continue()
        try:
            for interceptor in self.composition.interceptors[f"{call.request.kind}_call"]:
                if "before" not in interceptor.phases:
                    continue
                current = working.calls[call.request.call_id]
                context = self._context(
                    working,
                    current,
                    origin_id=interceptor.id,
                    origin_version=interceptor.version,
                )
                baseline = deepcopy(context)
                decision = await interceptor.intercept(context)
                if not _same_context(context, baseline):
                    raise ValueError("Policy changed fixed execution input")
                if not isinstance(decision, Continue | Reject | Await):
                    raise TypeError("Policy returned an unsupported decision")
                additions = list(decision.events)
                self._check_contributions(additions, context, after=False)
                if isinstance(decision, Await):
                    additions.extend(self._derived_additions(working, current, decision, context))
                working = working.accept(*additions)
                proposed.extend(additions)
                if isinstance(decision, Reject):
                    proposed.extend(
                        self._failures(working, current.request.call_id, decision.reason)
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
        return session if isinstance(decision, Continue) else None

    @staticmethod
    def _derived_additions(
        session: Session,
        call: ModelCall | ToolCall,
        decision: Await,
        context: CallContext | None = None,
    ) -> tuple[CallRequestEvent, ...]:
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
                or (context is not None and origin.point != context.point)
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
        if decision.events:
            raise ValueError("Execution derivation cannot impersonate an interceptor contribution")
        additions = self._derived_additions(session, call, decision)
        if additions:
            await self._commit(session, additions, owner)

    @staticmethod
    def _check_contributions(events: list[Event], context: CallContext, *, after: bool) -> None:
        for event in events:
            if not isinstance(event, ContributedEvent) or (
                after and type(event) is not ContributedEvent
            ):
                raise ValueError("Policy may contribute descriptive Events, not lifecycle commands")
            if (
                event.session_id != context.session_id
                or event.call_id != context.request.call_id
                or event.origin_id != context.origin_id
                or event.origin_version != context.origin_version
                or event.hook != f"{context.request.kind}_call"
                or event.phase != context.phase
            ):
                raise ValueError("Policy contribution changed its bound origin")

    @staticmethod
    def _check_report_owner(report: Report, call: ModelCall | ToolCall) -> None:
        if (report.session_id, report.call_id) != (call.request.session_id, call.request.call_id):
            raise ValueError("Execution report belongs to another Call")
        if isinstance(report, ModelResponse) != isinstance(call, ModelCall):
            raise ValueError("Execution report has the wrong Call family")
        if isinstance(report, ToolResponse):
            start = call.start
            if start is None or report.execution_id != start.execution_id:
                raise ValueError("Execution report belongs to another execution")

    @staticmethod
    def _failures(session: Session, call_id: str, reason: str) -> tuple[Event, ...]:
        events: list[Event] = []

        def close(call: ModelCall | ToolCall, cause: str | None = None) -> None:
            request = call.request
            if isinstance(call, ModelCall):
                result = ModelResultEvent(
                    session_id=session.session_id,
                    call_id=request.call_id,
                    outcome="failed",
                    error=reason,
                    causation_id=cause,
                )
            elif isinstance(call, ToolCall):
                request = call.request
                result = ToolResultEvent(
                    session_id=session.session_id,
                    call_id=request.call_id,
                    model_call_id=request.model_call_id,
                    proposal_id=request.proposal_id,
                    outcome="failed",
                    result=reason,
                    causation_id=cause,
                )
            else:
                raise ValueError("Unknown Call family")
            events.append(result)
            for child in session.received_calls(request.call_id):
                if not child.finished and child.start is None:
                    close(child, result.event_id)

        close(session.calls[call_id])
        return tuple(events)

    async def _fail(
        self, session: Session, call: ModelCall | ToolCall, owner: str, reason: str
    ) -> Session:
        return await self._commit(
            session, self._failures(session, call.request.call_id, reason), owner
        )

    async def _tool(self, session: Session, call: ModelCall | ToolCall, owner: str) -> bool:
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
                arguments = self._arguments(tool, request)
                result_spec = (
                    await tool.prepare(arguments) if tool.prepare is not None else ToolResultSpec()
                )
                start = CallStartedEvent(
                    session_id=session.session_id,
                    call_id=request.call_id,
                    result_spec=result_spec,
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
            session_id=session.session_id, execution_id=start.execution_id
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
                execution_id=start.execution_id,
                outcome=execution.outcome,
                result=execution.result,
                received_at=execution.received_at,
            )
        if report is not None:
            await self._stage_tool(session, call, report, owner)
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
            return True
        produced: ToolResponse | None = None
        invoked = False

        async def consume(context: object) -> ToolResponse:
            nonlocal produced, invoked
            if invoked:
                raise ValueError("A tool continuation cannot perform its effect twice")
            invoked = True
            if not isinstance(context, CallContext) or tool.handler is None:
                raise TypeError("Local consumption requires a handler and Call context")
            value = await tool.handler(self._arguments(tool, request))
            matches_schema(value, result_spec.result_schema)
            produced = ToolResponse(
                session_id=session.session_id,
                call_id=request.call_id,
                execution_id=start.execution_id,
                result=value,
            )
            return produced

        try:
            outcome = await _invoke(
                self._context(session, call),
                self.composition.wrappers["tool_call"],
                consume,
                points=self.composition.wrapper_points["tool_call"],
            )
            if isinstance(outcome, Await):
                if invoked:
                    raise ValueError("A consumer cannot suspend after invoking its effect")
                self._derived_additions(session, call, outcome)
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
            if produced is not None:
                await self.tool_executions.complete_tool_call(
                    session_id=session.session_id,
                    request=request,
                    owner=owner,
                    outcome=produced.outcome,
                    result=produced.result,
                )
            elif isinstance(error, ConnectionError | TimeoutError):
                raise
            elif invoked:
                try:
                    await self._fail(session, call, owner, str(error) or type(error).__name__)
                except ReceiptPendingError:
                    logger.warning(
                        "Consumer failure retained alongside a pending receipt", exc_info=True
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
            await self._stage_tool(session, call, outcome, owner)
        return True

    @staticmethod
    def _arguments(tool: BoundTool, request: ToolCallRequestEvent) -> object:
        matches_schema(request.arguments, tool.definition.input_schema)
        return typed_value(tool.arguments_type, request.arguments)

    async def _stage_tool(
        self, session: Session, call: ModelCall | ToolCall, report: ToolResponse, owner: str
    ) -> None:
        staged = await self.store.stage_result(
            session_id=session.session_id,
            owner=owner,
            lease_seconds=self.lease_seconds,
            response=report,
        )
        await self._finalize(session, call, staged, owner)

    async def _finalize(
        self, session: Session, call: ModelCall | ToolCall, staged: StagedResult, owner: str
    ) -> None:
        report = staged.response
        if (isinstance(report, ModelResponse) and not report.definitive) or (
            isinstance(report, ToolResponse) and report.outcome == "unknown"
        ):
            raise ValueError("Execution report is not definitive")
        final = (
            report.final_result()
            if isinstance(report, ModelResponse)
            else session.accept_tool_response(report).calls[report.call_id].result
        )
        if final is None:
            raise ValueError("Definitive report did not produce a result")
        contributions: list[Event] = []
        for interceptor in self.composition.interceptors[f"{call.request.kind}_call"]:
            if "after" not in interceptor.phases:
                continue
            working = session.accept(*contributions)
            context = self._context(
                working,
                call,
                origin_id=interceptor.id,
                origin_version=interceptor.version,
                phase="after",
                report=report,
            )
            baseline = deepcopy(context)
            decision = await interceptor.intercept(context)
            if not _same_context(context, baseline):
                raise ValueError("After Policy changed the received result or fixed input")
            if not isinstance(decision, Continue):
                raise ValueError("After Policy may only contribute descriptive Events")
            self._check_contributions(list(decision.events), context, after=True)
            contributions.extend(decision.events)
        session.accept(*contributions, final)
        await self._commit(session, (*contributions, final), owner, consume_result=staged.result_id)

    async def _commit(
        self,
        session: Session,
        events: tuple[Event, ...],
        owner: str,
        *,
        consume_result: str | None = None,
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
            )
        except (RunLeaseLostError, ReceiptPendingError):
            raise
        except Exception:
            history = await self.store.read_history(session_id=session.session_id)
            if tuple(entry.event for entry in history) != prepared.history:
                raise
            logger.warning(
                "Commit acknowledgement failed; verified the complete durable transition",
                exc_info=True,
            )
        history = await self.store.read_history(session_id=session.session_id)
        for entry in history[len(session.history) :]:
            await self._observe(entry)
        return prepared

    async def _observe(self, entry: HistoryEntry) -> None:
        async def observed(context: object) -> None:
            return None

        # Observers cannot veto a commit, and their detached copies are deliberately disposable.
        async def publish(index: int, envelope: object) -> object:
            wrappers = self.composition.wrappers["event_commit"]
            if index == len(wrappers):
                return await observed(envelope)

            async def next_observer(current: object) -> object:
                return await publish(index + 1, current)

            return await wrappers[index](envelope, next_observer)

        try:
            await publish(0, deepcopy(entry))
        except Exception:
            logger.exception("Post-commit observer failed")
