from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from copy import deepcopy

from duraagent.harness.domain import (
    Call,
    ContributedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    OutcomeConfirmation,
    OutcomeUnresolvedEvent,
    PrerequisitesRequiredEvent,
    Profile,
    Session,
    SessionChoices,
    SessionCreatedEvent,
    ToolAssignmentEvent,
    ToolCallRequestEvent,
    ToolReceipt,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.domain._validation import Json, json_equal, matches_schema, revalidated
from duraagent.harness.domain.events import Event, new_id
from duraagent.harness.domain.model_input import prepare_model_input
from duraagent.harness.domain.repositories import HistoryEntry
from duraagent.harness.domain.value_objects import AssignmentTerms
from duraagent.harness.extensions.api import Extension, ExtensionRegistry, ExtensionSpec
from duraagent.harness.extensions.api._composition import Composition
from duraagent.harness.extensions.api._contracts import BoundTool, Wrapper
from duraagent.harness.extensions.api._registry import typed_value

from ._contracts import (
    Admission,
    CallContext,
    ConfirmationRejectedError,
    Continue,
    Decision,
    ModelResponse,
    Provider,
    QuestionNotOpenError,
    ReceiptPendingError,
    Reject,
    Report,
    RunContext,
    RunLeaseLostError,
    SessionAlreadyExistsError,
    SessionBindingError,
    SessionNotFoundError,
    StagedResult,
    Wait,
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
                    "assignment",
                    "model_input",
                    "result",
                    "events",
                    "origin_id",
                    "origin_version",
                    "phase",
                )
            )
            and left.children == right.children
            and left.parent == right.parent
        )
    return left == right


async def _invoke(
    context: object,
    wrappers: tuple[Wrapper, ...] | list[Wrapper],
    terminal: Callable[[object], Awaitable[object]],
) -> object:
    baseline = deepcopy(context)

    async def step(index: int, current: object) -> object:
        if not _same_context(current, baseline):
            raise ValueError("Wrapper changed fixed invocation input")
        if index == len(wrappers):
            result = await terminal(current)
        else:

            async def call_next(proposed: object) -> object:
                return await step(index + 1, proposed)

            result = await wrappers[index](current, call_next)
        if not _same_context(current, baseline):
            raise ValueError("Invocation changed fixed input")
        return result

    return await step(0, deepcopy(context))


class Runtime:
    def __init__(
        self,
        *,
        store: RuntimeStore,
        tool_executions: ToolExecutions,
        provider: Provider,
        extensions: tuple[Extension, ...] = (),
        default_session_config: SessionChoices | None = None,
    ):
        self.store = store
        self.tool_executions = tool_executions
        self.provider = provider
        self.composition = Composition(extensions)
        self.defaults = self._validated_config(
            SessionChoices() if default_session_config is None else default_session_config
        )
        self.lease_seconds = 60.0

    def _validated_config(self, config: SessionChoices) -> SessionChoices:
        config = revalidated(config)
        if config.tools is not None and not set(config.tools) <= self.composition.tools.keys():
            raise ValueError("Selected tools are not available in the execution capabilities")
        return config

    async def initialize(self) -> None:
        await self.store.initialize()

    async def create_session(
        self,
        *,
        session_id: str,
        metadata: dict[str, Json] | None = None,
        config: SessionChoices | None = None,
        exist_ok: bool = True,
    ) -> Session:
        created = await self.store.create_session(
            event=SessionCreatedEvent(
                session_id=session_id,
                config=self.defaults if config is None else self._validated_config(config),
                binding=self.composition.binding,
                metadata={} if metadata is None else metadata,
            )
        )
        if type(created) is not bool:
            raise TypeError("Session creation must report whether it created the Session")
        if not created and not exist_ok:
            raise SessionAlreadyExistsError(f"Session already exists: {session_id}")
        return await self.restore(session_id=session_id)

    async def inspect(self, *, session_id: str) -> Session:
        history = await self.store.read_history(session_id=session_id)
        if not history:
            raise SessionNotFoundError(f"Unknown Session: {session_id}")
        return Session.replay(entry.event for entry in history)

    async def inspect_state(self, *, session_id: str) -> tuple[Session, tuple[Event, ...]]:
        """Inspect accepted and pending state together, without an execution binding check."""
        snapshot = await self.store.read_snapshot(session_id=session_id)
        if not snapshot.history:
            raise SessionNotFoundError(f"Unknown Session: {session_id}")
        return Session.replay(entry.event for entry in snapshot.history), snapshot.pending_inputs

    async def restore(self, *, session_id: str) -> Session:
        session = await self.inspect(session_id=session_id)
        if not session.binding.matches(self.composition.binding):
            raise SessionBindingError(
                "Current execution capabilities do not match the Session binding"
            )
        return session

    async def submit_message(
        self,
        *,
        session_id: str,
        content: str,
        event_id: str | None = None,
    ) -> Admission:
        await self.create_session(session_id=session_id)
        return await self.store.enqueue(
            session_id=session_id,
            item=UserInputEvent(
                session_id=session_id,
                content=content,
                event_id=new_id() if event_id is None else event_id,
            ),
        )

    async def submit_event(self, event: Event) -> Admission:
        await self.restore(session_id=event.session_id)
        return await self.store.enqueue(session_id=event.session_id, item=event)

    async def answer_question(self, *, session_id: str, question_id: str, value: Json) -> Admission:
        session = await self.restore(session_id=session_id)
        question = next(
            (item for item in session.open_questions if item.event_id == question_id), None
        )
        if question is None:
            raise QuestionNotOpenError(f"QuestionEvent is not open: {question_id}")
        return await self.submit_event(question.answer(question.answer_kind, value))

    async def submit_tool_result(
        self,
        *,
        session_id: str,
        call_id: str,
        assignment_id: str,
        result: Json,
        outcome: str = "succeeded",
    ) -> Admission:
        await self.restore(session_id=session_id)
        return await self.store.enqueue(
            session_id=session_id,
            item=ToolReceipt(
                session_id=session_id,
                call_id=call_id,
                assignment_id=assignment_id,
                result=result,
                outcome=outcome,
            ),
        )

    async def run(self, *, session_id: str) -> None:
        await self.restore(session_id=session_id)
        owner = new_id()
        if not await self.store.acquire_run(
            session_id=session_id, owner=owner, lease_seconds=self.lease_seconds
        ):
            return
        try:

            async def execute(context: object) -> None:
                await self._run(session_id, owner)

            await _invoke(
                RunContext(session_id=session_id),
                self.composition.wrappers["run"],
                execute,
            )
        finally:
            await self.store.release_run(session_id=session_id, owner=owner)

    async def _run(self, session_id: str, owner: str) -> None:
        session = await self.restore(session_id=session_id)
        inputs = await self.store.pending_inputs(session_id=session_id)
        if inputs:
            session = await self._commit(session, inputs, owner)
        for _ in range(session.config.max_operations_per_run):
            request = session.next_request()
            if request is None:
                break
            if request.call_id not in session.calls:
                session = await self._commit(session, (request,), owner)
            call = session.calls[request.call_id]
            if call.blocked or call.dependency_wait is not None:
                break
            progressed = await self._advance(session, call, owner)
            session = await self.restore(session_id=session_id)
            if not progressed:
                break

    async def _advance(self, session: Session, call: Call, owner: str) -> bool:
        staged = await self.store.staged_result(
            session_id=session.session_id,
            call_id=call.request.call_id,
            owner=owner,
            lease_seconds=self.lease_seconds,
        )
        if staged is not None:
            await self._finalize(session, call, staged, owner)
            return True
        if call.assignment is None:
            prepared = await self._before(session, call, owner)
            if prepared is None:
                return True
            session = prepared
            call = session.calls[call.request.call_id]
        if isinstance(call.request, ModelCallRequestEvent):
            context = self._context(session, call)

            async def invoke(current: object) -> ModelResponse:
                if not isinstance(current, CallContext):
                    raise TypeError("Model invocation requires a Call context")
                return await self.provider.complete(current)

            try:
                report = await _invoke(context, self.composition.wrappers["model_call"], invoke)
                if not isinstance(report, ModelResponse):
                    raise TypeError("Provider must return a ModelResponse")
                report = revalidated(report)
                self._check_report_owner(report, call)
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
        call: Call,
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
            parent=call.parent,
            children=call.children,
            assignment=call.assignment,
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

    async def _before(self, session: Session, call: Call, owner: str) -> Session | None:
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
                if not isinstance(decision, Continue | Reject | Wait):
                    raise TypeError("Policy returned an unsupported decision")
                additions = list(decision.events)
                self._check_contributions(additions, context, after=False)
                if isinstance(decision, Continue | Wait):
                    additions.extend(
                        current.request_child(
                            child.request, key=child.key, origin_id=interceptor.id
                        )
                        for child in decision.children
                    )
                working = working.accept(*additions)
                proposed.extend(additions)
                if isinstance(decision, Reject):
                    proposed.extend(
                        self._failures(working, current.request.call_id, decision.reason)
                    )
                    break
                if isinstance(decision, Wait):
                    wait = PrerequisitesRequiredEvent(
                        session_id=session.session_id,
                        call_id=current.request.call_id,
                        origin_id=interceptor.id,
                        dependencies=decision.dependencies,
                    )
                    working.accept(wait)
                    proposed.append(wait)
                    break
            else:
                pending = tuple(
                    child.request.event_id
                    for child in working.calls[call.request.call_id].children
                    if not child.finished
                )
                if pending:
                    decision = Wait(dependencies=pending)
                    proposed.append(
                        PrerequisitesRequiredEvent(
                            session_id=session.session_id,
                            call_id=call.request.call_id,
                            dependencies=pending,
                        )
                    )
            session.accept(*proposed)
        except Exception as error:
            await self._fail(session, call, owner, str(error) or type(error).__name__)
            raise
        if proposed:
            session = await self._commit(session, tuple(proposed), owner)
        return session if isinstance(decision, Continue) else None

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
    def _check_report_owner(report: Report, call: Call) -> None:
        if (report.session_id, report.call_id) != (call.request.session_id, call.request.call_id):
            raise ValueError("Execution report belongs to another Call")
        if isinstance(report, ToolReceipt):
            assignment = call.assignment
            if assignment is None or report.assignment_id != assignment.event_id:
                raise ValueError("Execution report belongs to another assignment")

    def _failures(self, session: Session, call_id: str, reason: str) -> tuple[Event, ...]:
        events: list[Event] = []

        def close(call: Call, cause: str | None = None) -> None:
            request = call.request
            if isinstance(request, ModelCallRequestEvent):
                result = ModelResultEvent(
                    session_id=session.session_id,
                    call_id=request.call_id,
                    outcome="failed",
                    error=reason,
                    causation_id=cause,
                )
            elif isinstance(request, ToolCallRequestEvent):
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
            for child in call.children:
                if not child.finished:
                    close(child, result.event_id)

        close(session.calls[call_id])
        return tuple(events)

    async def _fail(self, session: Session, call: Call, owner: str, reason: str) -> Session:
        return await self._commit(
            session, self._failures(session, call.request.call_id, reason), owner
        )

    async def _tool(self, session: Session, call: Call, owner: str) -> bool:
        request = call.request
        if not isinstance(request, ToolCallRequestEvent):
            raise ValueError("Tool execution requires a Tool Call")
        tool = self.composition.tools.get(request.name)
        if tool is None or (
            session.config.tools is not None and request.name not in session.config.tools
        ):
            await self._fail(session, call, owner, f"Unavailable tool: {request.name}")
            raise LookupError(f"Unavailable tool: {request.name}")
        if call.assignment is None:
            try:
                arguments = self._arguments(tool, request)
                terms = (
                    await tool.prepare(arguments)
                    if tool.prepare is not None
                    else AssignmentTerms(arguments=request.arguments)
                )
                assignment = ToolAssignmentEvent(
                    session_id=session.session_id,
                    call_id=request.call_id,
                    tool_name=request.name,
                    tool_version=tool.definition.version,
                    terms=terms,
                )
                session.accept(assignment)
            except Exception as error:
                await self._fail(session, call, owner, str(error) or type(error).__name__)
                raise
            session = await self._commit(session, (assignment,), owner)
            call = session.calls[request.call_id]
        assignment = call.assignment
        if assignment is None:
            raise ValueError("Missing accepted assignment")
        report = await self.store.read_response(
            session_id=session.session_id, assignment_id=assignment.event_id
        )
        execution = await self.tool_executions.read_tool_call(
            session_id=session.session_id, call_id=request.call_id
        )
        if report is None and execution is not None and execution.state == "completed":
            if execution.outcome is None:
                raise ValueError("Completed tool effect lacks a definitive report")
            deadline = assignment.terms.expires_at
            if (
                deadline is not None
                and execution.received_at is not None
                and execution.received_at >= deadline
            ):
                await self._fail(
                    session, call, owner, "Assignment expired before its durable report"
                )
                return True
            report = ToolReceipt(
                session_id=session.session_id,
                call_id=request.call_id,
                assignment_id=assignment.event_id,
                outcome=execution.outcome,
                result=execution.result,
                received_at=execution.received_at,
            )
        if report is not None:
            await self._stage_tool(session, call, report, owner)
            return True
        deadline = assignment.terms.expires_at
        if deadline is not None and self.store.now() >= deadline:
            if execution is not None and execution.state == "claimed":
                await self._unresolved(
                    session, call, owner, "Uncertain effect at assignment expiry"
                )
            else:
                await self._fail(session, call, owner, "Assignment expired")
            return True
        if tool.handler is None:
            return False
        claim = await self.tool_executions.claim_tool_call(
            session_id=session.session_id, request=request, owner=owner
        )
        if claim.state != "claimed":
            await self._unresolved(session, call, owner, "Interrupted tool effect without a result")
            return True
        produced: ToolReceipt | None = None
        invoked = False

        async def consume(context: object) -> ToolReceipt:
            nonlocal produced, invoked
            if invoked:
                raise ValueError("A tool continuation cannot perform its effect twice")
            invoked = True
            if not isinstance(context, CallContext) or tool.handler is None:
                raise TypeError("Local consumption requires a handler and Call context")
            value = await tool.handler(self._arguments(tool, request))
            produced = ToolReceipt(
                session_id=session.session_id,
                call_id=request.call_id,
                assignment_id=assignment.event_id,
                result=value,
            )
            return produced

        try:
            outcome = await _invoke(
                self._context(session, call), self.composition.wrappers["tool_call"], consume
            )
            if isinstance(outcome, Wait):
                if invoked:
                    raise ValueError("A consumer cannot suspend after invoking its effect")
                children = tuple(
                    call.request_child(child.request, key=child.key) for child in outcome.children
                )
                wait = PrerequisitesRequiredEvent(
                    session_id=session.session_id,
                    call_id=request.call_id,
                    dependencies=outcome.dependencies,
                )
                proposed = (*outcome.events, *children, wait)
                session.accept(*proposed)
            else:
                if not isinstance(outcome, ToolReceipt):
                    raise TypeError("Tool consumers must return a receipt or child wait")
                outcome = revalidated(outcome)
                self._check_report_owner(outcome, call)
                if outcome.outcome == "succeeded":
                    matches_schema(outcome.result, assignment.terms.result_schema)
        except Exception as error:
            if produced is not None:
                await self.tool_executions.complete_tool_call(
                    session_id=session.session_id,
                    request=request,
                    owner=owner,
                    outcome=produced.outcome,
                    result=produced.result,
                )
            try:
                await self._unresolved(session, call, owner, str(error) or type(error).__name__)
            except ReceiptPendingError:
                logger.warning(
                    "Consumer failure retained alongside a pending receipt", exc_info=True
                )
            raise
        if isinstance(outcome, Wait):
            await self._commit(session, proposed, owner)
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
        self, session: Session, call: Call, report: ToolReceipt, owner: str
    ) -> None:
        staged = await self.store.stage_result(
            session_id=session.session_id,
            owner=owner,
            lease_seconds=self.lease_seconds,
            response=report,
        )
        await self._finalize(session, call, staged, owner)

    async def _unresolved(
        self,
        session: Session,
        call: Call,
        owner: str,
        reason: str,
        evidence: ModelResultEvent | ToolResultEvent | None = None,
    ) -> None:
        await self._commit(
            session,
            (
                OutcomeUnresolvedEvent(
                    session_id=session.session_id,
                    call_id=call.request.call_id,
                    reason=reason,
                    evidence=evidence,
                ),
            ),
            owner,
        )

    async def _finalize(
        self, session: Session, call: Call, staged: StagedResult, owner: str
    ) -> None:
        report = staged.response
        if (isinstance(report, ModelResponse) and not report.definitive) or (
            isinstance(report, ToolReceipt) and report.outcome == "unknown"
        ):
            await self._unresolved(session, call, owner, "Execution report is not definitive")
            return
        final = (
            report.final_result()
            if isinstance(report, ModelResponse)
            else session.accept_receipt(report).calls[report.call_id].tool_result
        )
        if final is None:
            raise ValueError("Definitive report did not produce a result")
        contributions: list[Event] = []
        try:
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
                if not isinstance(decision, Continue) or decision.children:
                    raise ValueError("After Policy may only contribute descriptive Events")
                self._check_contributions(list(decision.events), context, after=True)
                contributions.extend(decision.events)
            session.accept(*contributions, final)
        except Exception as error:
            await self._unresolved(
                session, call, owner, str(error) or type(error).__name__, evidence=final
            )
            raise
        await self._commit(session, (*contributions, final), owner, consume_result=staged.result_id)

    async def confirm_outcome(
        self,
        *,
        session_id: str,
        call_id: str,
        outcome: str,
        result: Json,
    ) -> None:
        owner = new_id()
        if not await self.store.acquire_run(
            session_id=session_id, owner=owner, lease_seconds=self.lease_seconds
        ):
            raise RunLeaseLostError("Another execution owns this Session")
        try:
            session = await self.restore(session_id=session_id)
            staged = await self.store.staged_result(
                session_id=session_id,
                call_id=call_id,
                owner=owner,
                lease_seconds=self.lease_seconds,
            )
            if staged is not None:
                report = staged.response
                if isinstance(report, ModelResponse) and report.definitive:
                    known = report.content if report.outcome == "succeeded" else report.error
                    if outcome != report.outcome or not json_equal(result, known):
                        raise ConfirmationRejectedError(
                            "Confirmation contradicts the staged model response"
                        )
                if (
                    isinstance(report, ToolReceipt)
                    and report.outcome != "unknown"
                    and (outcome != report.outcome or not json_equal(result, report.result))
                ):
                    raise ConfirmationRejectedError(
                        "Confirmation contradicts the accepted Tool receipt"
                    )
            execution = await self.tool_executions.read_tool_call(
                session_id=session_id, call_id=call_id
            )
            if (
                execution is not None
                and execution.state == "completed"
                and (execution.outcome != "unknown")
                and (outcome != execution.outcome or not json_equal(result, execution.result))
            ):
                raise ConfirmationRejectedError("Confirmation contradicts the recorded tool effect")
            confirmation = OutcomeConfirmation(
                session_id=session_id,
                call_id=call_id,
                outcome=outcome,
                result=result,
            )
            try:
                confirmed = session.confirm(confirmation)
            except ValueError as error:
                raise ConfirmationRejectedError(str(error)) from error
            await self._commit(
                session,
                (confirmed.history[-1],),
                owner,
                consume_result=staged.result_id if staged is not None else None,
            )
        finally:
            await self.store.release_run(session_id=session_id, owner=owner)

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


def create_runtime(
    *,
    store: RuntimeStore,
    tool_executions: ToolExecutions,
    provider: Provider,
    extensions: tuple[Extension, ...] = (),
    default_session_config: SessionChoices | None = None,
) -> Runtime:
    return Runtime(
        store=store,
        tool_executions=tool_executions,
        provider=provider,
        extensions=extensions,
        default_session_config=default_session_config,
    )


def create_runtime_for_profile(
    *,
    store: RuntimeStore,
    tool_executions: ToolExecutions,
    provider: Provider,
    profile: Profile,
    extension_specs: tuple[ExtensionSpec, ...] = (),
    extension_registry: ExtensionRegistry | None = None,
) -> Runtime:
    profile = revalidated(profile)
    if extension_specs and extension_registry is None:
        raise ValueError("Extension declarations require an explicit registry")
    extensions = (
        extension_registry.resolve_all(extension_specs) if extension_registry is not None else ()
    )
    runtime = create_runtime(
        store=store,
        tool_executions=tool_executions,
        provider=provider,
        extensions=extensions,
        default_session_config=SessionChoices(
            system_prompt=profile.system_prompt, model=profile.model, tools=profile.tools
        ),
    )
    return runtime
