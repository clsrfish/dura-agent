from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Sequence
from contextlib import suppress
from typing import Literal
from uuid import uuid4

from pydantic import JsonValue

from dura_agent.core._async import cancel_and_join
from dura_agent.core.approval import ApprovalResponse
from dura_agent.core.events import (
    ApprovalResolvedEvent,
    Event,
    EventId,
    OperationResolvedEvent,
    ReasoningEvent,
    SessionStartedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    UserMessageEvent,
)
from dura_agent.core.execution import (
    EventObserver,
    Interceptor,
    OperationContext,
    OperationHandler,
    RunContext,
    RunObserver,
    bind_interceptors,
)
from dura_agent.core.session import AgentSessionConfig, AgentSessionRecord
from dura_agent.core.session.models import (
    RunOutcome,
    RunState,
    SessionBinding,
    SessionId,
    SessionRunFailure,
    SessionRunResult,
    SessionRunSuccess,
)
from dura_agent.core.session.state import AgentSession
from dura_agent.core.storage import EnqueueResult, EventEnvelope, RunLeaseLostError, RuntimeStore
from dura_agent.core.tools.contracts import ToolDefinition
from dura_agent.runtime.loop import run_loop
from dura_agent.runtime.observation import observe

logger = logging.getLogger(__name__)


class AgentRuntime:
    def __init__(
        self,
        *,
        store: RuntimeStore,
        operation_handler: OperationHandler,
        model_tools: tuple[ToolDefinition, ...] = (),
        run_observers: Sequence[RunObserver] = (),
        default_session_config: AgentSessionConfig | None = None,
        default_session_metadata: dict[str, JsonValue] | None = None,
        session_binding: SessionBinding | None = None,
        run_lease_seconds: int = 3600,
        model_call_interceptors: Sequence[Interceptor] = (),
        tool_call_interceptors: Sequence[Interceptor] = (),
        event_observers: Sequence[EventObserver] = (),
        operation_timeout_seconds: float = 300,
    ) -> None:
        if run_lease_seconds < 1:
            raise ValueError("run_lease_seconds must be positive")
        if operation_timeout_seconds <= 0:
            raise ValueError("operation_timeout_seconds must be positive")
        self._model_call_interceptors = tuple(model_call_interceptors)
        self._tool_call_interceptors = tuple(tool_call_interceptors)
        interceptors = bind_interceptors(
            self._model_call_interceptors, self._tool_call_interceptors
        )
        self._event_observers = tuple(event_observers)
        self._operation_timeout_seconds = operation_timeout_seconds
        self._observation_timeout_seconds = min(operation_timeout_seconds, 5.0)
        self._store = store
        self._operation_handler = operation_handler
        self._run_observers = tuple(run_observers)
        self._default_session_config = default_session_config or AgentSessionConfig(
            max_operations_per_run=32
        )
        self._default_session_metadata = (
            dict(default_session_metadata) if default_session_metadata else {}
        )
        self._run_lease_seconds = run_lease_seconds
        tools = tuple(sorted(model_tools, key=lambda item: item.name))
        self._binding = (
            session_binding or SessionBinding(tools=tools, interceptors=interceptors)
        ).model_copy(deep=True)
        if self._binding.tools != tools or self._binding.interceptors != interceptors:
            raise ValueError("Session binding does not match configured tools or interceptors")
        if (
            self._binding.config is not None
            and self._binding.config != self._default_session_config
        ):
            raise ValueError("Session binding does not match configured defaults")

    @property
    def default_session_config(self) -> AgentSessionConfig:
        return self._default_session_config

    async def initialize(self) -> None:
        await self._store.initialize()

    async def create_session(
        self,
        *,
        session_id: SessionId,
        config: AgentSessionConfig | None = None,
        metadata: dict[str, JsonValue] | None = None,
    ) -> AgentSessionRecord:
        if (
            self._binding.config is not None
            and config is not None
            and config != self._default_session_config
        ):
            raise ValueError("profile-bound session configuration cannot be overridden")
        session_metadata = dict(self._default_session_metadata)
        if metadata:
            session_metadata.update(metadata)
        event = SessionStartedEvent(
            session_id=session_id,
            config=config or self._default_session_config,
            binding=self._binding,
            metadata=session_metadata,
        )
        envelope = await self._store.create_session(event=event)
        if envelope.event.event_id == event.event_id:
            await self._observe((envelope,))
        record = await self._store.read_session(session_id=session_id)
        if record is None:
            raise LookupError(f"created Session has no query record: {session_id}")
        return record

    async def submit_message(
        self,
        *,
        session_id: SessionId,
        content: str,
        event_id: EventId | None = None,
    ) -> EnqueueResult:
        await self._ensure_session(
            session_id=session_id,
        )
        event = (
            UserMessageEvent(session_id=session_id, content=content)
            if event_id is None
            else UserMessageEvent(
                session_id=session_id,
                event_id=event_id,
                content=content,
            )
        )
        event = event.model_copy(update={"correlation_id": event.event_id})
        return await self._store.enqueue(
            session_id=session_id,
            event=event,
        )

    async def submit_approval(
        self,
        *,
        session_id: SessionId,
        response: ApprovalResponse,
        event_id: EventId | None = None,
    ) -> EnqueueResult:
        """Accept an application-authenticated actor's reply; identity is not authentication."""
        record = await self._store.read_session(session_id=session_id)
        if record is None:
            raise LookupError(f"agent session does not exist: {session_id}")
        self._validate_session_binding(record)
        return await self._store.enqueue(
            session_id=session_id,
            event=ApprovalResolvedEvent(
                session_id=session_id,
                event_id=event_id or str(uuid4()),
                response=response,
            ),
        )

    async def submit_tool_result(
        self,
        *,
        session_id: SessionId,
        tool_call_id: str,
        request_id: str,
        actor_id: str,
        result: JsonValue,
        outcome: Literal["succeeded", "failed", "unknown"] = "succeeded",
        event_id: EventId | None = None,
    ) -> EnqueueResult:
        """Accept an authenticated executor's result for a pending tool dispatch."""
        record = await self._store.read_session(session_id=session_id)
        if record is None:
            raise LookupError(f"agent session does not exist: {session_id}")
        self._validate_session_binding(record)
        return await self._store.enqueue(
            session_id=session_id,
            event=ToolCallFinishedEvent(
                session_id=session_id,
                event_id=event_id or str(uuid4()),
                tool_call_id=tool_call_id,
                request_id=request_id,
                actor_id=actor_id,
                outcome=outcome,
                result=result,
            ),
        )

    async def run_ready(self, *, limit: int = 100) -> list[SessionRunResult]:
        """Process one bounded batch; an application worker calls this after startup or wakeup."""
        outcomes: list[SessionRunResult] = []
        for session_id in await self._store.ready_sessions(
            limit=limit,
            binding=self._binding,
            unhandled_tools=(
                self._operation_handler.unhandled_tools
                if self._operation_handler.consume_tool_call is not None
                else None
            ),
        ):
            try:
                record = await self._store.read_session(session_id=session_id)
                if record is None:
                    continue
                if not record.binding.matches(self._binding):
                    continue
                outcome = await self.run(session_id=session_id)
            except Exception as error:
                logger.exception("ready session failed: %s", session_id)
                outcomes.append(
                    SessionRunFailure(
                        session_id=session_id,
                        error_type=type(error).__name__,
                        error=str(error),
                    )
                )
            else:
                outcomes.append(SessionRunSuccess(session_id=session_id, outcome=outcome))
        return outcomes

    async def resolve_operation(
        self,
        *,
        session_id: SessionId,
        operation_id: str,
        actor_id: str,
        reason: str,
        outcome: Literal["succeeded", "failed"],
        result: JsonValue,
    ) -> None:
        """Record application-authorized reconciliation, never re-execute an uncertain tool."""
        if not actor_id.strip() or not reason.strip():
            raise ValueError("reconciliation requires an actor and reason")
        owner = str(uuid4())
        if not await self._acquire_run(session_id=session_id, owner=owner):
            raise RuntimeError("session is busy")
        primary_error: BaseException | None = None
        try:
            session = await self.restore(session_id=session_id)
            state = session.operations.get(operation_id)
            if state is None or not state.blocked:
                raise ValueError("operation is not blocked")
            failure = state.interception_failed or state.completed
            assert failure is not None
            if state.interception_failed is not None and outcome != "failed":
                raise ValueError("failed interception can only be reconciled as failed")
            resolved = OperationResolvedEvent(
                session_id=session_id,
                operation_id=operation_id,
                actor_id=actor_id,
                reason=reason,
                causation_id=failure.event_id,
                correlation_id=state.requested.correlation_id,
            )
            events: list[Event] = [resolved]
            if state.tool_result is not None and state.tool_result.outcome != "unknown":
                saved = state.tool_result
                if outcome != saved.outcome or json.dumps(
                    result, sort_keys=True, allow_nan=False
                ) != json.dumps(saved.result, sort_keys=True, allow_nan=False):
                    raise ValueError("reconciliation cannot replace a committed tool result")
            elif state.operation.kind == "tool":
                events.append(
                    ToolCallFinishedEvent(
                        session_id=session_id,
                        tool_call_id=operation_id,
                        outcome=outcome,
                        result=result,
                        operation_id=operation_id,
                        causation_id=resolved.event_id,
                        correlation_id=resolved.correlation_id,
                    )
                )
            else:
                if not isinstance(result, str):
                    raise ValueError("model reconciliation requires a text result")
                events.append(
                    ReasoningEvent(
                        session_id=session_id,
                        content=result,
                        operation_id=operation_id,
                        causation_id=resolved.event_id,
                        correlation_id=resolved.correlation_id,
                    )
                )
            session.validate_events(events)
            envelopes = await self._store.append(
                session_id=session_id,
                owner=owner,
                lease_seconds=self._run_lease_seconds,
                expected_next_index=session.next_event_index,
                events=events,
            )
            await self._observe(envelopes)
        except BaseException as error:
            primary_error = error
            raise
        finally:
            release = asyncio.create_task(
                self._store.release_run(session_id=session_id, owner=owner)
            )
            try:
                await asyncio.shield(release)
            except asyncio.CancelledError:
                try:
                    await _await_shielded(release)
                except Exception:
                    logger.exception("reconciliation lease cleanup failed during cancellation")
                if primary_error is None:
                    raise
            except Exception:
                if primary_error is None:
                    raise
                logger.exception("reconciliation lease cleanup failed; preserving primary error")

    async def run(
        self,
        *,
        session_id: SessionId,
    ) -> RunOutcome:
        run_id = str(uuid4())
        acquired = await self._acquire_run(
            session_id=session_id,
            owner=run_id,
        )
        if not acquired:
            session = await self.restore(session_id=session_id)
            return RunOutcome(
                run_id=run_id,
                state=RunState.BUSY,
                operations_completed=0,
                next_event_index=session.next_event_index,
            )

        lease_lost = asyncio.Event()
        heartbeat = asyncio.create_task(
            self._renew_lease(
                session_id=session_id,
                owner=run_id,
                lease_lost=lease_lost,
            )
        )

        async def cleanup() -> None:
            try:
                heartbeat.cancel()
                with suppress(asyncio.CancelledError):
                    await heartbeat
            finally:
                await self._store.release_run(
                    session_id=session_id,
                    owner=run_id,
                )

        async def run_terminal(context: RunContext) -> RunOutcome:
            outcome = await self._run_acquired(
                run_id=context.run_id,
                session_id=context.session_id,
                lease_lost=lease_lost,
            )
            if lease_lost.is_set():
                raise RunLeaseLostError(f"run lease lost for {session_id}")
            return outcome

        primary_error: BaseException | None = None
        try:
            context = RunContext(
                run_id=run_id,
                session_id=session_id,
                agent_name=self._binding.profile_name,
            )
            observation = asyncio.create_task(
                observe(
                    lambda: run_terminal(context),
                    context=context,
                    observers=self._run_observers,
                    timeout_seconds=self._observation_timeout_seconds,
                )
            )
            try:
                outcome = await asyncio.shield(observation)
            finally:
                await cancel_and_join(observation)
            if lease_lost.is_set():
                raise RunLeaseLostError(f"run lease lost for {session_id}")
            return outcome
        except BaseException as error:
            primary_error = error
            raise
        finally:
            cleanup_task = asyncio.create_task(cleanup())
            try:
                await asyncio.shield(cleanup_task)
            except asyncio.CancelledError:
                try:
                    await _await_shielded(cleanup_task)
                except Exception:
                    logger.exception(
                        "run lease cleanup failed while cancellation was pending for %s",
                        session_id,
                    )
                if primary_error is None:
                    raise
            except Exception:
                if primary_error is None:
                    raise
                logger.exception(
                    "run lease release failed for %s; preserving primary error",
                    session_id,
                )

    async def _acquire_run(
        self,
        *,
        session_id: SessionId,
        owner: str,
    ) -> bool:
        acquisition = asyncio.create_task(
            self._store.acquire_run(
                session_id=session_id,
                owner=owner,
                lease_seconds=self._run_lease_seconds,
            )
        )
        try:
            return await asyncio.shield(acquisition)
        except asyncio.CancelledError as cancellation:
            try:
                acquired = await _await_shielded(acquisition)
            except Exception as error:
                logger.exception(
                    "run lease acquisition failed while cancellation was pending for %s",
                    session_id,
                )
                raise cancellation from error
            if acquired:
                release = asyncio.create_task(
                    self._store.release_run(
                        session_id=session_id,
                        owner=owner,
                    )
                )
                try:
                    await _await_shielded(release)
                except Exception:
                    logger.exception(
                        "run lease compensation failed after cancellation for %s",
                        session_id,
                    )
            raise cancellation

    async def _run_acquired(
        self,
        *,
        run_id: str,
        session_id: SessionId,
        lease_lost: asyncio.Event,
    ) -> RunOutcome:
        session = await self.restore(session_id=session_id)
        promoted = None
        if session.active_operation is None and session.next_operation() is None:
            previous_index = session.next_event_index
            promoted = await self._store.promote_next(
                session_id=session_id,
                owner=run_id,
                lease_seconds=self._run_lease_seconds,
            )
            if promoted is not None:
                session = await self.restore(
                    session_id=session_id,
                )
                await self._observe(
                    tuple(
                        envelope
                        for envelope in session.history
                        if envelope.event_index >= previous_index
                    )
                )

        async def record(events: Sequence[Event]) -> None:
            if lease_lost.is_set():
                raise RunLeaseLostError(f"run lease lost for {session_id}")
            session.validate_events(events)
            envelopes = await self._store.append(
                session_id=session_id,
                owner=run_id,
                lease_seconds=self._run_lease_seconds,
                expected_next_index=session.next_event_index,
                events=events,
            )
            for envelope in envelopes:
                session.apply(envelope)
            await self._observe(envelopes)

        async def promote_response(request_id: str) -> bool:
            if lease_lost.is_set():
                raise RunLeaseLostError(f"run lease lost for {session_id}")
            reply = await self._store.promote_next(
                session_id=session_id,
                owner=run_id,
                lease_seconds=self._run_lease_seconds,
                request_id=request_id,
            )
            if reply is None:
                return False
            session.apply(reply)
            await self._observe((reply,))
            return True

        async def consume_tool_call(
            event: ToolCallDispatchedEvent,
            invocation: OperationContext,
        ) -> None:
            consumer = self._operation_handler.consume_tool_call
            if consumer is None:
                return
            result = await consumer(event, invocation)
            if result is not None:
                if lease_lost.is_set():
                    raise RunLeaseLostError(f"run lease lost for {session_id}")
                if (
                    result.tool_call_id != event.tool_call_id
                    or result.request_id != event.request.request_id
                    or result.session_id != event.session_id
                ):
                    raise ValueError("tool consumer returned a result for a different call")
                await self._store.enqueue(session_id=session_id, event=result)

        operations_completed = await run_loop(
            session,
            run=RunContext(
                run_id=run_id,
                session_id=session_id,
                agent_name=self._binding.profile_name,
                start_event_index=session.next_event_index,
            ),
            execute_operation=self._operation_handler,
            consume_tool_call=consume_tool_call,
            model_tools=self._binding.tools,
            record_events=record,
            promote_response=promote_response,
            model_call_interceptors=self._model_call_interceptors,
            tool_call_interceptors=self._tool_call_interceptors,
            lease_lost=lease_lost,
            operation_timeout_seconds=self._operation_timeout_seconds,
            max_operations=session.max_operations_per_run,
        )

        active = session.active_operation
        if active is not None and active.blocked:
            state = RunState.BLOCKED
        elif active is not None and active.waiting is not None:
            state = RunState.WAITING
        elif active is not None or session.next_operation() is not None:
            state = RunState.OPERATION_LIMIT
        elif promoted is None and operations_completed == 0:
            state = RunState.IDLE
        else:
            state = RunState.COMPLETED

        return RunOutcome(
            run_id=run_id,
            state=state,
            operations_completed=operations_completed,
            next_event_index=session.next_event_index,
        )

    async def _observe(self, envelopes: Sequence[EventEnvelope]) -> None:
        for envelope in envelopes:
            for observer in self._event_observers:
                try:
                    await _await_observation(
                        observer(envelope.model_copy(deep=True)),
                        self._observation_timeout_seconds,
                    )
                except Exception:
                    logger.exception("event observer failed for %s", envelope.event.event_id)

    async def _renew_lease(
        self,
        *,
        session_id: SessionId,
        owner: str,
        lease_lost: asyncio.Event,
    ) -> None:
        interval = max(0.1, self._run_lease_seconds / 3)
        while True:
            await asyncio.sleep(interval)
            try:
                renewed = await self._store.renew_run(
                    session_id=session_id,
                    owner=owner,
                    lease_seconds=self._run_lease_seconds,
                )
            except Exception:
                logger.exception("run lease heartbeat failed for %s", session_id)
                lease_lost.set()
                return
            if not renewed:
                lease_lost.set()
                return

    async def restore(
        self,
        *,
        session_id: SessionId,
    ) -> AgentSession:
        record = await self._store.read_session(
            session_id=session_id,
        )
        if record is None:
            raise LookupError(f"agent session does not exist: {session_id}")
        self._validate_session_binding(record)
        history = await self._store.read_history(
            session_id=session_id,
        )
        session = AgentSession.from_history(history)
        if (
            record.config != session.record.config
            or not record.binding.matches(session.record.binding)
            or record.metadata != session.record.metadata
        ):
            raise ValueError("Session record differs from its creation fact")
        self._validate_session_binding(session.record)
        return session

    async def _ensure_session(
        self,
        *,
        session_id: SessionId,
    ) -> None:
        existing = await self._store.read_session(
            session_id=session_id,
        )
        if existing is None:
            await self.create_session(
                session_id=session_id,
            )
            return
        self._validate_session_binding(existing)

    def _validate_session_binding(self, record: AgentSessionRecord) -> None:
        if not record.binding.matches(self._binding):
            raise ValueError("Session execution binding does not match this runtime")

    async def history(
        self,
        *,
        session_id: SessionId,
        index: int = 0,
    ) -> list[EventEnvelope]:
        return await self._store.read_history(
            session_id=session_id,
            index=index,
        )


async def _await_shielded[ResultT](task: asyncio.Task[ResultT]) -> ResultT:
    while True:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                return task.result()


async def _await_observation(callback: Awaitable[None], timeout_seconds: float) -> None:
    observation = asyncio.ensure_future(callback)
    try:
        done, _ = await asyncio.wait((observation,), timeout=timeout_seconds)
        if not done:
            raise TimeoutError("observer callback timed out")
        observation.result()
    finally:
        await cancel_and_join(observation)
