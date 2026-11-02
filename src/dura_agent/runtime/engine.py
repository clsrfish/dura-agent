from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Sequence
from contextlib import suppress
from copy import deepcopy
from typing import Literal
from uuid import uuid4

from pydantic import JsonValue

from dura_agent.core.execution import Interceptor, Wait
from dura_agent.core.session import AgentSessionConfig
from dura_agent.core.session.agent_session import AgentSession
from dura_agent.core.session.events import (
    CallResultEvent,
    Event,
    EventId,
    ExtensionEvent,
    ModelCallFinishedEvent,
    SessionStartedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    UserMessageEvent,
)
from dura_agent.core.session.models import SessionBinding, SessionId
from dura_agent.core.tools.contracts import ToolDefinition
from dura_agent.runtime._async import cancel_and_join
from dura_agent.runtime.contracts import (
    CallContext,
    OperationHandler,
    RunContext,
    bind_interceptors,
)
from dura_agent.runtime.loop import failed_call_events, run_loop
from dura_agent.runtime.pipeline import PipelineWrapper, compose_pipeline
from dura_agent.runtime.storage import EnqueueResult, EventEnvelope, RunLeaseLostError, RuntimeStore

logger = logging.getLogger(__name__)


class AgentRuntime:
    def __init__(
        self,
        *,
        store: RuntimeStore,
        operation_handler: OperationHandler,
        model_tools: tuple[ToolDefinition, ...] = (),
        run_wrappers: Sequence[PipelineWrapper[RunContext, None]] = (),
        default_session_config: AgentSessionConfig | None = None,
        default_session_metadata: dict[str, JsonValue] | None = None,
        session_binding: SessionBinding | None = None,
        run_lease_seconds: int = 3600,
        model_call_interceptors: Sequence[Interceptor] = (),
        tool_call_interceptors: Sequence[Interceptor] = (),
        event_wrappers: Sequence[PipelineWrapper[EventEnvelope, None]] = (),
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
        self._event_pipeline = compose_pipeline(_event_terminal, event_wrappers)
        self._operation_timeout_seconds = operation_timeout_seconds
        self._event_timeout_seconds = min(operation_timeout_seconds, 5.0)
        self._store = store
        self._operation_handler = operation_handler
        self._run_wrappers = tuple(run_wrappers)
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
    ) -> AgentSession:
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
        _unwrap_events((envelope,), session_id=session_id, start_index=0)
        if envelope.event.event_id == event.event_id:
            await self._publish((envelope,))
        return await self.restore(session_id=session_id)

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

    async def submit_tool_result(
        self,
        *,
        session_id: SessionId,
        tool_call_id: str,
        request_id: str,
        result: JsonValue,
        outcome: Literal["succeeded", "failed", "unknown"] = "succeeded",
        event_id: EventId | None = None,
    ) -> EnqueueResult:
        """Accept a pending call's result; the application owns Session access control."""
        creation = await self._store.read_session_start(session_id=session_id)
        if creation is None:
            raise LookupError(f"agent session does not exist: {session_id}")
        self._validate_session_binding(creation.binding)
        return await self._store.enqueue(
            session_id=session_id,
            event=ToolCallFinishedEvent(
                session_id=session_id,
                event_id=event_id or str(uuid4()),
                tool_call_id=tool_call_id,
                request_id=request_id,
                outcome=outcome,
                result=result,
            ),
        )

    async def run_ready(self, *, limit: int = 100) -> None:
        """Advance a bounded batch, logging per-Session failures without aborting the rest."""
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
                creation = await self._store.read_session_start(session_id=session_id)
                if creation is None:
                    continue
                if not creation.binding.matches(self._binding):
                    continue
                await self.run(session_id=session_id)
            except Exception:
                logger.exception("ready session failed: %s", session_id)

    async def submit_event(self, event: ExtensionEvent) -> EnqueueResult:
        """Accept an extension reply against its live wait; the extension owns payload semantics."""
        creation = await self._store.read_session_start(session_id=event.session_id)
        if creation is None:
            raise LookupError(f"agent session does not exist: {event.session_id}")
        self._validate_session_binding(creation.binding)
        return await self._store.enqueue(session_id=event.session_id, event=event)

    async def resolve_operation(
        self,
        *,
        session_id: SessionId,
        operation_id: str,
        outcome: Literal["succeeded", "failed"],
        result: JsonValue,
    ) -> None:
        """Commit an application-authorized final result, never re-execute an uncertain tool."""
        owner = str(uuid4())
        if not await self._acquire_run(session_id=session_id, owner=owner):
            raise RuntimeError("session is busy")
        lease_lost = asyncio.Event()
        heartbeat = asyncio.create_task(
            self._renew_lease(session_id=session_id, owner=owner, lease_lost=lease_lost)
        )
        primary_error: BaseException | None = None
        try:
            session = await self.restore(session_id=session_id)
            state = session.calls.get(operation_id)
            if state is None or not state.blocked:
                raise ValueError("operation is not blocked")
            if state.requested.kind == "tool" and state.dispatch is None and outcome != "failed":
                raise ValueError("an undispatched tool call can only be reconciled as failed")
            failure = state.failure
            assert failure is not None
            pending = await self._store.pending_result(
                session_id=session_id,
                operation_id=operation_id,
                owner=owner,
                lease_seconds=self._run_lease_seconds,
            )
            final: ModelCallFinishedEvent | ToolCallFinishedEvent
            known = (
                isinstance(pending, ToolCallFinishedEvent) and pending.outcome != "unknown"
            ) or (
                isinstance(pending, ModelCallFinishedEvent)
                and pending.stop_reason not in ("max_tokens", "length")
            )
            if known:
                assert pending is not None
                saved_value = (
                    pending.result
                    if isinstance(pending, ToolCallFinishedEvent)
                    else pending.content
                    if pending.outcome == "succeeded"
                    else pending.error
                )
                if outcome != pending.outcome or json.dumps(
                    result, sort_keys=True, allow_nan=False
                ) != json.dumps(saved_value, sort_keys=True, allow_nan=False):
                    raise ValueError("reconciliation cannot replace a received call result")
                final = pending
            elif state.requested.kind == "tool":
                final = ToolCallFinishedEvent(
                    session_id=session_id,
                    tool_call_id=operation_id,
                    outcome=outcome,
                    result=result,
                    causation_id=failure.event_id,
                    correlation_id=state.requested.correlation_id,
                )
            else:
                if not isinstance(result, str):
                    raise ValueError("model reconciliation requires a text result")
                final = ModelCallFinishedEvent(
                    session_id=session_id,
                    outcome=outcome,
                    content=result if outcome == "succeeded" else None,
                    error=result if outcome == "failed" else None,
                    operation_id=operation_id,
                    causation_id=failure.event_id,
                    correlation_id=state.requested.correlation_id,
                )
            events = (
                failed_call_events(session, final, reason="parent call failed")
                if outcome == "failed"
                else (final,)
            )
            updated = session.apply(*events)
            if lease_lost.is_set():
                raise RunLeaseLostError(f"run lease lost for {session_id}")
            envelopes = await self._store.append(
                session_id=session_id,
                owner=owner,
                lease_seconds=self._run_lease_seconds,
                expected_next_index=session.next_event_index,
                events=events,
                consume_result=pending.event_id if pending is not None else None,
            )
            if (
                _unwrap_events(
                    envelopes, session_id=session_id, start_index=session.next_event_index
                )
                != updated.history[session.next_event_index :]
            ):
                raise ValueError("store append returned different events")
            await self._publish(envelopes)
            if lease_lost.is_set():
                raise RunLeaseLostError(f"run lease lost for {session_id}")
        except BaseException as error:
            primary_error = error
            raise
        finally:
            release = asyncio.create_task(
                self._release_run(session_id=session_id, owner=owner, heartbeat=heartbeat)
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
    ) -> None:
        """Advance one Session under a lease; committed events carry its results and waits."""
        run_id = str(uuid4())
        acquired = await self._acquire_run(
            session_id=session_id,
            owner=run_id,
        )
        if not acquired:
            await self.restore(session_id=session_id)
            logger.debug("session already has an active run: %s", session_id)
            return

        lease_lost = asyncio.Event()
        heartbeat = asyncio.create_task(
            self._renew_lease(
                session_id=session_id,
                owner=run_id,
                lease_lost=lease_lost,
            )
        )

        run_context = RunContext(
            run_id=run_id,
            session_id=session_id,
            agent_name=self._binding.profile_name,
        )

        async def run_terminal(context: RunContext) -> None:
            if context != run_context:
                raise ValueError("run wrappers cannot change invocation input")
            await self._run_acquired(
                run_id=context.run_id,
                session_id=context.session_id,
                lease_lost=lease_lost,
            )
            if lease_lost.is_set():
                raise RunLeaseLostError(f"run lease lost for {session_id}")

        primary_error: BaseException | None = None
        try:
            pipeline = compose_pipeline(run_terminal, self._run_wrappers)
            execution = asyncio.ensure_future(pipeline(deepcopy(run_context)))
            try:
                await asyncio.shield(execution)
            finally:
                await cancel_and_join(execution)
            if lease_lost.is_set():
                raise RunLeaseLostError(f"run lease lost for {session_id}")
        except BaseException as error:
            primary_error = error
            raise
        finally:
            cleanup_task = asyncio.create_task(
                self._release_run(session_id=session_id, owner=run_id, heartbeat=heartbeat)
            )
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

    async def _release_run(
        self, *, session_id: SessionId, owner: str, heartbeat: asyncio.Task[None]
    ) -> None:
        try:
            heartbeat.cancel()
            with suppress(asyncio.CancelledError):
                await heartbeat
        finally:
            await self._store.release_run(session_id=session_id, owner=owner)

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
    ) -> None:
        session = await self.restore(session_id=session_id)
        if session.active_call is None and session.next_call() is None:
            promoted = await self._store.promote_next(
                session_id=session_id,
                owner=run_id,
                lease_seconds=self._run_lease_seconds,
            )
            if promoted is not None:
                session = session.apply(
                    *_unwrap_events(
                        (promoted,), session_id=session_id, start_index=session.next_event_index
                    )
                )
                await self._publish((promoted,))

        async def record(events: Sequence[Event], *, consume_result: str | None = None) -> None:
            nonlocal session
            if lease_lost.is_set():
                raise RunLeaseLostError(f"run lease lost for {session_id}")
            updated = session.apply(*events)
            envelopes = await self._store.append(
                session_id=session_id,
                owner=run_id,
                lease_seconds=self._run_lease_seconds,
                expected_next_index=session.next_event_index,
                events=events,
                consume_result=consume_result,
            )
            if (
                _unwrap_events(
                    envelopes, session_id=session_id, start_index=session.next_event_index
                )
                != updated.history[session.next_event_index :]
            ):
                raise ValueError("store append returned different events")
            session = updated
            await self._publish(envelopes)

        async def pending_result(operation_id: str) -> CallResultEvent | None:
            return await self._store.pending_result(
                session_id=session_id,
                operation_id=operation_id,
                owner=run_id,
                lease_seconds=self._run_lease_seconds,
            )

        async def stage_result(event: CallResultEvent) -> CallResultEvent:
            return await self._store.stage_result(
                session_id=session_id,
                owner=run_id,
                lease_seconds=self._run_lease_seconds,
                event=event,
            )

        async def finish_result(result: CallResultEvent, facts: Sequence[Event]) -> None:
            await record((*facts, result), consume_result=result.event_id)

        async def promote_response(request_id: str) -> bool:
            nonlocal session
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
            session = session.apply(
                *_unwrap_events(
                    (reply,), session_id=session_id, start_index=session.next_event_index
                )
            )
            await self._publish((reply,))
            return True

        async def consume_tool_call(
            event: ToolCallDispatchedEvent,
            invocation: CallContext,
        ) -> Wait | None:
            consumer = self._operation_handler.consume_tool_call
            if consumer is None:
                return None
            original = deepcopy(invocation)
            result = await consumer(event, invocation)
            if invocation != original:
                raise ValueError("tool consumers cannot mutate their continuation context")
            if isinstance(result, Wait):
                return result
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
            return None

        await run_loop(
            lambda: session,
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
            pending_result=pending_result,
            stage_result=stage_result,
            finish_result=finish_result,
            promote_response=promote_response,
            model_call_interceptors=self._model_call_interceptors,
            tool_call_interceptors=self._tool_call_interceptors,
            lease_lost=lease_lost,
            operation_timeout_seconds=self._operation_timeout_seconds,
            max_operations=session.max_operations_per_run,
        )

    async def _publish(self, envelopes: Sequence[EventEnvelope]) -> None:
        for envelope in envelopes:
            execution = asyncio.ensure_future(self._event_pipeline(envelope.model_copy(deep=True)))
            try:
                done, _ = await asyncio.wait((execution,), timeout=self._event_timeout_seconds)
                if not done:
                    raise TimeoutError("committed event pipeline timed out")
                execution.result()
            except Exception:
                logger.exception("committed event pipeline failed for %s", envelope.event.event_id)
            finally:
                await cancel_and_join(execution)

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
        if await self._store.read_session_start(session_id=session_id) is None:
            raise LookupError(f"agent session does not exist: {session_id}")
        history = await self._store.read_history(
            session_id=session_id,
        )
        session = AgentSession.from_history(
            _unwrap_events(history, session_id=session_id, start_index=0)
        )
        self._validate_session_binding(session.binding)
        return session

    async def _ensure_session(
        self,
        *,
        session_id: SessionId,
    ) -> None:
        existing = await self._store.read_session_start(
            session_id=session_id,
        )
        if existing is None:
            await self.create_session(
                session_id=session_id,
            )
            return
        self._validate_session_binding(existing.binding)

    def _validate_session_binding(self, binding: SessionBinding) -> None:
        if not binding.matches(self._binding):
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


async def _event_terminal(envelope: EventEnvelope) -> None:
    """The event is already committed; this pipeline only publishes its detached envelope."""


def _unwrap_events(
    envelopes: Sequence[EventEnvelope], *, session_id: SessionId, start_index: int
) -> tuple[Event, ...]:
    for index, envelope in enumerate(envelopes, start=start_index):
        if envelope.event_index != index:
            raise ValueError(f"expected event index {index}, got {envelope.event_index}")
        if envelope.event.session_id != session_id:
            raise ValueError("stored event belongs to a different agent session")
    return tuple(envelope.event for envelope in envelopes)
