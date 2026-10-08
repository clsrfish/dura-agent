from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from typing import Literal
from uuid import uuid4

from pydantic import JsonValue

from dura_agent.core.events import (
    AgentId,
    Event,
    EventId,
    InputReceivedEvent,
    OperationResolvedEvent,
    ReasoningEvent,
    SessionId,
    ToolCallFinishedEvent,
    UserMessageEvent,
)
from dura_agent.core.hooks.event_commit import EventObserver
from dura_agent.core.hooks.run import RunContext, RunObserver
from dura_agent.core.interaction import InputResponse, validate_response
from dura_agent.core.interception import Interceptor
from dura_agent.core.pipeline import LifecycleObserver, compose_pipeline, observer_wrapper
from dura_agent.core.ports.operation import OperationHandler
from dura_agent.core.ports.runtime import EnqueueResult, RunLeaseLostError, RuntimeRepository
from dura_agent.core.runs import (
    RunOutcome,
    RunState,
    SessionRunFailure,
    SessionRunResult,
    SessionRunSuccess,
)
from dura_agent.core.session import (
    AgentSession,
    AgentSessionConfig,
    AgentSessionRecord,
    EventEnvelope,
)
from dura_agent.core.task_lifecycle import cancel_and_join
from dura_agent.runtime.loop import run_loop

logger = logging.getLogger(__name__)


class AgentRuntime:
    def __init__(
        self,
        *,
        repository: RuntimeRepository,
        operation_handler: OperationHandler,
        run_observers: Sequence[RunObserver] = (),
        default_session_config: AgentSessionConfig | None = None,
        default_session_metadata: dict[str, JsonValue] | None = None,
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
        interceptor_points = (
            ("model_call", self._model_call_interceptors),
            ("tool_call", self._tool_call_interceptors),
        )
        for hook, interceptors in interceptor_points:
            if len({interceptor.id for interceptor in interceptors}) != len(interceptors):
                raise ValueError(f"interceptor ids must be unique within {hook}")
        self._event_observers = tuple(event_observers)
        self._operation_timeout_seconds = operation_timeout_seconds
        self._observation_timeout_seconds = min(operation_timeout_seconds, 5.0)
        self._repository = repository
        self._operation_handler = operation_handler
        self._run_observers = tuple(run_observers)
        self._default_session_config = default_session_config or AgentSessionConfig(
            max_operations_per_run=32
        )
        self._default_session_metadata = (
            dict(default_session_metadata) if default_session_metadata else {}
        )
        self._run_lease_seconds = run_lease_seconds
        manifest: JsonValue = [
            {
                "hook": hook,
                "id": interceptor.id,
                "version": interceptor.version,
                "config": interceptor.binding,
            }
            for hook, interceptors in interceptor_points
            for interceptor in interceptors
        ]
        self._default_session_metadata["runtime.interceptors"] = manifest
        self._default_session_metadata.setdefault("runtime.call_extensions", [])
        self._default_session_metadata.setdefault("runtime.tools", [])
        self._default_session_metadata.setdefault("runtime.tool_extensions", [])

    @property
    def default_session_config(self) -> AgentSessionConfig:
        return self._default_session_config

    async def initialize(self) -> None:
        await self._repository.initialize()

    async def create_session(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        config: AgentSessionConfig | None = None,
        metadata: dict[str, JsonValue] | None = None,
    ) -> AgentSessionRecord:
        if (
            "agent.profile_fingerprint" in self._default_session_metadata
            and config is not None
            and config != self._default_session_config
        ):
            raise ValueError("profile-bound session configuration cannot be overridden")
        session_metadata = dict(self._default_session_metadata)
        if metadata:
            reserved = set(metadata).intersection(self._default_session_metadata)
            if any(metadata[key] != session_metadata[key] for key in reserved):
                raise ValueError("bound session metadata cannot be overridden")
            session_metadata.update(metadata)
        return await self._repository.create_session(
            session_id=session_id,
            agent_id=agent_id,
            config=config or self._default_session_config,
            metadata=session_metadata,
        )

    async def submit_message(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        content: str,
        event_id: EventId | None = None,
    ) -> EnqueueResult:
        await self._ensure_session(
            session_id=session_id,
            agent_id=agent_id,
        )
        event = (
            UserMessageEvent(content=content)
            if event_id is None
            else UserMessageEvent(
                event_id=event_id,
                content=content,
            )
        )
        event = event.model_copy(update={"correlation_id": event.event_id})
        return await self._repository.enqueue(
            session_id=session_id,
            agent_id=agent_id,
            event=event,
        )

    async def submit_response(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        response: InputResponse,
        event_id: EventId | None = None,
    ) -> EnqueueResult:
        """Accept an application-authenticated actor's reply; identity is not authentication."""
        session = await self.restore(session_id=session_id, agent_id=agent_id)
        for state in session.operations.values():
            request = state.requests.get(response.request_id)
            if request is None:
                continue
            existing = state.responses.get(
                response.request_id
            ) or await self._repository.read_response(
                session_id=session_id, agent_id=agent_id, request_id=response.request_id
            )
            if existing is not None:
                if existing.response != response:
                    raise ValueError("input request already has a different response")
                return EnqueueResult(event=existing, created=False)
            try:
                validate_response(request.request, response)
            except ValueError:
                existing = await self._repository.read_response(
                    session_id=session_id, agent_id=agent_id, request_id=response.request_id
                )
                if existing is None:
                    raise
                if existing.response != response:
                    raise ValueError("input request already has a different response") from None
                return EnqueueResult(event=existing, created=False)
            event = InputReceivedEvent(
                event_id=event_id or str(uuid4()),
                response=response,
                operation_id=state.operation.operation_id,
                causation_id=request.event_id,
                correlation_id=request.correlation_id,
            )
            return await self._repository.enqueue(
                session_id=session_id, agent_id=agent_id, event=event
            )
        raise LookupError(f"unknown input request: {response.request_id}")

    async def run_ready(self, *, limit: int = 100) -> list[SessionRunResult]:
        """Process one bounded batch; an application worker calls this after startup or wakeup."""
        outcomes: list[SessionRunResult] = []
        bindings = {
            key: self._default_session_metadata.get(key)
            for key in (
                "agent.profile_name",
                "agent.profile_fingerprint",
                "agent.execution_fingerprint",
                "runtime.interceptors",
                "runtime.call_extensions",
                "runtime.tools",
                "runtime.tool_extensions",
            )
        }
        for session_id, agent_id in await self._repository.ready_sessions(
            limit=limit, bindings=bindings
        ):
            try:
                record = await self._repository.read_session(
                    session_id=session_id, agent_id=agent_id
                )
                if record is None:
                    continue
                if any(record.metadata.get(key) != expected for key, expected in bindings.items()):
                    continue
                outcome = await self.run(session_id=session_id, agent_id=agent_id)
            except Exception as error:
                logger.exception("ready session failed: %s/%s", session_id, agent_id)
                outcomes.append(
                    SessionRunFailure(
                        session_id=session_id,
                        agent_id=agent_id,
                        error_type=type(error).__name__,
                        error=str(error),
                    )
                )
            else:
                outcomes.append(
                    SessionRunSuccess(session_id=session_id, agent_id=agent_id, outcome=outcome)
                )
        return outcomes

    async def resolve_operation(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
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
        if not await self._acquire_run(session_id=session_id, agent_id=agent_id, owner=owner):
            raise RuntimeError("session is busy")
        primary_error: BaseException | None = None
        try:
            session = await self.restore(session_id=session_id, agent_id=agent_id)
            state = session.operations.get(operation_id)
            if state is None or not state.blocked:
                raise ValueError("operation is not blocked")
            failure = state.interception_failed or state.completed
            assert failure is not None
            if state.interception_failed is not None and outcome != "failed":
                raise ValueError("failed interception can only be reconciled as failed")
            resolved = OperationResolvedEvent(
                operation_id=operation_id,
                actor_id=actor_id,
                reason=reason,
                causation_id=failure.event_id,
                correlation_id=state.requested.correlation_id,
            )
            events: list[Event] = [resolved]
            if state.operation.kind == "tool":
                events.append(
                    ToolCallFinishedEvent(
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
                        content=result,
                        operation_id=operation_id,
                        causation_id=resolved.event_id,
                        correlation_id=resolved.correlation_id,
                    )
                )
            session.validate_events(events)
            envelopes = await self._repository.append(
                session_id=session_id,
                agent_id=agent_id,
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
                self._repository.release_run(session_id=session_id, agent_id=agent_id, owner=owner)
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
        agent_id: AgentId,
    ) -> RunOutcome:
        run_id = str(uuid4())
        acquired = await self._acquire_run(
            session_id=session_id,
            agent_id=agent_id,
            owner=run_id,
        )
        if not acquired:
            session = await self.restore(session_id=session_id, agent_id=agent_id)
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
                agent_id=agent_id,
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
                await self._repository.release_run(
                    session_id=session_id,
                    agent_id=agent_id,
                    owner=run_id,
                )

        async def run_terminal(context: RunContext) -> RunOutcome:
            outcome = await self._run_acquired(
                run_id=context.run_id,
                session_id=context.session_id,
                agent_id=context.agent_id,
                lease_lost=lease_lost,
            )
            if lease_lost.is_set():
                raise RunLeaseLostError(f"run lease lost for {session_id}/{agent_id}")
            return outcome

        run_operation = compose_pipeline(
            run_terminal,
            tuple(
                observer_wrapper(
                    LifecycleObserver[RunContext, RunOutcome](
                        started=_bounded_observer(
                            observer.started, self._observation_timeout_seconds
                        ),
                        completed=_bounded_observer(
                            observer.completed, self._observation_timeout_seconds
                        ),
                        failed=_bounded_observer(
                            observer.failed, self._observation_timeout_seconds
                        ),
                        cancelled=_bounded_observer(
                            observer.cancelled, self._observation_timeout_seconds
                        ),
                    )
                )
                for observer in self._run_observers
            ),
        )
        primary_error: BaseException | None = None
        try:
            profile_name = self._default_session_metadata.get("agent.profile_name")
            outcome = await run_operation(
                RunContext(
                    run_id=run_id,
                    session_id=session_id,
                    agent_id=agent_id,
                    agent_name=profile_name if isinstance(profile_name, str) else None,
                )
            )
            if lease_lost.is_set():
                raise RunLeaseLostError(f"run lease lost for {session_id}/{agent_id}")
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
                        "run lease cleanup failed while cancellation was pending for %s/%s",
                        session_id,
                        agent_id,
                    )
                if primary_error is None:
                    raise
            except Exception:
                if primary_error is None:
                    raise
                logger.exception(
                    "run lease release failed for %s/%s; preserving primary error",
                    session_id,
                    agent_id,
                )

    async def _acquire_run(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        owner: str,
    ) -> bool:
        acquisition = asyncio.create_task(
            self._repository.acquire_run(
                session_id=session_id,
                agent_id=agent_id,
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
                    "run lease acquisition failed while cancellation was pending for %s/%s",
                    session_id,
                    agent_id,
                )
                raise cancellation from error
            if acquired:
                release = asyncio.create_task(
                    self._repository.release_run(
                        session_id=session_id,
                        agent_id=agent_id,
                        owner=owner,
                    )
                )
                try:
                    await _await_shielded(release)
                except Exception:
                    logger.exception(
                        "run lease compensation failed after cancellation for %s/%s",
                        session_id,
                        agent_id,
                    )
            raise cancellation

    async def _run_acquired(
        self,
        *,
        run_id: str,
        session_id: SessionId,
        agent_id: AgentId,
        lease_lost: asyncio.Event,
    ) -> RunOutcome:
        session = await self.restore(session_id=session_id, agent_id=agent_id)
        session.run_owner = run_id
        promoted = None
        if session.active_operation is None and session.next_operation() is None:
            previous_index = session.next_event_index
            promoted = await self._repository.promote_next(
                session_id=session_id,
                agent_id=agent_id,
                owner=run_id,
                lease_seconds=self._run_lease_seconds,
            )
            if promoted is not None:
                session = await self.restore(
                    session_id=session_id,
                    agent_id=agent_id,
                )
                session.run_owner = run_id
                await self._observe(
                    tuple(
                        envelope
                        for envelope in session.history
                        if envelope.event_index >= previous_index
                    )
                )

        async def record(events: Sequence[Event]) -> None:
            if lease_lost.is_set():
                raise RunLeaseLostError(f"run lease lost for {session_id}/{agent_id}")
            session.validate_events(events)
            envelopes = await self._repository.append(
                session_id=session_id,
                agent_id=agent_id,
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
                raise RunLeaseLostError(f"run lease lost for {session_id}/{agent_id}")
            reply = await self._repository.promote_next(
                session_id=session_id,
                agent_id=agent_id,
                owner=run_id,
                lease_seconds=self._run_lease_seconds,
                request_id=request_id,
            )
            if reply is None:
                return False
            session.apply(reply)
            await self._observe((reply,))
            return True

        operations_completed = await run_loop(
            session,
            execute_operation=self._operation_handler,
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
        agent_id: AgentId,
        owner: str,
        lease_lost: asyncio.Event,
    ) -> None:
        interval = max(0.1, self._run_lease_seconds / 3)
        while True:
            await asyncio.sleep(interval)
            try:
                renewed = await self._repository.renew_run(
                    session_id=session_id,
                    agent_id=agent_id,
                    owner=owner,
                    lease_seconds=self._run_lease_seconds,
                )
            except Exception:
                logger.exception("run lease heartbeat failed for %s/%s", session_id, agent_id)
                lease_lost.set()
                return
            if not renewed:
                lease_lost.set()
                return

    async def restore(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
    ) -> AgentSession:
        record = await self._repository.read_session(
            session_id=session_id,
            agent_id=agent_id,
        )
        if record is None:
            raise LookupError(f"agent session does not exist: {session_id}/{agent_id}")
        self._validate_session_binding(record)
        history = await self._repository.read_history(
            session_id=session_id,
            agent_id=agent_id,
        )
        return AgentSession(
            record=record,
            history=history,
        )

    async def _ensure_session(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
    ) -> None:
        existing = await self._repository.read_session(
            session_id=session_id,
            agent_id=agent_id,
        )
        if existing is None:
            await self.create_session(
                session_id=session_id,
                agent_id=agent_id,
            )
            return
        self._validate_session_binding(existing)

    def _validate_session_binding(self, record: AgentSessionRecord) -> None:
        for key in (
            "agent.profile_name",
            "agent.profile_fingerprint",
            "agent.execution_fingerprint",
            "runtime.interceptors",
            "runtime.call_extensions",
            "runtime.tools",
            "runtime.tool_extensions",
        ):
            expected = self._default_session_metadata.get(key)
            actual = record.metadata.get(key)
            if expected is not None and actual != expected:
                raise ValueError(
                    "agent session belongs to a different profile configuration: "
                    f"{key} expected {expected!r}, got {actual!r}"
                )

    async def history(
        self,
        *,
        session_id: SessionId,
        agent_id: AgentId,
        index: int = 0,
    ) -> list[EventEnvelope]:
        return await self._repository.read_history(
            session_id=session_id,
            agent_id=agent_id,
            index=index,
        )


async def _await_shielded[ResultT](task: asyncio.Task[ResultT]) -> ResultT:
    while True:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                return task.result()


def _bounded_observer[**Params](
    observer: Callable[Params, Awaitable[None]] | None,
    timeout_seconds: float,
) -> Callable[Params, Awaitable[None]] | None:
    if observer is None:
        return None

    async def bounded(*args: Params.args, **kwargs: Params.kwargs) -> None:
        await _await_observation(observer(*args, **kwargs), timeout_seconds)

    return bounded


async def _await_observation(callback: Awaitable[None], timeout_seconds: float) -> None:
    observation = asyncio.ensure_future(callback)
    try:
        done, _ = await asyncio.wait((observation,), timeout=timeout_seconds)
        if not done:
            raise TimeoutError("observer callback timed out")
        observation.result()
    finally:
        await cancel_and_join(observation)
