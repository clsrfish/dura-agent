"""Harness environment, Session access and activation coordination."""

from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from datetime import datetime
from math import isfinite

from duraagent.harness.domain import (
    Profile,
    Session,
    SessionChoices,
    SessionCreatedEvent,
    ToolReportedEvent,
    ToolResponse,
    UserInputEvent,
)
from duraagent.harness.domain._validation import Json, revalidated
from duraagent.harness.domain.events import Event, new_id
from duraagent.harness.extensions.api import Extension, ExtensionRegistry, ExtensionSpec
from duraagent.harness.extensions.api._composition import Composition

from ._contracts import (
    Activation,
    Admission,
    ModelDescriptor,
    Provider,
    RunContext,
    SessionAlreadyExistsError,
    SessionBindingError,
    SessionNotFoundError,
)
from ._execution import SessionExecution, _invoke, _observe_event
from ._ports import RuntimeStore, ToolExecutions

logger = logging.getLogger(__name__)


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
        self._loop: asyncio.Task[None] | None = None
        self._workers: dict[str, asyncio.Task[None]] = {}
        self._instances: dict[str, Activation] = {}
        self._idle_since: dict[str, datetime] = {}
        self._errors: dict[str, Exception] = {}
        self._wake = asyncio.Event()
        self._idle_retention = 60.0

    def _validated_config(self, config: SessionChoices) -> SessionChoices:
        config = revalidated(config)
        if config.tools is not None and not set(config.tools) <= self.composition.tools.keys():
            raise ValueError("Selected tools are not available in the execution capabilities")
        return config

    async def initialize(self) -> None:
        await self.store.initialize()

    async def models(self) -> tuple[ModelDescriptor, ...]:
        models = tuple(await self.provider.models())
        if any(not isinstance(model, ModelDescriptor) for model in models):
            raise TypeError("Provider catalog must contain ModelDescriptor values")
        models = tuple(revalidated(model) for model in models)
        if len({model.name for model in models}) != len(models):
            raise ValueError("Provider catalog contains duplicate model identities")
        return models

    async def start(self, *, idle_retention: float = 60) -> None:
        if not isfinite(idle_retention) or idle_retention < 0:
            raise ValueError("Idle retention must be finite and nonnegative")
        if self._loop is None:
            self._idle_retention = idle_retention
            self._loop = asyncio.create_task(self._activate_ready())
        self._wake.set()

    async def close(self) -> None:
        tasks = [*self._workers.values()]
        if self._loop is not None:
            tasks.append(self._loop)
        self._loop = None
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._workers.clear()
        self._instances.clear()
        self._idle_since.clear()
        self._errors.clear()

    async def activate(self, *, session_id: str) -> None:
        await self.inspect(session_id=session_id)
        if self._loop is not None and session_id not in self._workers:
            self._start_worker(session_id)
        self._wake.set()

    def _start_worker(self, session_id: str) -> None:
        task = asyncio.create_task(self._background_run(session_id))
        task.add_done_callback(
            lambda completed: None if completed.cancelled() else completed.exception()
        )
        self._workers[session_id] = task

    async def wait_idle(self, *, session_id: str) -> None:
        task = self._workers.get(session_id)
        if task is not None:
            await asyncio.shield(task)
        error = self._errors.get(session_id)
        if error is not None:
            raise error

    async def inspect_activation(self, *, session_id: str) -> Activation:
        return self._instances.get(session_id, Activation(state="absent"))

    async def _activate_ready(self) -> None:
        while True:
            self._wake.clear()
            try:
                ready = await self.store.pending_sessions()
                for session_id in ready:
                    if session_id not in self._workers:
                        self._start_worker(session_id)
                for session_id, since in tuple(self._idle_since.items()):
                    if (
                        session_id not in self._workers
                        and session_id not in ready
                        and (self.store.now() - since).total_seconds() >= self._idle_retention
                    ):
                        self._instances.pop(session_id, None)
                        self._idle_since.pop(session_id, None)
            except Exception:
                logger.exception("Automatic Session discovery failed")
            with suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout=0.05)

    async def _background_run(self, session_id: str) -> None:
        self._errors.pop(session_id, None)
        current = self._instances.get(session_id)
        identity = current.activation_id if current is not None else new_id()
        self._instances[session_id] = Activation(state="active", activation_id=identity)
        self._idle_since.pop(session_id, None)
        try:
            await self.run(session_id=session_id)
        except Exception as error:
            self._errors[session_id] = error
            logger.exception("Session %s background execution failed", session_id)
            raise
        finally:
            self._instances[session_id] = Activation(state="idle", activation_id=identity)
            self._idle_since[session_id] = self.store.now()
            self._workers.pop(session_id, None)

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
        return await self.submit_event(
            UserInputEvent(
                session_id=session_id,
                content=content,
                event_id=new_id() if event_id is None else event_id,
            ),
        )

    async def submit_event(self, event: Event) -> Admission:
        await self.restore(session_id=event.session_id)
        admission = await self.store.enqueue(session_id=event.session_id, item=event)
        if admission.created:
            history = await self.store.read_history(session_id=event.session_id)
            await _observe_event(
                self.composition,
                next(entry for entry in history if entry.event.event_id == admission.item.event_id),
            )
        await self.activate(session_id=event.session_id)
        return admission

    async def submit_tool_result(
        self,
        *,
        session_id: str,
        call_id: str,
        result: Json,
        outcome: str = "succeeded",
    ) -> Admission:
        await self.restore(session_id=session_id)
        return await self.submit_event(
            ToolReportedEvent(
                session_id=session_id,
                report=ToolResponse(
                    session_id=session_id,
                    call_id=call_id,
                    result=result,
                    outcome=outcome,
                ),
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

            async def restore() -> Session:
                return await self.restore(session_id=session_id)

            async def execute(context: object) -> None:
                execution = SessionExecution(
                    store=self.store,
                    tool_executions=self.tool_executions,
                    provider=self.provider,
                    composition=self.composition,
                    restore=restore,
                    lease_seconds=self.lease_seconds,
                )
                await execution.run(session_id, owner)

            await _invoke(
                RunContext(session_id=session_id),
                self.composition.wrappers["run"],
                execute,
            )
        finally:
            await self.store.release_run(session_id=session_id, owner=owner)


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
