"""Harness environment, Session access and activation coordination."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import replace
from datetime import datetime
from math import isfinite

from duraagent.harness.domain import (
    ContentBlock,
    ExternalInputEvent,
    ModelCallRequestEvent,
    ModelSettings,
    Profile,
    ResumeRequestedEvent,
    Session,
    SessionBindingUpdatedEvent,
    SessionChoices,
    SessionConfigUpdatedEvent,
    SessionCreatedEvent,
    SessionMetadataUpdatedEvent,
    ToolCall,
    ToolCallRequestEvent,
    ToolResponse,
    TurnCancelledEvent,
    TurnLimitReachedEvent,
    UserInputEvent,
)
from duraagent.harness.domain._validation import (
    DEFAULT_SESSION_MODE,
    Json,
    finite_json,
    nonblank,
    revalidated,
)
from duraagent.harness.domain.events import Event, new_id
from duraagent.harness.extensions.api import (
    Extension,
    ExtensionConfigurationError,
    ExtensionRegistry,
    ExtensionSpec,
    ToolRuntimeHandle,
)
from duraagent.harness.extensions.api._composition import Composition, CompositionConflict

from ._contracts import (
    Activation,
    Admission,
    CancellationResult,
    EphemeralSubscriber,
    InboxBatchPolicy,
    InboxDisposition,
    ModelDescriptor,
    ObservationContext,
    Report,
    ResponseAdmission,
    RunContext,
    RuntimeNotification,
    RuntimeNotificationKind,
    RuntimeSubscriber,
    SessionAlreadyExistsError,
    SessionBindingError,
    SessionConfigurationError,
    SessionExecutionState,
    SessionNotFoundError,
    SessionSnapshot,
    SessionSummary,
    SessionVersionConflictError,
    WakePolicy,
    parse_model_selector,
)
from ._ephemeral import _bind_ephemeral_hub, _EphemeralHub
from ._execution import SessionExecution, _invoke, _observe_event
from ._lifecycle import (
    ARCHIVED_AT_METADATA_KEY,
    ARCHIVED_METADATA_KEY,
    TITLE_METADATA_KEY,
    is_session_archived,
    matches_session_query,
)
from ._observation import _bind_observation_context, _RuntimeObservationHub
from ._ports import RuntimeStore, ToolExecutions
from ._providers import model_catalog, resolve_provider

logger = logging.getLogger(__name__)
_DEFAULT_INBOX_BATCH_POLICY = InboxBatchPolicy()
_UNSET: object = object()


def _derive_last_wake_source(history: tuple[Event, ...]) -> str | None:
    for event in reversed(history):
        if isinstance(event, UserInputEvent):
            return "user"
        if isinstance(event, ExternalInputEvent):
            if event.source in {"subagent", "builtin.subagents"}:
                return "subagent"
            return f"external:{event.source}/{event.name}"
    return None


def _paused_at_turn_limit(history: tuple[Event, ...]) -> bool:
    for event in reversed(history):
        if isinstance(event, TurnLimitReachedEvent):
            return True
        if isinstance(
            event,
            UserInputEvent
            | ExternalInputEvent
            | ResumeRequestedEvent
            | ModelCallRequestEvent
            | ToolCallRequestEvent
            | TurnCancelledEvent,
        ):
            return False
    return False


class _ToolRuntimeHandle:
    __slots__ = ("_runtime",)

    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime

    async def create_session(
        self,
        *,
        session_id: str,
        metadata: dict[str, Json] | None = None,
        config: SessionChoices | None = None,
        extension_config: dict[str, dict[str, Json]] | None = None,
        exist_ok: bool = True,
    ) -> Session:
        return await self._runtime.create_session(
            session_id=session_id,
            metadata=metadata,
            config=config,
            extension_config=extension_config,
            exist_ok=exist_ok,
        )

    async def fork_session(
        self,
        source_session_id: str,
        *,
        up_to_sequence: int | None = None,
        target_session_id: str | None = None,
        metadata: dict[str, Json] | None = None,
        request_id: str | None = None,
    ) -> Session:
        return await self._runtime.fork_session(
            source_session_id,
            up_to_sequence=up_to_sequence,
            target_session_id=target_session_id,
            metadata=metadata,
            request_id=request_id,
        )

    async def submit_message(
        self,
        *,
        session_id: str,
        content: str,
        event_id: str | None = None,
    ) -> Admission:
        return await self._runtime.submit_message(
            session_id=session_id,
            content=content,
            event_id=event_id,
        )

    async def submit_event(self, event: Event) -> Admission:
        return await self._runtime.submit_event(event)

    async def wait_idle(self, *, session_id: str) -> None:
        await self._runtime.wait_idle(session_id=session_id)

    async def inspect(self, *, session_id: str) -> Session:
        return await self._runtime.inspect(session_id=session_id)

    async def inspect_state(self, *, session_id: str) -> tuple[Session, tuple[Event, ...]]:
        return await self._runtime.inspect_state(session_id=session_id)

    async def inspect_activation(self, *, session_id: str) -> Activation:
        return await self._runtime.inspect_activation(session_id=session_id)

    async def list_sessions(self) -> tuple[str, ...]:
        return await self._runtime.store.list_sessions()

    async def update_session_metadata(
        self,
        session_id: str,
        metadata: dict[str, Json],
        *,
        event_id: str | None = None,
    ) -> Session:
        return await self._runtime.update_session_metadata(session_id, metadata, event_id=event_id)

    async def summarize_session(self, *, session_id: str) -> SessionSummary:
        return await self._runtime.summarize_session(session_id=session_id)

    async def list_session_summaries(
        self,
        *,
        include_archived: bool = True,
        query: str | None = None,
    ) -> tuple[SessionSummary, ...]:
        return await self._runtime.list_session_summaries(
            include_archived=include_archived,
            query=query,
        )

    def subscribe_runtime(self, callback: RuntimeSubscriber) -> Callable[[], None]:
        return self._runtime.subscribe_runtime(callback)

    async def activate(self, *, session_id: str) -> None:
        await self._runtime.activate(session_id=session_id)


_current_runtime_handle: ContextVar[ToolRuntimeHandle | None] = ContextVar(
    "duraagent_runtime_handle", default=None
)


def current_runtime_handle() -> ToolRuntimeHandle | None:
    """Return the controlled Runtime handle bound during extension lifecycle start."""
    return _current_runtime_handle.get()


@contextmanager
def _bind_runtime_handle(handle: ToolRuntimeHandle) -> Iterator[None]:
    token = _current_runtime_handle.set(handle)
    try:
        yield
    finally:
        _current_runtime_handle.reset(token)


class Runtime:
    def __init__(
        self,
        *,
        store: RuntimeStore,
        tool_executions: ToolExecutions,
        extensions: tuple[Extension, ...] = (),
        extension_specs: tuple[ExtensionSpec, ...] = (),
        extension_registry: ExtensionRegistry | None = None,
        default_session_config: SessionChoices | None = None,
        inbox_batch_policy: InboxBatchPolicy = _DEFAULT_INBOX_BATCH_POLICY,
    ):
        self.store = store
        self.tool_executions = tool_executions
        self._observation_context = ObservationContext(runtime_id=new_id())
        if extension_specs and extension_registry is None:
            raise ValueError("Extension declarations require an explicit registry")
        self._extensions = tuple(replace(extension) for extension in extensions)
        self._registry = extension_registry
        if len({item.id for item in extension_specs}) != len(extension_specs):
            raise ValueError("Duplicate extension selections")
        self._specs = (
            tuple(extension_registry.configure(item) for item in extension_specs)
            if extension_registry is not None
            else ()
        )
        self.composition = self._configured_composition({})
        has_dynamic_tools = any(
            callable(extension.tools) for extension in self.composition.extensions
        )
        self.defaults = self._validated_config(
            SessionChoices() if default_session_config is None else default_session_config,
            self.composition,
            defer_tool_check=has_dynamic_tools,
        )
        self.lease_seconds = 60.0
        self._loop: asyncio.Task[None] | None = None
        self._workers: dict[str, asyncio.Task[None]] = {}
        self._instances: dict[str, Activation] = {}
        self._idle_since: dict[str, datetime] = {}
        self._errors: dict[str, Exception] = {}
        self._wake = asyncio.Event()
        self._idle_retention = 60.0
        self._batch_policy = inbox_batch_policy
        self._batch_windows: dict[str, tuple[float, float]] = {}
        self._passive_only: set[str] = set()
        self._lifecycle_lock = asyncio.Lock()
        self._started_extensions: list[Extension] = []
        self._tool_runtime = _ToolRuntimeHandle(self)
        self._ephemeral_hub = _EphemeralHub()
        self._runtime_hub = _RuntimeObservationHub()
        self._active_executions: dict[str, tuple[asyncio.Task[None], asyncio.Event]] = {}
        self._cancel_reasons: dict[str, str] = {}
        self._cancel_locks: dict[str, asyncio.Lock] = {}
        self._cancel_results: dict[str, CancellationResult] = {}

    def subscribe_ephemeral(
        self, session_id: str, callback: EphemeralSubscriber
    ) -> Callable[[], None]:
        """Subscribe to best-effort non-durable progress updates for a Session."""
        return self._ephemeral_hub.subscribe(session_id, callback)

    def has_ephemeral_subscribers(self, session_id: str) -> bool:
        return self._ephemeral_hub.has_subscribers(session_id)

    def subscribe_runtime(self, callback: RuntimeSubscriber) -> Callable[[], None]:
        """Subscribe to best-effort process-local Runtime-level Session notifications."""
        return self._runtime_hub.subscribe(callback)

    def has_runtime_subscribers(self) -> bool:
        return self._runtime_hub.has_subscribers()

    def _build_summary(
        self, snapshot: SessionSnapshot, *, session: Session | None = None
    ) -> SessionSummary:
        if not snapshot.history:
            raise SessionNotFoundError("Session has no accepted history")
        resolved = (
            session
            if session is not None
            else Session.replay(entry.event for entry in snapshot.history)
        )
        activation = self._instances.get(resolved.session_id, Activation(state="absent"))
        unfinished_count = sum(1 for call in resolved.calls.values() if not call.finished)
        pending_count = len(snapshot.pending_inputs)
        if activation.state == "active":
            execution_state: SessionExecutionState = "running"
            waiting_call_count = len(resolved.waiting_calls)
        elif unfinished_count > 0 or pending_count > 0 or not resolved.quiescent:
            execution_state = "waiting"
            waiting_call_count = unfinished_count
        else:
            execution_state = "idle"
            waiting_call_count = 0
        has_awaiting_receipt = any(
            self.is_awaiting_external_result(resolved, call) for call in resolved.calls.values()
        )
        paused_at_turn_limit = _paused_at_turn_limit(resolved.history)
        needs_attention = (
            execution_state == "waiting"
            and pending_count == 0
            and (has_awaiting_receipt or paused_at_turn_limit)
        )
        can_resume = execution_state != "running" and pending_count == 0 and paused_at_turn_limit
        return SessionSummary(
            session_id=resolved.session_id,
            model=resolved.config.model.name if resolved.config.model is not None else None,
            metadata=resolved.metadata,
            execution_state=execution_state,
            activation_state=activation.state,
            waiting_call_count=waiting_call_count,
            pending_input_count=pending_count,
            last_wake_source=_derive_last_wake_source(resolved.history),
            needs_attention=needs_attention,
            can_resume=can_resume,
            history_version=resolved.version,
            created_at=snapshot.history[0].recorded_at,
            updated_at=snapshot.history[-1].recorded_at,
        )

    def _emit_runtime_notification(
        self, kind: RuntimeNotificationKind, summary: SessionSummary
    ) -> None:
        if not self._runtime_hub.has_subscribers():
            return
        self._runtime_hub.emit(
            RuntimeNotification(
                kind=kind,
                session_id=summary.session_id,
                summary=summary,
                timestamp=self.store.now(),
            )
        )

    async def _notify_session_state(self, session_id: str) -> None:
        if not self._runtime_hub.has_subscribers():
            return
        try:
            summary = await self.summarize_session(session_id=session_id)
        except Exception:
            logger.warning(
                "Failed to build SessionSummary for Runtime notification on %s",
                session_id,
                exc_info=True,
            )
            return
        self._emit_runtime_notification("session_state_changed", summary)

    @staticmethod
    def _validated_config(
        config: SessionChoices,
        composition: Composition,
        *,
        defer_tool_check: bool = False,
    ) -> SessionChoices:
        config = revalidated(config)
        if not isinstance(config, SessionChoices):
            raise ValueError("Session configuration must be SessionChoices")
        if (
            not defer_tool_check
            and config.tools is not None
            and not set(config.tools) <= composition.tools.keys()
        ):
            raise ValueError("Selected tools are not available in the execution capabilities")
        return config

    def _configured_composition(self, overrides: dict[str, dict[str, Json]]) -> Composition:
        try:
            if not isinstance(overrides, dict):
                raise ValueError("Extension configuration must be a JSON object")
            finite_json(overrides)
            if not overrides.keys() <= {item.id for item in self._specs}:
                raise ValueError("Configuration selects an unknown or unregistered extension")
            if any(not isinstance(value, dict) for value in overrides.values()):
                raise ValueError("Each extension configuration must be a JSON object")
            declarations = (
                tuple(
                    self._registry.configure(
                        replace(item, config={**item.config, **overrides.get(item.id, {})})
                    )
                    for item in self._specs
                )
                if self._registry is not None
                else ()
            )
        except (ValueError, LookupError) as error:
            raise SessionConfigurationError(str(error)) from error
        try:
            configured = (
                tuple(self._registry.resolve(item) for item in declarations)
                if self._registry is not None
                else ()
            )
        except ExtensionConfigurationError as error:
            raise SessionConfigurationError(str(error)) from error
        try:
            return Composition((*self._extensions, *configured))
        except CompositionConflict as error:
            raise SessionConfigurationError(str(error)) from error

    def _session_composition(self, session: Session) -> Composition:
        saved = {item.id: item for item in session.binding.extensions}
        available = {item.id for item in (*self._extensions, *self._specs)}
        if any(item.required and item.id not in available for item in saved.values()):
            raise SessionBindingError("A required Session extension is unavailable")
        declarations: list[tuple[ExtensionSpec, bool]] = []
        for declaration in self._specs:
            accepted = saved.get(declaration.id)
            required = accepted is None or accepted.required
            selected = (
                ExtensionSpec(id=accepted.id, version=accepted.version, config=accepted.config)
                if accepted is not None
                else declaration
            )
            assert self._registry is not None
            try:
                configured = self._registry.configure(selected)
            except (ValueError, LookupError, TypeError) as error:
                if required:
                    raise SessionBindingError(
                        f"Cannot restore required extension: {selected.id}"
                    ) from error
                logger.warning(
                    "Skipping incompatible optional extension %s for Session %s",
                    selected.id,
                    session.session_id,
                )
            else:
                declarations.append((configured, required))
        extensions = list(self._extensions)
        for selected, required in declarations:
            assert self._registry is not None
            try:
                extensions.append(self._registry.resolve(selected))
            except ExtensionConfigurationError as error:
                if required:
                    raise SessionBindingError(
                        f"Cannot restore required extension: {selected.id}"
                    ) from error
                logger.warning(
                    "Skipping incompatible optional extension %s for Session %s",
                    selected.id,
                    session.session_id,
                )
            except Exception:
                if required:
                    raise
                logger.exception(
                    "Failed to construct optional extension %s for Session %s",
                    selected.id,
                    session.session_id,
                )
        try:
            composition = Composition(tuple(extensions))
        except CompositionConflict as error:
            raise SessionBindingError(
                "Current execution capabilities conflict with the Session binding"
            ) from error
        if not session.binding.matches(composition.binding):
            raise SessionBindingError(
                "Current execution capabilities do not match the Session binding"
            )
        return composition

    async def initialize(self) -> None:
        await self.store.initialize()

    async def models(self) -> tuple[ModelDescriptor, ...]:
        return await model_catalog(self.composition.providers.values())

    async def __aenter__(self) -> Runtime:
        await self.start()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    async def start(self, *, idle_retention: float = 60) -> None:
        if not isfinite(idle_retention) or idle_retention < 0:
            raise ValueError("Idle retention must be finite and nonnegative")
        async with self._lifecycle_lock:
            if self._loop is None:
                started: list[Extension] = []
                with (
                    _bind_observation_context(self._observation_context),
                    _bind_runtime_handle(self._tool_runtime),
                ):
                    try:
                        for extension in self.composition.extensions:
                            if extension.start is not None:
                                await extension.start()
                            started.append(extension)
                        try:
                            refreshed = Composition(self.composition.extensions)
                        except CompositionConflict as error:
                            raise SessionConfigurationError(str(error)) from error
                        self.defaults = self._validated_config(self.defaults, refreshed)
                        self.composition = refreshed
                    except BaseException:
                        for extension in reversed(started):
                            if extension.stop is not None:
                                try:
                                    await extension.stop()
                                except Exception:
                                    logger.exception(
                                        "Extension %s failed to stop during startup rollback",
                                        extension.id,
                                    )
                        raise
                self._started_extensions = started
                self._idle_retention = idle_retention
                self._loop = asyncio.create_task(self._activate_ready())
            self._wake.set()

    async def close(self) -> None:
        async with self._lifecycle_lock:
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
            self._batch_windows.clear()
            self._passive_only.clear()
            started = self._started_extensions
            self._started_extensions = []
            errors: list[Exception] = []
            with _bind_observation_context(self._observation_context):
                for extension in reversed(started):
                    if extension.stop is not None:
                        try:
                            await extension.stop()
                        except Exception as error:
                            logger.exception("Extension %s failed to stop", extension.id)
                            errors.append(error)
            if any(callable(extension.tools) for extension in self.composition.extensions):
                self.composition = Composition(self.composition.extensions)
            if len(errors) == 1:
                raise errors[0]
            if len(errors) > 1:
                raise ExceptionGroup("One or more extensions failed to stop", errors)

    def is_awaiting_external_result(self, session: Session, call: object) -> bool:
        """Whether a Tool Call is paused awaiting an external tool result."""
        if not (
            isinstance(call, ToolCall)
            and call.status == "executing"
            and not call.waiting
            and call.attempt_failure is None
            and call.start is not None
            and call.result is None
        ):
            return False
        try:
            composition = self._session_composition(session)
        except SessionBindingError:
            return True
        tool = composition.tools.get(call.request.name)
        return tool is None or tool.handler is None

    def _classify_wake(self, event: Event) -> WakePolicy:
        return self._batch_policy.classify(event)

    async def activate(self, *, session_id: str) -> None:
        await self.inspect(session_id=session_id)
        self._passive_only.discard(session_id)
        self._batch_windows.pop(session_id, None)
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
        while True:
            task = self._workers.get(session_id)
            if task is not None:
                await asyncio.shield(task)
                continue
            window = self._batch_windows.get(session_id)
            if window is not None and self._loop is not None:
                remaining = window[1] - time.monotonic()
                await asyncio.sleep(min(0.02, max(0.005, remaining)))
                continue
            if self._loop is not None and session_id not in self._passive_only:
                ready = await self.store.pending_sessions()
                if session_id in ready:
                    await asyncio.sleep(0.01)
                    continue
            break
        error = self._errors.get(session_id)
        if error is not None:
            raise error

    async def inspect_activation(self, *, session_id: str) -> Activation:
        return self._instances.get(session_id, Activation(state="absent"))

    def _next_poll_timeout(self) -> float:
        timeout = 1.0
        if self._idle_since:
            now = self.store.now()
            for since in self._idle_since.values():
                remaining = self._idle_retention - (now - since).total_seconds()
                timeout = min(timeout, max(0.05, remaining))
        if self._batch_windows:
            now_mono = time.monotonic()
            for _, activate_at in self._batch_windows.values():
                remaining = activate_at - now_mono
                timeout = min(timeout, max(0.005, remaining))
        return timeout

    async def _activate_ready(self) -> None:
        while True:
            self._wake.clear()
            try:
                ready = await self.store.pending_sessions()
                now_mono = time.monotonic()
                for session_id in tuple(self._batch_windows):
                    if session_id not in ready:
                        self._batch_windows.pop(session_id, None)
                for session_id in tuple(self._passive_only):
                    if session_id not in ready:
                        self._passive_only.discard(session_id)
                for session_id in ready:
                    if session_id in self._workers or session_id in self._passive_only:
                        continue
                    window = self._batch_windows.get(session_id)
                    if window is not None:
                        if now_mono < window[1]:
                            continue
                        self._batch_windows.pop(session_id, None)
                    elif self._batch_policy.wake_classifier is not None:
                        pending = await self.store.pending_inputs(session_id=session_id)
                        if pending and all(
                            self._classify_wake(item) == "passive" for item in pending
                        ):
                            self._passive_only.add(session_id)
                            continue
                    self._start_worker(session_id)
                for session_id, since in tuple(self._idle_since.items()):
                    if (
                        session_id not in self._workers
                        and session_id not in ready
                        and (self.store.now() - since).total_seconds() >= self._idle_retention
                    ):
                        self._instances.pop(session_id, None)
                        self._idle_since.pop(session_id, None)
                        await self._notify_session_state(session_id)
            except Exception:
                logger.exception("Automatic Session discovery failed")
            with suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout=self._next_poll_timeout())

    async def _background_run(self, session_id: str) -> None:
        self._errors.pop(session_id, None)
        current = self._instances.get(session_id)
        identity = current.activation_id if current is not None else new_id()
        self._instances[session_id] = Activation(state="active", activation_id=identity)
        self._idle_since.pop(session_id, None)
        await self._notify_session_state(session_id)
        try:
            await self._run_session(session_id=session_id, emit_state=False)
        except Exception as error:
            self._errors[session_id] = error
            logger.exception("Session %s background execution failed", session_id)
            raise
        finally:
            self._instances[session_id] = Activation(state="idle", activation_id=identity)
            self._idle_since[session_id] = self.store.now()
            self._workers.pop(session_id, None)
            self._wake.set()
            if self._loop is not None:
                await self._notify_session_state(session_id)

    async def create_session(
        self,
        *,
        session_id: str,
        metadata: dict[str, Json] | None = None,
        config: SessionChoices | None = None,
        extension_config: dict[str, dict[str, Json]] | None = None,
        exist_ok: bool = True,
    ) -> Session:
        composition = self._configured_composition(
            {} if extension_config is None else extension_config
        )
        try:
            choices = self._validated_config(
                self.defaults if config is None else config, composition
            )
            event = SessionCreatedEvent(
                session_id=session_id,
                config=choices,
                binding=composition.binding,
                metadata={} if metadata is None else metadata,
            )
        except ValueError as error:
            raise SessionConfigurationError(str(error)) from error
        created = await self.store.create_session(event=event)
        if type(created) is not bool:
            raise TypeError("Session creation must report whether it created the Session")
        if not created and not exist_ok:
            raise SessionAlreadyExistsError(f"Session already exists: {session_id}")
        if created:
            history = await self.store.read_history(session_id=session_id)
            await _observe_event(
                composition,
                next(entry for entry in history if entry.event.event_id == event.event_id),
                context=self._observation_context,
            )
            if self._runtime_hub.has_subscribers():
                self._emit_runtime_notification(
                    "session_created",
                    await self.summarize_session(session_id=session_id),
                )
        return await self.restore(session_id=session_id)

    async def fork_session(
        self,
        source_session_id: str,
        *,
        up_to_sequence: int | None = None,
        target_session_id: str | None = None,
        metadata: dict[str, Json] | None = None,
        request_id: str | None = None,
    ) -> Session:
        """Fork a new independent Session from source_session_id up to up_to_sequence."""
        nonblank(source_session_id, "source session identity")
        if target_session_id is not None:
            nonblank(target_session_id, "target session identity")
        if request_id is not None:
            nonblank(request_id, "request identity")
        if metadata is not None:
            if not isinstance(metadata, dict):
                raise SessionConfigurationError("Fork target metadata must be a JSON object")
            try:
                finite_json(metadata)
            except ValueError as error:
                raise SessionConfigurationError(str(error)) from error
        result = await self.store.fork_session(
            source_session_id=source_session_id,
            target_session_id=target_session_id,
            up_to_sequence=up_to_sequence,
            metadata=metadata,
            request_id=request_id,
        )
        if result.created and self._runtime_hub.has_subscribers():
            self._emit_runtime_notification(
                "session_created",
                await self.summarize_session(session_id=result.session_id),
            )
        return await self.restore(session_id=result.session_id)

    async def update_session_metadata(
        self,
        session_id: str,
        metadata: dict[str, Json],
        *,
        event_id: str | None = None,
    ) -> Session:
        """Durably merge metadata into an existing Session without waking execution."""
        event = SessionMetadataUpdatedEvent(
            session_id=session_id,
            metadata=metadata,
            event_id=new_id() if event_id is None else event_id,
        )
        if "mode" in event.metadata:
            existing = await self.inspect(session_id=session_id)
            current_mode = existing.metadata.get("mode", DEFAULT_SESSION_MODE)
            if event.metadata["mode"] != current_mode:
                raise ValueError(
                    f"Session mode is immutable after creation "
                    f"(cannot change from {current_mode!r} to {event.metadata['mode']!r})"
                )
        created = await self.store.update_metadata(session_id=session_id, event=event)
        if type(created) is not bool:
            raise TypeError("Metadata update must report whether it recorded a new Event")
        snapshot = await self.store.read_snapshot(session_id=session_id)
        if not snapshot.history:
            raise SessionNotFoundError(f"Unknown Session: {session_id}")
        session = Session.replay(entry.event for entry in snapshot.history)
        if created:
            try:
                composition = self._session_composition(session)
            except SessionBindingError:
                composition = self.composition
            await _observe_event(
                composition,
                next(entry for entry in snapshot.history if entry.event.event_id == event.event_id),
                context=self._observation_context,
            )
            self._emit_runtime_notification(
                "session_metadata_updated",
                self._build_summary(snapshot, session=session),
            )
        return session

    async def update_session_config(
        self,
        *,
        session_id: str,
        model: str | object = _UNSET,
        reasoning_effort: str | object | None = _UNSET,
        context_window_tokens: int | object | None = _UNSET,
        max_operations_per_run: int | object = _UNSET,
        event_id: str | None = None,
    ) -> Session:
        """Durably update Session model, reasoning, context, or turn budget without waking."""
        if (
            model is _UNSET
            and reasoning_effort is _UNSET
            and context_window_tokens is _UNSET
            and max_operations_per_run is _UNSET
        ):
            raise ValueError("At least one configuration field must be provided")

        existing = await self.inspect(session_id=session_id)
        try:
            composition = self._session_composition(existing)
        except SessionBindingError:
            composition = self.composition

        next_max_ops: int | None = None
        if max_operations_per_run is not _UNSET:
            if type(max_operations_per_run) is not int or max_operations_per_run <= 0:
                raise ValueError("max_operations_per_run must be a positive integer")
            next_max_ops = max_operations_per_run

        next_model: ModelSettings | None = None
        if (
            model is not _UNSET
            or reasoning_effort is not _UNSET
            or context_window_tokens is not _UNSET
        ):
            current_model = existing.config.model
            if model is not _UNSET:
                if not isinstance(model, str):
                    raise ValueError("model must be a non-blank string")
                nonblank(model, "model")
                target_model_name = model.strip()
                model_changed = target_model_name != current_model.name
            else:
                target_model_name = current_model.name
                model_changed = False

            parse_model_selector(target_model_name)
            try:
                resolve_provider(composition.providers, target_model_name)
            except LookupError as error:
                raise ValueError(str(error)) from error

            catalog = await model_catalog(composition.providers.values())
            descriptor = next(
                (item for item in catalog if item.name == target_model_name),
                None,
            )
            if catalog and descriptor is None:
                raise ValueError(f"Unknown model selector: {target_model_name!r}")

            if reasoning_effort is not _UNSET:
                if reasoning_effort is None:
                    next_reasoning: str | None = None
                else:
                    if not isinstance(reasoning_effort, str):
                        raise ValueError("reasoning_effort must be a non-blank string or null")
                    nonblank(reasoning_effort, "reasoning_effort")
                    next_reasoning = reasoning_effort.strip()
                    if descriptor is not None:
                        if not descriptor.reasoning_efforts:
                            raise ValueError(
                                f"Model {target_model_name!r} does not support reasoning_effort"
                            )
                        if next_reasoning not in descriptor.reasoning_efforts:
                            supported = ", ".join(descriptor.reasoning_efforts)
                            raise ValueError(
                                f"Unsupported reasoning_effort {next_reasoning!r} for model "
                                f"{target_model_name!r}; supported: {supported}"
                            )
            else:
                next_reasoning = current_model.reasoning_effort
                if (
                    model_changed
                    and descriptor is not None
                    and next_reasoning is not None
                    and (
                        descriptor.reasoning_efforts is None
                        or next_reasoning not in descriptor.reasoning_efforts
                    )
                ):
                    next_reasoning = None

            if context_window_tokens is not _UNSET:
                if context_window_tokens is None:
                    next_context: int | None = None
                else:
                    if type(context_window_tokens) is not int or context_window_tokens <= 0:
                        raise ValueError("context_window_tokens must be a positive integer or null")
                    if (
                        descriptor is not None
                        and descriptor.max_context_window_tokens is not None
                        and context_window_tokens > descriptor.max_context_window_tokens
                    ):
                        raise ValueError(
                            f"context_window_tokens ({context_window_tokens}) exceeds maximum "
                            f"({descriptor.max_context_window_tokens}) for model "
                            f"{target_model_name!r}"
                        )
                    next_context = context_window_tokens
            else:
                next_context = current_model.context_window_tokens
                if (
                    model_changed
                    and descriptor is not None
                    and descriptor.max_context_window_tokens is not None
                    and next_context is not None
                    and next_context > descriptor.max_context_window_tokens
                ):
                    next_context = None

            next_model = replace(
                current_model,
                name=target_model_name,
                reasoning_effort=next_reasoning,
                context_window_tokens=next_context,
            )

        event = SessionConfigUpdatedEvent(
            session_id=session_id,
            model=next_model,
            max_operations_per_run=next_max_ops,
            event_id=new_id() if event_id is None else event_id,
        )
        created = await self.store.update_config(session_id=session_id, event=event)
        if type(created) is not bool:
            raise TypeError("Config update must report whether it recorded a new Event")
        snapshot = await self.store.read_snapshot(session_id=session_id)
        if not snapshot.history:
            raise SessionNotFoundError(f"Unknown Session: {session_id}")
        session = Session.replay(entry.event for entry in snapshot.history)
        if created:
            await _observe_event(
                composition,
                next(entry for entry in snapshot.history if entry.event.event_id == event.event_id),
                context=self._observation_context,
            )
            self._emit_runtime_notification(
                "session_config_updated",
                self._build_summary(snapshot, session=session),
            )
        return session

    async def update_session_binding(
        self,
        *,
        session_id: str,
        extension_config: dict[str, dict[str, Json]] | None = None,
        event_id: str | None = None,
    ) -> Session:
        """Durably rebind a settled Session to the Runtime's current capabilities."""
        existing = await self.inspect(session_id=session_id)
        composition = self._configured_composition(
            {} if extension_config is None else extension_config
        )
        try:
            self._validated_config(existing.config, composition)
        except ValueError as error:
            raise SessionConfigurationError(str(error)) from error
        event = SessionBindingUpdatedEvent(
            session_id=session_id,
            binding=composition.binding,
            event_id=new_id() if event_id is None else event_id,
        )
        created = await self.store.update_binding(session_id=session_id, event=event)
        if type(created) is not bool:
            raise TypeError("Binding update must report whether it recorded a new Event")
        snapshot = await self.store.read_snapshot(session_id=session_id)
        if not snapshot.history:
            raise SessionNotFoundError(f"Unknown Session: {session_id}")
        session = Session.replay(entry.event for entry in snapshot.history)
        if created:
            await _observe_event(
                composition,
                next(entry for entry in snapshot.history if entry.event.event_id == event.event_id),
                context=self._observation_context,
            )
            self._emit_runtime_notification(
                "session_config_updated",
                self._build_summary(snapshot, session=session),
            )
        return session

    async def rename_session(
        self,
        *,
        session_id: str,
        title: str,
        event_id: str | None = None,
    ) -> Session:
        """Durably set a Session's human-readable title without waking execution."""
        nonblank(title, "session title")
        return await self.update_session_metadata(
            session_id,
            {TITLE_METADATA_KEY: title.strip()},
            event_id=event_id,
        )

    async def archive_session(
        self,
        *,
        session_id: str,
        event_id: str | None = None,
    ) -> Session:
        """Durably soft-archive a Session without deleting its history."""
        existing = await self.inspect(session_id=session_id)
        if event_id is None and is_session_archived(existing.metadata):
            return existing
        return await self.update_session_metadata(
            session_id,
            {
                ARCHIVED_METADATA_KEY: True,
                ARCHIVED_AT_METADATA_KEY: self.store.now().isoformat(),
            },
            event_id=event_id,
        )

    async def unarchive_session(
        self,
        *,
        session_id: str,
        event_id: str | None = None,
    ) -> Session:
        """Durably restore a soft-archived Session."""
        existing = await self.inspect(session_id=session_id)
        if event_id is None and not is_session_archived(existing.metadata):
            return existing
        return await self.update_session_metadata(
            session_id,
            {
                ARCHIVED_METADATA_KEY: None,
                ARCHIVED_AT_METADATA_KEY: None,
            },
            event_id=event_id,
        )

    async def summarize_session(self, *, session_id: str) -> SessionSummary:
        """Summarize one persisted Session from a consistent snapshot."""
        snapshot = await self.store.read_snapshot(session_id=session_id)
        if not snapshot.history:
            raise SessionNotFoundError(f"Unknown Session: {session_id}")
        return self._build_summary(snapshot)

    async def list_session_summaries(
        self,
        *,
        include_archived: bool = True,
        query: str | None = None,
    ) -> tuple[SessionSummary, ...]:
        """Summarize persisted Sessions in ascending ID order from one consistent read."""
        if type(include_archived) is not bool:
            raise ValueError("include_archived must be a boolean")
        if query is not None and not isinstance(query, str):
            raise ValueError("query must be a string or None")
        snapshots = await self.store.read_snapshots()
        summaries: list[SessionSummary] = []
        for snapshot in snapshots.values():
            if not snapshot.history:
                continue
            summary = self._build_summary(snapshot)
            if not include_archived and is_session_archived(summary.metadata):
                continue
            if query is not None and not matches_session_query(summary, query):
                continue
            summaries.append(summary)
        return tuple(summaries)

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
        self._session_composition(session)
        return session

    async def submit_message(
        self,
        *,
        session_id: str,
        content: str,
        event_id: str | None = None,
    ) -> Admission:
        try:
            await self.restore(session_id=session_id)
        except SessionNotFoundError:
            await self.create_session(session_id=session_id)
        return await self.submit_event(
            UserInputEvent(
                session_id=session_id,
                content=content,
                event_id=new_id() if event_id is None else event_id,
            ),
        )

    def inbox_disposition(self, *, session_id: str) -> InboxDisposition:
        """Return whether unconsumed inbox entries are queued behind an active run or pending."""
        activation = self._instances.get(session_id)
        if (
            activation is not None and activation.state == "active"
        ) or session_id in self._active_executions:
            return "queued"
        return "pending"

    async def submit_event(self, event: Event) -> Admission:
        session = await self.inspect(session_id=event.session_id)
        composition = self._session_composition(session)
        disposition = self.inbox_disposition(session_id=event.session_id)
        admission = await self.store.enqueue(session_id=event.session_id, item=event)
        admission = Admission(
            created=admission.created,
            item=admission.item,
            disposition=disposition,
        )
        if admission.created:
            history = await self.store.read_history(session_id=event.session_id)
            await _observe_event(
                composition,
                next(entry for entry in history if entry.event.event_id == admission.item.event_id),
                context=self._observation_context,
            )
            await self._notify_session_state(event.session_id)
            wake = self._classify_wake(admission.item)
            if wake == "passive":
                if (
                    event.session_id not in self._batch_windows
                    and event.session_id not in self._workers
                ):
                    self._passive_only.add(event.session_id)
            elif wake == "batch" and self._batch_policy.debounce_seconds > 0:
                self._passive_only.discard(event.session_id)
                if self._loop is not None and event.session_id not in self._workers:
                    now_mono = time.monotonic()
                    existing_window = self._batch_windows.get(event.session_id)
                    first_at = now_mono if existing_window is None else existing_window[0]
                    activate_at = now_mono + self._batch_policy.debounce_seconds
                    if self._batch_policy.max_wait_seconds is not None:
                        activate_at = min(
                            activate_at, first_at + self._batch_policy.max_wait_seconds
                        )
                    self._batch_windows[event.session_id] = (first_at, activate_at)
                    self._wake.set()
            else:
                await self.activate(session_id=event.session_id)
        return admission

    async def update_pending_input(
        self,
        *,
        session_id: str,
        event_id: str,
        content: str,
        content_blocks: tuple[ContentBlock, ...] | None = None,
    ) -> Event:
        await self.inspect(session_id=session_id)
        updated = await self.store.update_pending_input(
            session_id=session_id,
            event_id=event_id,
            content=content,
            content_blocks=content_blocks,
        )
        await self._notify_session_state(session_id)
        return updated

    async def delete_pending_input(self, *, session_id: str, event_id: str) -> Event:
        await self.inspect(session_id=session_id)
        deleted = await self.store.delete_pending_input(
            session_id=session_id,
            event_id=event_id,
        )
        await self._notify_session_state(session_id)
        return deleted

    async def submit_response(
        self,
        *,
        session_id: str,
        response: Report,
        response_id: str | None = None,
    ) -> ResponseAdmission:
        await self.inspect(session_id=session_id)
        admission = await self.store.admit_response(
            session_id=session_id,
            response=response,
            response_id=response_id,
        )
        if admission.created:
            await self._notify_session_state(session_id)
        await self.activate(session_id=session_id)
        return admission

    async def submit_tool_result(
        self,
        *,
        session_id: str,
        call_id: str,
        result: Json,
        outcome: str = "succeeded",
        response_id: str | None = None,
    ) -> ResponseAdmission:
        return await self.submit_response(
            session_id=session_id,
            response=ToolResponse(
                session_id=session_id,
                call_id=call_id,
                result=result,
                outcome=outcome,
            ),
            response_id=response_id,
        )

    async def cancel_session(
        self,
        *,
        session_id: str,
        reason: str = "Cancelled by user",
        timeout: float = 5.0,
    ) -> CancellationResult:
        """Gracefully cancel an active or waiting Session turn, idempotently."""
        nonblank(reason, "cancellation reason")
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("Cancellation timeout must be positive")
        await self.inspect(session_id=session_id)
        lock = self._cancel_locks.setdefault(session_id, asyncio.Lock())
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        async with lock:
            while True:
                active = self._active_executions.get(session_id)
                if active is not None:
                    execution_task, done_event = active
                    if not execution_task.done() or not done_event.is_set():
                        self._cancel_results.pop(session_id, None)
                        self._cancel_reasons[session_id] = reason
                        if not execution_task.done():
                            execution_task.cancel()
                        remaining = max(0.05, deadline - loop.time())
                        with suppress(TimeoutError):
                            await asyncio.wait_for(done_event.wait(), timeout=remaining)
                        worker = self._workers.get(session_id)
                        if worker is not None and not worker.done():
                            remaining = max(0.05, deadline - loop.time())
                            with suppress(asyncio.CancelledError, TimeoutError):
                                await asyncio.wait_for(asyncio.shield(worker), timeout=remaining)
                        recorded = self._cancel_results.pop(session_id, None)
                        if recorded is not None:
                            return recorded
                        if loop.time() >= deadline:
                            summary = await self.summarize_session(session_id=session_id)
                            return CancellationResult(
                                session_id=session_id,
                                cancelled=False,
                                execution_state=summary.execution_state,
                                event_id=None,
                            )
                        continue

                snapshot = await self.store.read_snapshot(session_id=session_id)
                if not snapshot.history:
                    raise SessionNotFoundError(f"Unknown Session: {session_id}")
                session = Session.replay(entry.event for entry in snapshot.history)
                if session.quiescent and not snapshot.pending_inputs:
                    return CancellationResult(
                        session_id=session_id,
                        cancelled=False,
                        execution_state="idle",
                        event_id=None,
                    )

                owner = new_id()
                if not await self.store.acquire_run(
                    session_id=session_id, owner=owner, lease_seconds=self.lease_seconds
                ):
                    if loop.time() >= deadline:
                        summary = await self.summarize_session(session_id=session_id)
                        return CancellationResult(
                            session_id=session_id,
                            cancelled=False,
                            execution_state=summary.execution_state,
                            event_id=None,
                        )
                    await asyncio.sleep(0.01)
                    continue

                try:
                    composition = self._session_composition(session)
                    result = await self._commit_cancellation(
                        session_id=session_id,
                        owner=owner,
                        reason=reason,
                        composition=composition,
                    )
                finally:
                    await self.store.release_run(session_id=session_id, owner=owner)
                await self._notify_session_state(session_id)
                return result

    async def _commit_cancellation(
        self,
        *,
        session_id: str,
        owner: str,
        reason: str,
        composition: Composition,
    ) -> CancellationResult:
        for _ in range(5):
            snapshot = await self.store.read_snapshot(session_id=session_id)
            if not snapshot.history:
                raise SessionNotFoundError(f"Unknown Session: {session_id}")
            session = Session.replay(entry.event for entry in snapshot.history)
            if session.quiescent and not snapshot.pending_inputs:
                await self.store.mark_idle(session_id=session_id, owner=owner)
                return CancellationResult(
                    session_id=session_id,
                    cancelled=False,
                    execution_state="idle",
                    event_id=None,
                )
            events = session.cancellation_events(reason=reason)
            consume_inputs = tuple(
                item.event_id
                for item in snapshot.pending_inputs
                if isinstance(item, UserInputEvent | ResumeRequestedEvent | ExternalInputEvent)
            )
            try:
                await self.store.append(
                    session_id=session_id,
                    owner=owner,
                    lease_seconds=self.lease_seconds,
                    expected_next_index=session.version,
                    events=events,
                    consume_inputs=consume_inputs,
                )
            except SessionVersionConflictError:
                continue
            await self.store.mark_idle(session_id=session_id, owner=owner)
            history = await self.store.read_history(session_id=session_id)
            by_id = {entry.event.event_id: entry for entry in history}
            for event in events:
                entry = by_id.get(event.event_id)
                if entry is not None:
                    await _observe_event(composition, entry, context=self._observation_context)
            cancel_event = next(event for event in events if isinstance(event, TurnCancelledEvent))
            return CancellationResult(
                session_id=session_id,
                cancelled=True,
                execution_state="idle",
                event_id=cancel_event.event_id,
            )
        raise SessionVersionConflictError("Could not commit turn cancellation after retries")

    async def run(self, *, session_id: str) -> None:
        await self._run_session(session_id=session_id, emit_state=True)

    async def _run_session(self, *, session_id: str, emit_state: bool) -> None:
        session = await self.inspect(session_id=session_id)
        composition = self._session_composition(session)
        owner = new_id()
        if not await self.store.acquire_run(
            session_id=session_id, owner=owner, lease_seconds=self.lease_seconds
        ):
            return
        done_event = asyncio.Event()
        execution_task: asyncio.Task[None] | None = None
        try:

            async def restore() -> Session:
                return await self.inspect(session_id=session_id)

            async def on_inputs_consumed() -> None:
                await self._notify_session_state(session_id)

            async def execute(context: object) -> None:
                execution = SessionExecution(
                    store=self.store,
                    tool_executions=self.tool_executions,
                    composition=composition,
                    restore=restore,
                    lease_seconds=self.lease_seconds,
                    observation_context=self._observation_context,
                    tool_runtime=self._tool_runtime,
                    ephemeral_emit=self._ephemeral_hub.emit,
                    on_inputs_consumed=on_inputs_consumed,
                )
                await execution.run(session_id, owner)

            async def run_wrapped() -> None:
                with (
                    _bind_observation_context(self._observation_context),
                    _bind_ephemeral_hub(self._ephemeral_hub),
                ):
                    await _invoke(
                        RunContext(session_id=session_id),
                        composition.wrappers["run"],
                        execute,
                    )

            execution_task = asyncio.create_task(run_wrapped())
            self._active_executions[session_id] = (execution_task, done_event)
            try:
                await execution_task
            except asyncio.CancelledError:
                reason = self._cancel_reasons.pop(session_id, None)
                if reason is None:
                    raise
                self._cancel_results[session_id] = await self._commit_cancellation(
                    session_id=session_id,
                    owner=owner,
                    reason=reason,
                    composition=composition,
                )
        finally:
            if execution_task is not None and self._active_executions.get(session_id) == (
                execution_task,
                done_event,
            ):
                self._active_executions.pop(session_id, None)
            await self.store.release_run(session_id=session_id, owner=owner)
            if emit_state:
                await self._notify_session_state(session_id)
            done_event.set()


def create_runtime(
    *,
    store: RuntimeStore,
    tool_executions: ToolExecutions,
    extensions: tuple[Extension, ...] = (),
    extension_specs: tuple[ExtensionSpec, ...] = (),
    extension_registry: ExtensionRegistry | None = None,
    default_session_config: SessionChoices | None = None,
    inbox_batch_policy: InboxBatchPolicy = _DEFAULT_INBOX_BATCH_POLICY,
) -> Runtime:
    return Runtime(
        store=store,
        tool_executions=tool_executions,
        extensions=extensions,
        extension_specs=extension_specs,
        extension_registry=extension_registry,
        default_session_config=default_session_config,
        inbox_batch_policy=inbox_batch_policy,
    )


def create_runtime_for_profile(
    *,
    store: RuntimeStore,
    tool_executions: ToolExecutions,
    profile: Profile,
    extensions: tuple[Extension, ...] = (),
    extension_specs: tuple[ExtensionSpec, ...] = (),
    extension_registry: ExtensionRegistry | None = None,
    inbox_batch_policy: InboxBatchPolicy = _DEFAULT_INBOX_BATCH_POLICY,
) -> Runtime:
    profile = revalidated(profile)
    return create_runtime(
        store=store,
        tool_executions=tool_executions,
        extensions=extensions,
        extension_specs=extension_specs,
        extension_registry=extension_registry,
        default_session_config=SessionChoices(
            system_prompt=profile.system_prompt, model=profile.model, tools=profile.tools
        ),
        inbox_batch_policy=inbox_batch_policy,
    )
