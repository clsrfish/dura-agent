"""Sub-agent orchestration manager, tools, crash recovery, and lifecycle hooks."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, replace
from typing import Literal

from duraagent.harness.domain._validation import Json, finite_json
from duraagent.harness.extensions.api import (
    BoundTool,
    ToolContext,
    ToolDefinition,
    ToolRuntimeHandle,
)
from duraagent.harness.runtime import (
    SessionNotFoundError,
    current_observation_context,
    current_runtime_handle,
)

from ._config import SUBAGENT_METADATA_KEY, SubagentsConfig
from ._correlation import (
    SubagentLink,
    SubagentStatus,
    build_outcome_event,
    classify_child_status,
    derive_child_session_id,
    derive_initial_message_event_id,
    derive_outcome_event_id,
    is_outcome_delivered,
    session_depth,
)
from ._isolation import (
    VALID_ISOLATION_MODES,
    IsolationMode,
    cleanup_isolated_workspace,
    prepare_isolated_workspace,
)

logger = logging.getLogger(__name__)

# Process-local index mapping Runtime observation ID -> started manager so transient
# per-Session extension reconstructions delegate background watchers to the host lifecycle.
_ACTIVE_MANAGERS: dict[str, _SubagentManager] = {}


@dataclass(frozen=True)
class SpawnSubagentArguments:
    prompt: str
    name: str | None = None
    system_prompt: str | None = None
    model: str | None = None
    isolation: IsolationMode | None = None
    metadata: dict[str, Json] | None = None


@dataclass(frozen=True)
class GetSubagentStatusArguments:
    child_session_id: str


@dataclass(frozen=True)
class CleanupSubagentWorkspaceArguments:
    child_session_id: str


@dataclass(frozen=True)
class ListSubagentsArguments:
    status: Literal["running", "idle", "waiting", "completed", "failed"] | None = None


def _require_runtime(context: ToolContext) -> ToolRuntimeHandle:
    if context.runtime is None:
        raise RuntimeError("Subagent tools require a Runtime handle in ToolContext")
    return context.runtime


class _SubagentManager:
    """Process-local coordinator for spawning, watching, and recovering child Sessions."""

    def __init__(self, config: SubagentsConfig) -> None:
        self._config = config
        self._runtime: ToolRuntimeHandle | None = None
        self._runtime_id: str | None = None
        self._watchers: dict[str, asyncio.Task[None]] = {}
        self._recovery_task: asyncio.Task[None] | None = None
        self._spawn_lock = asyncio.Lock()
        self._started = False
        self._stopped = False

    def _active_coordinator(self) -> _SubagentManager:
        obs = current_observation_context()
        if obs is not None:
            manager = _ACTIVE_MANAGERS.get(obs.runtime_id)
            if manager is not None:
                return manager
        return self

    async def start(self) -> None:
        self._stopped = False
        self._started = True
        handle = current_runtime_handle()
        self._runtime = handle
        obs = current_observation_context()
        if obs is not None:
            self._runtime_id = obs.runtime_id
            _ACTIVE_MANAGERS[obs.runtime_id] = self
        if handle is not None:
            self._recovery_task = asyncio.create_task(self._recover_children(handle))
            self._recovery_task.add_done_callback(self._log_task_error)

    async def stop(self) -> None:
        self._stopped = True
        self._started = False
        if self._runtime_id is not None:
            if _ACTIVE_MANAGERS.get(self._runtime_id) is self:
                _ACTIVE_MANAGERS.pop(self._runtime_id, None)
            self._runtime_id = None
        tasks: list[asyncio.Task[None]] = list(self._watchers.values())
        if self._recovery_task is not None:
            tasks.append(self._recovery_task)
            self._recovery_task = None
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._watchers.clear()
        self._runtime = None

    @staticmethod
    def _log_task_error(task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.exception("Subagent background task failed", exc_info=exc)

    def _ensure_watcher(
        self,
        handle: ToolRuntimeHandle,
        child_session_id: str,
        link: SubagentLink,
    ) -> None:
        if not self._started or self._stopped:
            return
        existing = self._watchers.get(child_session_id)
        if existing is not None and not existing.done():
            return
        task = asyncio.create_task(self._watch_child(handle, child_session_id, link))

        def _cleanup(completed: asyncio.Task[None]) -> None:
            if self._watchers.get(child_session_id) is completed:
                self._watchers.pop(child_session_id, None)
            self._log_task_error(completed)

        task.add_done_callback(_cleanup)
        self._watchers[child_session_id] = task

    async def _recover_children(self, handle: ToolRuntimeHandle) -> None:
        try:
            session_ids = await handle.list_sessions()
        except Exception:
            logger.exception("Failed to list sessions during subagent recovery")
            return
        for session_id in session_ids:
            if self._stopped:
                return
            try:
                session, pending = await handle.inspect_state(session_id=session_id)
            except SessionNotFoundError:
                continue
            except Exception:
                logger.exception("Failed to inspect session %s during recovery", session_id)
                continue
            link = SubagentLink.from_session_metadata(session.metadata)
            if link is None:
                continue
            try:
                parent_session, parent_pending = await handle.inspect_state(
                    session_id=link.parent_session_id
                )
            except SessionNotFoundError:
                continue
            except Exception:
                logger.exception(
                    "Failed to inspect parent session %s during recovery",
                    link.parent_session_id,
                )
                continue
            outcome_id = derive_outcome_event_id(link.parent_session_id, session_id)
            if is_outcome_delivered(parent_session, parent_pending, outcome_event_id=outcome_id):
                continue
            self._ensure_watcher(handle, session_id, link)
            activation = await handle.inspect_activation(session_id=session_id)
            status = classify_child_status(session, pending, activation, link=link)
            if status.status == "running" and activation.state != "active":
                try:
                    await handle.activate(session_id=session_id)
                except Exception:
                    logger.exception("Failed to activate recovered child session %s", session_id)

    async def _watch_child(
        self,
        handle: ToolRuntimeHandle,
        child_session_id: str,
        link: SubagentLink,
    ) -> None:
        while not self._stopped:
            worker_error: Exception | None = None
            try:
                await handle.wait_idle(session_id=child_session_id)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                worker_error = error
            if self._stopped:
                return
            try:
                session, pending = await handle.inspect_state(session_id=child_session_id)
                activation = await handle.inspect_activation(session_id=child_session_id)
            except SessionNotFoundError:
                return
            status = classify_child_status(session, pending, activation, link=link)
            if worker_error is not None and status.status == "idle":
                status = SubagentStatus(
                    child_session_id=child_session_id,
                    parent_session_id=link.parent_session_id,
                    spawn_call_id=link.spawn_call_id,
                    depth=link.depth,
                    name=link.name,
                    status="failed",
                    error=str(worker_error) or type(worker_error).__name__,
                )
            if status.status in ("completed", "failed"):
                await self._deliver_outcome(handle, status)
                if self._config.cleanup_on_complete and link.isolation is not None:
                    try:
                        await cleanup_isolated_workspace(link.isolation)
                    except Exception:
                        logger.exception(
                            "Failed to clean up isolated workspace for subagent %s",
                            child_session_id,
                        )
                return
            await asyncio.sleep(self._config.poll_interval_seconds)

    async def _deliver_outcome(
        self,
        handle: ToolRuntimeHandle,
        status: SubagentStatus,
    ) -> None:
        event = build_outcome_event(status)
        try:
            parent_session, parent_pending = await handle.inspect_state(
                session_id=status.parent_session_id
            )
        except SessionNotFoundError:
            logger.warning(
                "Parent session %s no longer exists; dropping subagent %s outcome",
                status.parent_session_id,
                status.child_session_id,
            )
            return
        if is_outcome_delivered(parent_session, parent_pending, outcome_event_id=event.event_id):
            return
        await handle.submit_event(event)

    async def _list_parent_children(
        self,
        handle: ToolRuntimeHandle,
        parent_session_id: str,
    ) -> list[SubagentStatus]:
        results: list[SubagentStatus] = []
        for session_id in await handle.list_sessions():
            try:
                session, pending = await handle.inspect_state(session_id=session_id)
            except SessionNotFoundError:
                continue
            link = SubagentLink.from_session_metadata(session.metadata)
            if link is None or link.parent_session_id != parent_session_id:
                continue
            activation = await handle.inspect_activation(session_id=session_id)
            results.append(classify_child_status(session, pending, activation, link=link))
        return results

    async def spawn_subagent(
        self,
        arguments: SpawnSubagentArguments,
        context: ToolContext,
    ) -> Json:
        handle = _require_runtime(context)
        if not arguments.prompt.strip():
            raise ValueError("Subagent prompt must not be blank")
        if arguments.name is not None and not arguments.name.strip():
            raise ValueError("Subagent name must not be blank when provided")
        if arguments.metadata is not None:
            if not isinstance(arguments.metadata, dict):
                raise ValueError("Subagent metadata must be a JSON object")
            finite_json(arguments.metadata)

        if arguments.isolation is not None and arguments.isolation not in VALID_ISOLATION_MODES:
            raise ValueError(
                f"Subagent isolation must be one of none, worktree, tempdir; "
                f"got {arguments.isolation!r}"
            )
        effective_isolation: IsolationMode = (
            arguments.isolation
            if arguments.isolation is not None
            else self._config.default_isolation
        )

        parent_depth = session_depth(context.session_metadata)
        child_depth = parent_depth + 1
        child_session_id = derive_child_session_id(context.session_id, context.call_id)
        initial_event_id = derive_initial_message_event_id(child_session_id)
        link = SubagentLink(
            parent_session_id=context.session_id,
            spawn_call_id=context.call_id,
            depth=child_depth,
            name=arguments.name,
        )
        coordinator = self._active_coordinator()

        async with coordinator._spawn_lock:
            existing_state: tuple[object, tuple[object, ...]] | None = None
            try:
                existing_session, existing_pending = await handle.inspect_state(
                    session_id=child_session_id
                )
                existing_state = (existing_session, existing_pending)
            except SessionNotFoundError:
                existing_state = None

            if existing_state is not None:
                existing_session, existing_pending = await handle.inspect_state(
                    session_id=child_session_id
                )
                existing_link = SubagentLink.from_session_metadata(existing_session.metadata)
                effective_link = existing_link if existing_link is not None else link
                already_prompted = any(
                    event.event_id == initial_event_id for event in existing_session.history
                ) or any(event.event_id == initial_event_id for event in existing_pending)
                if not already_prompted:
                    await handle.submit_message(
                        session_id=child_session_id,
                        content=arguments.prompt,
                        event_id=initial_event_id,
                    )
                coordinator._ensure_watcher(handle, child_session_id, effective_link)
                session_now, pending_now = await handle.inspect_state(session_id=child_session_id)
                activation_now = await handle.inspect_activation(session_id=child_session_id)
                status = classify_child_status(
                    session_now, pending_now, activation_now, link=effective_link
                )
                return {**status.to_json(), "reused": True}

            if child_depth > self._config.max_depth:
                raise ValueError(
                    f"Maximum subagent depth ({self._config.max_depth}) exceeded "
                    f"(current depth {parent_depth})"
                )

            children = await self._list_parent_children(handle, context.session_id)
            active_children = [
                child for child in children if child.status not in ("completed", "failed")
            ]
            if len(active_children) >= self._config.max_concurrent_children:
                raise ValueError(
                    f"Maximum concurrent subagents ({self._config.max_concurrent_children}) "
                    f"reached for session {context.session_id}"
                )

            child_config = context.session_config
            if arguments.model is not None:
                child_config = replace(
                    child_config,
                    model=replace(child_config.model, name=arguments.model),
                )
            if arguments.system_prompt is not None:
                child_config = replace(child_config, system_prompt=arguments.system_prompt)
            if self._config.default_max_operations_per_run is not None:
                child_config = replace(
                    child_config,
                    max_operations_per_run=self._config.default_max_operations_per_run,
                )

            child_extension_config: dict[str, dict[str, Json]] | None = None
            isolation_info = None
            if effective_isolation != "none":
                parent_session, _ = await handle.inspect_state(session_id=context.session_id)
                parent_ws_cfg: dict[str, Json] = {}
                for ext_req in parent_session.binding.extensions:
                    if ext_req.id == "workspace" and isinstance(ext_req.config, dict):
                        parent_ws_cfg = dict(ext_req.config)
                        break
                raw_source_root = parent_ws_cfg.get("root")
                source_root = raw_source_root if isinstance(raw_source_root, str) else None
                isolation_info = await prepare_isolated_workspace(
                    mode=effective_isolation,
                    child_session_id=child_session_id,
                    source_root=source_root,
                    base_dir=self._config.worktree_base_dir,
                )
                if isolation_info is not None:
                    child_extension_config = {
                        "workspace": {**parent_ws_cfg, "root": isolation_info.path}
                    }
                    link = replace(link, isolation=isolation_info)

            child_metadata: dict[str, Json] = (
                dict(arguments.metadata) if arguments.metadata is not None else {}
            )
            child_metadata["mode"] = "background"
            child_metadata[SUBAGENT_METADATA_KEY] = link.to_metadata()

            await handle.create_session(
                session_id=child_session_id,
                metadata=child_metadata,
                config=child_config,
                extension_config=child_extension_config,
                exist_ok=True,
            )
            await handle.submit_message(
                session_id=child_session_id,
                content=arguments.prompt,
                event_id=initial_event_id,
            )
            coordinator._ensure_watcher(handle, child_session_id, link)

            session_now, pending_now = await handle.inspect_state(session_id=child_session_id)
            activation_now = await handle.inspect_activation(session_id=child_session_id)
            status = classify_child_status(session_now, pending_now, activation_now, link=link)
            return {**status.to_json(), "reused": False}

    async def get_subagent_status(
        self,
        arguments: GetSubagentStatusArguments,
        context: ToolContext,
    ) -> Json:
        handle = _require_runtime(context)
        try:
            session, pending = await handle.inspect_state(session_id=arguments.child_session_id)
        except SessionNotFoundError as error:
            raise ValueError(f"Unknown subagent session: {arguments.child_session_id}") from error
        link = SubagentLink.from_session_metadata(session.metadata)
        if link is None or link.parent_session_id != context.session_id:
            raise ValueError(
                f"Session {arguments.child_session_id} is not a child of {context.session_id}"
            )
        activation = await handle.inspect_activation(session_id=arguments.child_session_id)
        return classify_child_status(session, pending, activation, link=link).to_json()

    async def list_subagents(
        self,
        arguments: ListSubagentsArguments,
        context: ToolContext,
    ) -> Json:
        handle = _require_runtime(context)
        children = await self._list_parent_children(handle, context.session_id)
        if arguments.status is not None:
            children = [child for child in children if child.status == arguments.status]
        return {"subagents": [child.to_json() for child in children]}

    async def cleanup_subagent_workspace(
        self,
        arguments: CleanupSubagentWorkspaceArguments,
        context: ToolContext,
    ) -> Json:
        handle = _require_runtime(context)
        try:
            session, pending = await handle.inspect_state(session_id=arguments.child_session_id)
        except SessionNotFoundError as error:
            raise ValueError(f"Unknown subagent session: {arguments.child_session_id}") from error
        link = SubagentLink.from_session_metadata(session.metadata)
        if link is None or link.parent_session_id != context.session_id:
            raise ValueError(
                f"Session {arguments.child_session_id} is not a child of {context.session_id}"
            )
        activation = await handle.inspect_activation(session_id=arguments.child_session_id)
        status = classify_child_status(session, pending, activation, link=link)
        if status.status not in ("completed", "failed", "idle"):
            raise ValueError(
                f"Cannot clean up workspace while subagent {arguments.child_session_id} is "
                f"{status.status!r}"
            )
        if link.isolation is None:
            return {"child_session_id": arguments.child_session_id, "cleaned": False}
        cleaned = await cleanup_isolated_workspace(link.isolation)
        return {
            "child_session_id": arguments.child_session_id,
            "cleaned": cleaned,
            "isolation": link.isolation.to_json(),
        }

    def tools(self) -> tuple[BoundTool[object], ...]:
        spawn_tool: BoundTool[SpawnSubagentArguments] = BoundTool(
            definition=ToolDefinition(
                name="spawn_subagent",
                description=(
                    "Spawn a durable child sub-agent Session to execute a task asynchronously. "
                    "When the child completes or fails, a durable ExternalInputEvent is delivered "
                    "back to this parent Session's Agent Inbox."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": "Task instructions for the child sub-agent.",
                        },
                        "name": {
                            "type": ["string", "null"],
                            "description": "Optional human-readable label for the sub-agent.",
                        },
                        "system_prompt": {
                            "type": ["string", "null"],
                            "description": "Optional system prompt override for the child Session.",
                        },
                        "model": {
                            "type": ["string", "null"],
                            "description": "Optional model selector for the child Session.",
                        },
                        "isolation": {
                            "type": ["string", "null"],
                            "enum": ["none", "worktree", "tempdir", None],
                            "description": (
                                "Optional workspace isolation mode: 'none' shares the parent "
                                "workspace, 'worktree' creates an isolated git worktree branch, "
                                "'tempdir' creates a clean temporary workspace directory."
                            ),
                        },
                        "metadata": {
                            "type": ["object", "null"],
                            "description": "Optional extra JSON metadata for the child Session.",
                        },
                    },
                    "required": ["prompt"],
                    "additionalProperties": False,
                },
            ),
            arguments_type=SpawnSubagentArguments,
            handler=self.spawn_subagent,
        )
        status_tool: BoundTool[GetSubagentStatusArguments] = BoundTool(
            definition=ToolDefinition(
                name="get_subagent_status",
                description=(
                    "Inspect the current status, latest output, or error of a child sub-agent "
                    "Session spawned by this Session."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "child_session_id": {
                            "type": "string",
                            "description": "Child Session ID returned by spawn_subagent.",
                        },
                    },
                    "required": ["child_session_id"],
                    "additionalProperties": False,
                },
            ),
            arguments_type=GetSubagentStatusArguments,
            handler=self.get_subagent_status,
        )
        list_tool: BoundTool[ListSubagentsArguments] = BoundTool(
            definition=ToolDefinition(
                name="list_subagents",
                description="List child sub-agent Sessions spawned by this Session.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "status": {
                            "type": ["string", "null"],
                            "enum": ["running", "idle", "waiting", "completed", "failed", None],
                            "description": "Optional status filter.",
                        },
                    },
                    "additionalProperties": False,
                },
            ),
            arguments_type=ListSubagentsArguments,
            handler=self.list_subagents,
        )
        cleanup_tool: BoundTool[CleanupSubagentWorkspaceArguments] = BoundTool(
            definition=ToolDefinition(
                name="cleanup_subagent_workspace",
                description=(
                    "Remove the isolated git worktree or temporary workspace directory created "
                    "for a finished child sub-agent Session."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "child_session_id": {
                            "type": "string",
                            "description": (
                                "Child Session ID whose isolated workspace should be removed."
                            ),
                        },
                    },
                    "required": ["child_session_id"],
                    "additionalProperties": False,
                },
            ),
            arguments_type=CleanupSubagentWorkspaceArguments,
            handler=self.cleanup_subagent_workspace,
        )
        return (spawn_tool, status_tool, list_tool, cleanup_tool)  # type: ignore[return-value]
