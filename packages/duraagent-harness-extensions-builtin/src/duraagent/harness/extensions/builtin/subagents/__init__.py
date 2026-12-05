"""Durable sub-agent and multi-session orchestration extension."""

from __future__ import annotations

from dataclasses import asdict

from duraagent.harness.extensions.api import (
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
)

from ._config import (
    SUBAGENT_COMPLETED_EVENT_NAME,
    SUBAGENT_EVENT_SOURCE,
    SUBAGENT_FAILED_EVENT_NAME,
    SUBAGENT_METADATA_KEY,
    SubagentsConfig,
)
from ._correlation import (
    SubagentLink,
    SubagentState,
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
    IsolationMode,
    WorkspaceIsolation,
    cleanup_isolated_workspace,
    prepare_isolated_workspace,
)
from ._orchestrator import _SubagentManager

__all__ = [
    "SUBAGENT_COMPLETED_EVENT_NAME",
    "SUBAGENT_EVENT_SOURCE",
    "SUBAGENT_FAILED_EVENT_NAME",
    "SUBAGENT_METADATA_KEY",
    "IsolationMode",
    "SubagentLink",
    "SubagentState",
    "SubagentStatus",
    "SubagentsConfig",
    "WorkspaceIsolation",
    "build_outcome_event",
    "classify_child_status",
    "cleanup_isolated_workspace",
    "derive_child_session_id",
    "derive_initial_message_event_id",
    "derive_outcome_event_id",
    "is_outcome_delivered",
    "prepare_isolated_workspace",
    "register",
    "session_depth",
    "subagents",
]


def subagents(config: SubagentsConfig | None = None) -> Extension:
    """Enable parent Sessions to spawn, monitor, and recover child sub-agent Sessions."""
    settings = SubagentsConfig() if config is None else config
    settings.__post_init__()
    manager = _SubagentManager(settings)
    return Extension(
        id="builtin.subagents",
        version="1",
        config=asdict(settings),
        tools=manager.tools(),
        start=manager.start,
        stop=manager.stop,
    )


def register(registry: ExtensionRegistry) -> ExtensionSpec:
    registry.register("builtin.subagents", "1", SubagentsConfig, subagents)
    return ExtensionSpec(id="builtin.subagents", version="1")
