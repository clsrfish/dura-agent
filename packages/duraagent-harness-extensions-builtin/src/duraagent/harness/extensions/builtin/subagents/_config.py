"""Validated configuration for the builtin sub-agent orchestration extension."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from ._isolation import VALID_ISOLATION_MODES, IsolationMode

SUBAGENT_METADATA_KEY = "duraagent.subagent"
SUBAGENT_EVENT_SOURCE = "builtin.subagents"
SUBAGENT_COMPLETED_EVENT_NAME = "subagent.completed"
SUBAGENT_FAILED_EVENT_NAME = "subagent.failed"


@dataclass(frozen=True, kw_only=True)
class SubagentsConfig:
    """Bounds, polling, and workspace isolation configuration for sub-agent orchestration."""

    max_depth: int = 2
    max_concurrent_children: int = 8
    poll_interval_seconds: float = 0.05
    default_max_operations_per_run: int | None = None
    default_isolation: IsolationMode = "none"
    worktree_base_dir: str | None = None
    cleanup_on_complete: bool = False

    def __post_init__(self) -> None:
        if type(self.max_depth) is not int or self.max_depth < 1:
            raise ValueError("max_depth must be an integer >= 1")
        if type(self.max_concurrent_children) is not int or self.max_concurrent_children < 1:
            raise ValueError("max_concurrent_children must be an integer >= 1")
        if (
            type(self.poll_interval_seconds) not in (int, float)
            or not isfinite(self.poll_interval_seconds)
            or self.poll_interval_seconds <= 0
        ):
            raise ValueError("poll_interval_seconds must be a finite number > 0")
        object.__setattr__(self, "poll_interval_seconds", float(self.poll_interval_seconds))
        if self.default_max_operations_per_run is not None and (
            type(self.default_max_operations_per_run) is not int
            or self.default_max_operations_per_run < 1
        ):
            raise ValueError("default_max_operations_per_run must be None or an integer >= 1")
        if self.default_isolation not in VALID_ISOLATION_MODES:
            raise ValueError(
                "default_isolation must be one of none, worktree, tempdir; "
                f"got {self.default_isolation!r}"
            )
        if self.worktree_base_dir is not None and (
            not isinstance(self.worktree_base_dir, str)
            or not self.worktree_base_dir.strip()
            or "\0" in self.worktree_base_dir
        ):
            raise ValueError("worktree_base_dir must be a non-empty path string or None")
        if not isinstance(self.cleanup_on_complete, bool):
            raise ValueError("cleanup_on_complete must be a boolean")
