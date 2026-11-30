"""Validated configuration for the builtin sub-agent orchestration extension."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

SUBAGENT_METADATA_KEY = "duraagent.subagent"
SUBAGENT_EVENT_SOURCE = "builtin.subagents"
SUBAGENT_COMPLETED_EVENT_NAME = "subagent.completed"
SUBAGENT_FAILED_EVENT_NAME = "subagent.failed"


@dataclass(frozen=True, kw_only=True)
class SubagentsConfig:
    """Bounds and polling configuration for sub-agent Session orchestration."""

    max_depth: int = 2
    max_concurrent_children: int = 8
    poll_interval_seconds: float = 0.05
    default_max_operations_per_run: int | None = None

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
