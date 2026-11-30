"""Configuration for builtin context compaction."""

from __future__ import annotations

import math
from dataclasses import dataclass

DEFAULT_SUMMARY_PROMPT = (
    "Summarize the following conversation history concisely and accurately so work can continue "
    "without losing important decisions, facts, file paths, tool outcomes, or open tasks. "
    "Return plain text only."
)


@dataclass(frozen=True, kw_only=True)
class CompactionConfig:
    trigger_ratio: float = 0.8
    keep_recent_events: int = 4
    chars_per_token: int = 4
    max_context_tokens: int | None = None
    summary_prompt: str = DEFAULT_SUMMARY_PROMPT

    def __post_init__(self) -> None:
        if (
            type(self.trigger_ratio) is bool
            or not isinstance(self.trigger_ratio, int | float)
            or not math.isfinite(self.trigger_ratio)
            or not (0.0 < float(self.trigger_ratio) <= 1.0)
        ):
            raise ValueError("trigger_ratio must be a finite number in (0, 1]")
        if type(self.keep_recent_events) is not int or self.keep_recent_events < 1:
            raise ValueError("keep_recent_events must be a positive integer")
        if type(self.chars_per_token) is not int or self.chars_per_token < 1:
            raise ValueError("chars_per_token must be a positive integer")
        if self.max_context_tokens is not None and (
            type(self.max_context_tokens) is not int or self.max_context_tokens < 1
        ):
            raise ValueError("max_context_tokens must be a positive integer or None")
        if not isinstance(self.summary_prompt, str) or not self.summary_prompt.strip():
            raise ValueError("summary_prompt must be non-blank text")
        object.__setattr__(self, "trigger_ratio", float(self.trigger_ratio))
