"""Configuration for builtin automatic backoff retry."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

DEFAULT_RETRYABLE_STATUS_CODES: tuple[int, ...] = (429, 500, 502, 503, 504, 529)


@dataclass(frozen=True, kw_only=True)
class RetryConfig:
    max_attempts: int = 3
    initial_delay_seconds: float = 1.0
    max_delay_seconds: float = 60.0
    multiplier: float = 2.0
    retryable_status_codes: list[int] = field(
        default_factory=lambda: list(DEFAULT_RETRYABLE_STATUS_CODES)
    )
    apply_to_model_calls: bool = True
    apply_to_tool_calls: bool = False

    def __post_init__(self) -> None:
        if type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        if (
            type(self.initial_delay_seconds) is bool
            or not isinstance(self.initial_delay_seconds, int | float)
            or not math.isfinite(self.initial_delay_seconds)
            or float(self.initial_delay_seconds) <= 0
        ):
            raise ValueError("initial_delay_seconds must be a positive finite number")
        if (
            type(self.max_delay_seconds) is bool
            or not isinstance(self.max_delay_seconds, int | float)
            or not math.isfinite(self.max_delay_seconds)
            or float(self.max_delay_seconds) < float(self.initial_delay_seconds)
        ):
            raise ValueError(
                "max_delay_seconds must be a finite number greater than or equal to "
                "initial_delay_seconds"
            )
        if (
            type(self.multiplier) is bool
            or not isinstance(self.multiplier, int | float)
            or not math.isfinite(self.multiplier)
            or float(self.multiplier) < 1.0
        ):
            raise ValueError("multiplier must be a finite number >= 1.0")
        if not isinstance(self.retryable_status_codes, list):
            raise ValueError("retryable_status_codes must be a list of HTTP status codes")
        for code in self.retryable_status_codes:
            if type(code) is not int or not (100 <= code <= 599):
                raise ValueError("retryable_status_codes must contain HTTP status codes (100-599)")
        if len(set(self.retryable_status_codes)) != len(self.retryable_status_codes):
            raise ValueError("retryable_status_codes must not contain duplicates")
        if (
            type(self.apply_to_model_calls) is not bool
            or type(self.apply_to_tool_calls) is not bool
        ):
            raise ValueError("apply_to_model_calls and apply_to_tool_calls must be booleans")
        if not self.apply_to_model_calls and not self.apply_to_tool_calls:
            raise ValueError("Retry policy must apply to at least one of model calls or tool calls")
        object.__setattr__(self, "initial_delay_seconds", float(self.initial_delay_seconds))
        object.__setattr__(self, "max_delay_seconds", float(self.max_delay_seconds))
        object.__setattr__(self, "multiplier", float(self.multiplier))
        object.__setattr__(self, "retryable_status_codes", list(self.retryable_status_codes))
