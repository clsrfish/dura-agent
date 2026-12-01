"""Configuration for builtin automatic backoff retry."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

DEFAULT_RETRYABLE_STATUS_CODES: tuple[int, ...] = (429, 500, 502, 503, 504, 529)


def _finite_float(value: float | int, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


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
        initial = _finite_float(self.initial_delay_seconds, "initial_delay_seconds")
        if initial <= 0:
            raise ValueError("initial_delay_seconds must be a positive finite number")
        maximum = _finite_float(self.max_delay_seconds, "max_delay_seconds")
        if maximum < initial:
            raise ValueError(
                "max_delay_seconds must be a finite number greater than or equal to "
                "initial_delay_seconds"
            )
        multiplier = _finite_float(self.multiplier, "multiplier")
        if multiplier < 1.0:
            raise ValueError("multiplier must be a finite number >= 1.0")
        for code in self.retryable_status_codes:
            if type(code) is not int or not (100 <= code <= 599):
                raise ValueError("retryable_status_codes must contain HTTP status codes (100-599)")
        if len(set(self.retryable_status_codes)) != len(self.retryable_status_codes):
            raise ValueError("retryable_status_codes must not contain duplicates")
        if not self.apply_to_model_calls and not self.apply_to_tool_calls:
            raise ValueError("Retry policy must apply to at least one of model calls or tool calls")
        object.__setattr__(self, "initial_delay_seconds", initial)
        object.__setattr__(self, "max_delay_seconds", maximum)
        object.__setattr__(self, "multiplier", multiplier)
        object.__setattr__(self, "retryable_status_codes", list(self.retryable_status_codes))
