"""Transient-failure classification and exponential backoff retry policy."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime

from duraagent.harness.domain import CallAttemptFailedEvent, Session
from duraagent.harness.extensions.api import RetryPolicy
from duraagent.harness.runtime import RetryDecision

from ._config import RetryConfig


def parse_retry_after(value: object, *, now: datetime) -> float | None:
    """Parse a Retry-After header value (seconds, HTTP-date, timedelta, or datetime)."""
    if value is None:
        return None
    if isinstance(value, int | float) and not isinstance(value, bool):
        delay = float(value)
        return max(0.0, delay) if math.isfinite(delay) and delay >= 0.0 else None
    if isinstance(value, timedelta):
        delay = value.total_seconds()
        return max(0.0, delay) if math.isfinite(delay) else None
    if isinstance(value, datetime):
        target = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return max(0.0, (target - now).total_seconds())
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            delay = float(text)
        except ValueError:
            try:
                parsed = parsedate_to_datetime(text)
            except (TypeError, ValueError, OverflowError):
                return None
            target = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
            return max(0.0, (target - now).total_seconds())
        return max(0.0, delay) if math.isfinite(delay) and delay >= 0.0 else None
    return None


def _extract_status_code(error: Exception) -> int | None:
    for attr in ("status_code", "status"):
        value = getattr(error, attr, None)
        if type(value) is int:
            return value
    response = getattr(error, "response", None)
    if response is not None:
        for attr in ("status_code", "status"):
            value = getattr(response, attr, None)
            if type(value) is int:
                return value
    return None


def _lookup_header(headers: object, name: str) -> object | None:
    if not isinstance(headers, Mapping):
        return None
    target = name.casefold()
    for key, value in headers.items():
        if isinstance(key, str) and key.casefold() == target:
            return value
    return None


def _extract_retry_after(error: Exception, *, now: datetime) -> float | None:
    direct = getattr(error, "retry_after", None)
    parsed = parse_retry_after(direct, now=now)
    if parsed is not None:
        return parsed
    for source in (error, getattr(error, "response", None)):
        if source is None:
            continue
        header = _lookup_header(getattr(source, "headers", None), "retry-after")
        parsed = parse_retry_after(header, now=now)
        if parsed is not None:
            return parsed
    return None


def _is_transient_transport_error(error: Exception) -> bool:
    if isinstance(error, TimeoutError | ConnectionError):
        return True
    for cls in type(error).__mro__:
        module = cls.__module__
        name = cls.__name__
        if module.startswith("httpx") and name in {
            "TimeoutException",
            "ConnectError",
            "TransportError",
            "NetworkError",
            "RemoteProtocolError",
            "ProxyError",
        }:
            return True
        if module.startswith("aiohttp") and name in {
            "ClientError",
            "ServerTimeoutError",
            "ClientConnectionError",
        }:
            return True
    return False


def backoff_retry_policy(config: RetryConfig) -> RetryPolicy:
    """Create a Harness RetryPolicy for transient HTTP and transport failures."""
    retryable_codes = frozenset(config.retryable_status_codes)

    def classify(
        session: Session, call_id: str, error: Exception, now: datetime
    ) -> RetryDecision | None:
        status_code = _extract_status_code(error)
        if status_code is not None:
            if status_code not in retryable_codes:
                return RetryDecision(
                    retryable=False,
                    reason=f"Non-retryable HTTP {status_code}",
                )
            label = f"HTTP {status_code}"
        elif _is_transient_transport_error(error):
            label = type(error).__name__
        else:
            return None

        prior_failures = sum(
            1
            for event in session.history
            if isinstance(event, CallAttemptFailedEvent) and event.call_id == call_id
        )
        attempt = prior_failures + 1
        if attempt >= config.max_attempts:
            return RetryDecision(
                retryable=False,
                reason=f"{label} retry attempts exhausted ({attempt}/{config.max_attempts})",
            )

        exponential = min(
            config.max_delay_seconds,
            config.initial_delay_seconds * (config.multiplier ** (attempt - 1)),
        )
        retry_after = _extract_retry_after(error, now=now)
        delay = (
            min(config.max_delay_seconds, max(exponential, retry_after))
            if retry_after is not None
            else exponential
        )
        return RetryDecision(
            retryable=True,
            retry_at=now + timedelta(seconds=delay),
            reason=f"{label} backoff (attempt {attempt}/{config.max_attempts}, delay {delay:.2f}s)",
        )

    return classify
