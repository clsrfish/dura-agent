"""Contract tests for builtin.retry classification and exponential backoff."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import pytest

from duraagent.harness.domain import (
    CallAttemptFailedEvent,
    CallStartedEvent,
    ModelCallRequestEvent,
    Session,
    SessionCreatedEvent,
)
from duraagent.harness.extensions.builtin.retry import (
    BackoffRetryInterceptor,
    RetryConfig,
    parse_retry_after,
)
from duraagent.harness.runtime import Continue, ExecutionPoint, Reject, Retry
from tests._support.spec import spec


def _point() -> ExecutionPoint:
    return ExecutionPoint(
        origin_id="builtin.retry",
        origin_version="0.1.0",
        hook="model_call",
        phase="on_error",
        point="on_error:builtin.retry",
    )


def _session_with_failures(prior_failures: int) -> tuple[Session, str]:
    call_id = "call-1"
    events = [
        SessionCreatedEvent(session_id="s1"),
        ModelCallRequestEvent(session_id="s1", call_id=call_id),
        CallStartedEvent(session_id="s1", call_id=call_id),
    ]
    for idx in range(prior_failures):
        events.append(
            CallAttemptFailedEvent(session_id="s1", call_id=call_id, reason=f"failure {idx + 1}")
        )
    return Session.replay(tuple(events)), call_id


class _FakeHTTPError(RuntimeError):
    def __init__(
        self,
        status_code: int,
        *,
        retry_after: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code
        self.retry_after = retry_after
        if headers is not None:
            self.headers = headers


@spec(
    given="Retry-After numbers, dates, or bad input",
    when="parsed",
    then="return seconds or None",
)
def test_parse_retry_after_handles_seconds_http_date_and_invalid_values():
    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    assert parse_retry_after("5", now=now) == 5.0
    assert parse_retry_after("2.5", now=now) == 2.5
    assert parse_retry_after(12, now=now) == 12.0
    assert parse_retry_after(timedelta(seconds=7), now=now) == 7.0
    future_date = format_datetime(now + timedelta(seconds=30), usegmt=True)
    assert parse_retry_after(future_date, now=now) == pytest.approx(30.0, abs=1.0)
    past_date = format_datetime(now - timedelta(seconds=10), usegmt=True)
    assert parse_retry_after(past_date, now=now) == 0.0
    assert parse_retry_after("not-a-date", now=now) is None
    assert parse_retry_after("-3", now=now) is None
    assert parse_retry_after("", now=now) is None


@spec(
    given="repeated 503 errors",
    when="backing off",
    then="cap delay and reject at max_attempts",
)
@pytest.mark.asyncio
async def test_backoff_policy_applies_exponential_backoff_and_max_attempts():
    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    interceptor = BackoffRetryInterceptor(
        RetryConfig(
            max_attempts=4,
            initial_delay_seconds=2.0,
            max_delay_seconds=5.0,
            multiplier=2.0,
        )
    )
    error = _FakeHTTPError(503)

    s0, call_id = _session_with_failures(0)
    d1 = await interceptor.intercept(s0, call_id, _point(), error=error, now=now)
    assert isinstance(d1, Retry)
    assert d1.retry_at == now + timedelta(seconds=2.0)

    s1, call_id = _session_with_failures(1)
    d2 = await interceptor.intercept(s1, call_id, _point(), error=error, now=now)
    assert isinstance(d2, Retry)
    assert d2.retry_at == now + timedelta(seconds=4.0)

    s2, call_id = _session_with_failures(2)
    d3 = await interceptor.intercept(s2, call_id, _point(), error=error, now=now)
    assert isinstance(d3, Retry)
    # 2 * 2^2 = 8.0, capped at max_delay_seconds=5.0
    assert d3.retry_at == now + timedelta(seconds=5.0)

    s3, call_id = _session_with_failures(3)
    d4 = await interceptor.intercept(s3, call_id, _point(), error=error, now=now)
    assert isinstance(d4, Reject)


@spec(
    given="429 errors with Retry-After",
    when="backing off",
    then="honor and cap the delay",
)
@pytest.mark.asyncio
async def test_backoff_policy_respects_retry_after_header_and_cap():
    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    interceptor = BackoffRetryInterceptor(
        RetryConfig(max_attempts=3, initial_delay_seconds=1.0, max_delay_seconds=30.0)
    )
    session, call_id = _session_with_failures(0)

    d_seconds = await interceptor.intercept(
        session, call_id, _point(), error=_FakeHTTPError(429, retry_after="12"), now=now
    )
    assert isinstance(d_seconds, Retry)
    assert d_seconds.retry_at == now + timedelta(seconds=12.0)

    d_capped = await interceptor.intercept(
        session,
        call_id,
        _point(),
        error=_FakeHTTPError(429, headers={"Retry-After": "120"}),
        now=now,
    )
    assert isinstance(d_capped, Retry)
    assert d_capped.retry_at == now + timedelta(seconds=30.0)


@spec(
    given="non-retryable 4xx errors",
    when="backing off",
    then="reject immediately",
)
@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
async def test_backoff_policy_marks_non_retryable_client_errors(status_code):
    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    interceptor = BackoffRetryInterceptor(RetryConfig())
    session, call_id = _session_with_failures(0)

    decision = await interceptor.intercept(
        session, call_id, _point(), error=_FakeHTTPError(status_code), now=now
    )
    assert isinstance(decision, Reject)


@spec(
    given="transport or unknown errors",
    when="backing off",
    then="retry transport and continue",
)
@pytest.mark.asyncio
async def test_backoff_policy_handles_transport_errors_and_defers_unknown_errors():
    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    interceptor = BackoffRetryInterceptor(RetryConfig(initial_delay_seconds=3.0))
    session, call_id = _session_with_failures(0)

    for error in (TimeoutError("timed out"), ConnectionError("reset")):
        decision = await interceptor.intercept(session, call_id, _point(), error=error, now=now)
        assert isinstance(decision, Retry)
        assert decision.retry_at == now + timedelta(seconds=3.0)

    assert isinstance(
        await interceptor.intercept(
            session, call_id, _point(), error=ValueError("bad input"), now=now
        ),
        Continue,
    )
