from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar

logger = logging.getLogger(__name__)

_deadline: ContextVar[tuple[asyncio.Task[object], asyncio.Timeout] | None] = ContextVar(
    "business_deadline", default=None
)
_side_effect_timeout: ContextVar[float] = ContextVar("side_effect_timeout", default=5.0)


@asynccontextmanager
async def business_deadline(timeout_seconds: float) -> AsyncIterator[None]:
    """Bound execution while excluding separately bounded, best-effort side effects."""
    task = asyncio.current_task()
    assert task is not None
    async with asyncio.timeout(timeout_seconds) as deadline:
        token = _deadline.set((task, deadline))
        timeout_token = _side_effect_timeout.set(min(timeout_seconds, 5.0))
        try:
            yield
            when = deadline.when()
            if deadline.expired() or (
                when is not None and asyncio.get_running_loop().time() >= when
            ):
                raise TimeoutError("operation timed out")
        finally:
            _side_effect_timeout.reset(timeout_token)
            _deadline.reset(token)


@contextmanager
def _pause_deadline() -> Iterator[None]:
    active = _deadline.get()
    deadline = active[1] if active is not None and active[0] is asyncio.current_task() else None
    remaining = None
    if deadline is not None and not deadline.expired():
        when = deadline.when()
        if when is not None:
            remaining = max(0, when - asyncio.get_running_loop().time())
            deadline.reschedule(None)
    try:
        yield
    finally:
        if remaining is not None:
            assert deadline is not None
            deadline.reschedule(asyncio.get_running_loop().time() + remaining)


@asynccontextmanager
async def best_effort(label: str, *, timeout_seconds: float | None = None) -> AsyncIterator[None]:
    """Log side-effect failures without masking caller cancellation or consuming execution time.

    Use around a wrapper's own instrumentation, never around call_next.
    The block stays in the invocation task so context-variable scopes remain valid.
    """
    task = asyncio.current_task()
    assert task is not None
    cancellation_count = task.cancelling()
    timeout = _side_effect_timeout.get() if timeout_seconds is None else timeout_seconds
    try:
        with _pause_deadline():
            async with asyncio.timeout(timeout) as deadline:
                yield
                when = deadline.when()
                if deadline.expired() or (
                    when is not None and asyncio.get_running_loop().time() >= when
                ):
                    raise TimeoutError("side effect timed out")
    except asyncio.CancelledError:
        if task.cancelling() > cancellation_count:
            raise
        logger.warning("%s cancelled itself", label)
    except Exception:
        logger.exception("%s failed", label)


async def wait_until_done[ResultT](
    task: asyncio.Future[ResultT],
) -> asyncio.CancelledError | None:
    """Join without interrupting cleanup; the caller must re-raise returned cancellation."""

    async def wait() -> None:
        await asyncio.wait((task,))

    waiter = asyncio.create_task(wait())
    cancellation = None
    while not waiter.done():
        try:
            await asyncio.shield(waiter)
        except asyncio.CancelledError as error:
            cancellation = error
    waiter.result()
    return cancellation


async def cancel_and_join(*tasks: asyncio.Task[object]) -> None:
    cancelled = [task for task in tasks if not task.done()]
    for task in cancelled:
        task.cancel()
    results = asyncio.gather(*tasks, return_exceptions=True)
    cancellation = await wait_until_done(results)
    for task, result in zip(tasks, results.result(), strict=True):
        if task in cancelled and isinstance(result, Exception):
            logger.error(
                "callback failed during cancellation cleanup",
                exc_info=(type(result), result, result.__traceback__),
            )
    if cancellation is not None:
        raise cancellation
