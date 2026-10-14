"""Bounded, detached observation, separate from the control pipeline.

Callbacks run in the invocation task to retain context-variable scopes. Their
cooperative deadlines do not consume the business deadline. Synchronous callbacks
and exporters must not block the event loop; asyncio cannot preempt them.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from copy import deepcopy

from dura_agent.core.execution import LifecycleObserver

logger = logging.getLogger(__name__)

_deadline: ContextVar[tuple[asyncio.Task[object], asyncio.Timeout] | None] = ContextVar(
    "business_deadline", default=None
)
_observation_timeout: ContextVar[float] = ContextVar("observation_timeout", default=5.0)


@asynccontextmanager
async def business_deadline(timeout_seconds: float) -> AsyncIterator[None]:
    """Bound business work, allowing observation to suspend its remaining budget."""
    task = asyncio.current_task()
    assert task is not None
    async with asyncio.timeout(timeout_seconds) as deadline:
        token = _deadline.set((task, deadline))
        observation_token = _observation_timeout.set(min(timeout_seconds, 5.0))
        try:
            yield
            when = deadline.when()
            if deadline.expired() or (
                when is not None and asyncio.get_running_loop().time() >= when
            ):
                raise TimeoutError("operation timed out")
        finally:
            _observation_timeout.reset(observation_token)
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


async def _notify(
    callback: Callable[..., Awaitable[None]] | None,
    phase: str,
    timeout_seconds: float,
    *args: object,
) -> bool:
    if callback is None:
        return True
    task = asyncio.current_task()
    assert task is not None
    cancellation_count = task.cancelling()
    try:
        with _pause_deadline():
            async with asyncio.timeout(timeout_seconds) as deadline:
                await callback(*(deepcopy(arg) for arg in args))
                if deadline.expired():
                    raise TimeoutError("observer callback timed out")
    except asyncio.CancelledError:
        if task.cancelling() > cancellation_count:
            raise
        logger.warning("lifecycle observer callback cancelled itself during %s", phase)
    except Exception:
        logger.exception("lifecycle observer callback failed during %s", phase)
    else:
        return True
    return False


async def observe[ContextT, ResultT](
    callback: Callable[[], Awaitable[ResultT]],
    *,
    context: ContextT,
    observers: Sequence[LifecycleObserver[ContextT, ResultT]],
    timeout_seconds: float | None = None,
) -> ResultT:
    """Observe a logical call without giving observers control of its inputs/result."""
    timeout = _observation_timeout.get() if timeout_seconds is None else timeout_seconds
    active: list[LifecycleObserver[ContextT, ResultT]] = []

    async def cleanup(observer: LifecycleObserver[ContextT, ResultT]) -> None:
        await _notify(observer.cancelled, "cancelled", timeout, context)

    try:
        for observer in observers:
            active.append(observer)
            if not await _notify(observer.started, "started", timeout, context):
                await cleanup(observer)
                active.pop()
        try:
            result = await callback()
        except Exception as error:
            while active:
                observer = active[-1]
                if not await _notify(observer.failed, "failed", timeout, context, error):
                    await cleanup(observer)
                active.pop()
            raise
        while active:
            observer = active[-1]
            if not await _notify(observer.completed, "completed", timeout, context, result):
                await cleanup(observer)
            active.pop()
        return result
    except asyncio.CancelledError as original:
        cancellation = None
        while active:
            try:
                await cleanup(active.pop())
            except asyncio.CancelledError as error:
                cancellation = error
        if cancellation is not None:
            raise cancellation from original
        raise
