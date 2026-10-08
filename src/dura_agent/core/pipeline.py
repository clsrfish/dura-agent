from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

logger = logging.getLogger(__name__)

type PipelineHandler[ContextT, ResultT] = Callable[[ContextT], Awaitable[ResultT]]
type PipelineWrapper[ContextT, ResultT] = Callable[
    [ContextT, PipelineHandler[ContextT, ResultT]],
    Awaitable[ResultT],
]
type StartedObserver[ContextT] = Callable[[ContextT], Awaitable[None]]
type CompletedObserver[ContextT, ResultT] = Callable[
    [ContextT, ResultT],
    Awaitable[None],
]
type FailedObserver[ContextT] = Callable[
    [ContextT, Exception],
    Awaitable[None],
]


@dataclass(frozen=True, slots=True)
class LifecycleObserver[ContextT, ResultT]:
    started: StartedObserver[ContextT] | None = None
    completed: CompletedObserver[ContextT, ResultT] | None = None
    failed: FailedObserver[ContextT] | None = None
    cancelled: StartedObserver[ContextT] | None = None


def compose_pipeline[ContextT, ResultT](
    terminal: PipelineHandler[ContextT, ResultT],
    wrappers: Sequence[PipelineWrapper[ContextT, ResultT]],
) -> PipelineHandler[ContextT, ResultT]:
    handler = terminal
    for wrapper in reversed(wrappers):
        handler = _bind_wrapper(wrapper, handler)
    return handler


def observer_wrapper[ContextT, ResultT](
    observer: LifecycleObserver[ContextT, ResultT],
) -> PipelineWrapper[ContextT, ResultT]:
    async def wrapper(
        context: ContextT,
        call_next: PipelineHandler[ContextT, ResultT],
    ) -> ResultT:
        started = observer.started
        if started is not None:
            try:
                await started(context)
            except Exception:
                logger.exception("lifecycle observer callback failed during started")

        try:
            result = await call_next(context)
        except asyncio.CancelledError:
            if observer.cancelled is not None:
                try:
                    await observer.cancelled(context)
                except Exception:
                    logger.exception("lifecycle observer callback failed during cancelled")
            raise
        except Exception as error:
            failed = observer.failed
            if failed is not None:
                try:
                    await failed(context, error)
                except Exception:
                    logger.exception("lifecycle observer callback failed during failed")
            raise

        completed = observer.completed
        if completed is not None:
            try:
                await completed(context, result)
            except Exception:
                logger.exception("lifecycle observer callback failed during completed")
        return result

    return wrapper


def _bind_wrapper[ContextT, ResultT](
    wrapper: PipelineWrapper[ContextT, ResultT],
    call_next: PipelineHandler[ContextT, ResultT],
) -> PipelineHandler[ContextT, ResultT]:
    async def wrapped(context: ContextT) -> ResultT:
        return await wrapper(context, call_next)

    return wrapped
