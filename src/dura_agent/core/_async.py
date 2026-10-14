from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)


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
