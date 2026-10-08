from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from inspect import isawaitable

from pydantic import JsonValue

from dura_agent.core.task_lifecycle import cancel_and_join, wait_until_done
from dura_agent.core.tools.contracts import ToolDefinition

logger = logging.getLogger(__name__)

type ToolFunction = Callable[
    [dict[str, JsonValue]],
    JsonValue | Awaitable[JsonValue],
]


class FunctionTool:
    def __init__(self, definition: ToolDefinition, function: ToolFunction) -> None:
        self._definition = definition
        self._function = function

    @property
    def definition(self) -> ToolDefinition:
        return self._definition

    async def invoke(self, arguments: dict[str, JsonValue]) -> JsonValue:
        worker = asyncio.create_task(asyncio.to_thread(self._function, arguments))
        cancellation = await wait_until_done(worker)
        try:
            result = worker.result()
        except Exception as error:
            if cancellation is None:
                raise
            logger.exception("tool function failed while cancellation was pending")
            raise cancellation from error
        if cancellation is not None:
            if isawaitable(result):
                await cancel_and_join(asyncio.ensure_future(result))
            raise cancellation
        if isawaitable(result):
            return await result
        return result
