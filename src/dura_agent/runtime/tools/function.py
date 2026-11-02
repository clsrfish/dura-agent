from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from inspect import isawaitable

from pydantic import BaseModel, JsonValue

from dura_agent.core.tools.contracts import ToolDefinition
from dura_agent.runtime._async import cancel_and_join, wait_until_done

logger = logging.getLogger(__name__)

type ToolFunction[ArgumentsT: BaseModel] = Callable[
    [ArgumentsT],
    JsonValue | Awaitable[JsonValue],
]


class FunctionTool[ArgumentsT: BaseModel]:
    """Adapt a typed function to Tool; the outer BoundTool owns JSON argument validation."""

    def __init__(
        self,
        *,
        name: str,
        description: str,
        arguments_type: type[ArgumentsT],
        function: ToolFunction[ArgumentsT],
        version: str = "1",
        binding: dict[str, JsonValue] | None = None,
    ) -> None:
        self._arguments_type = arguments_type
        self._definition = ToolDefinition(
            name=name,
            description=description,
            input_schema=arguments_type.model_json_schema(),
            version=version,
            binding=binding if binding is not None else {},
        )
        self._function = function

    @property
    def arguments_type(self) -> type[ArgumentsT]:
        return self._arguments_type

    @property
    def definition(self) -> ToolDefinition:
        return self._definition

    async def invoke(self, arguments: ArgumentsT) -> JsonValue:
        # Cancellation cannot stop a side-effecting thread; join it before releasing the scope.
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
