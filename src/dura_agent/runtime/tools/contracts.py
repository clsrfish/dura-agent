"""Executable tool ports and binding, separate from domain tool definitions."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Protocol

from pydantic import BaseModel, JsonValue, ValidationError

from dura_agent.core._validation import validate_value
from dura_agent.core.tools.contracts import ToolDefinition, ToolDispatch


class Tool[ArgumentsT: BaseModel](Protocol):
    """Typed authoring interface; the argument model defines schema and validation."""

    @property
    def arguments_type(self) -> type[ArgumentsT]: ...

    @property
    def definition(self) -> ToolDefinition: ...

    async def invoke(self, arguments: ArgumentsT) -> JsonValue: ...


class BoundTool:
    """Pin a typed implementation and validate JSON at the execution boundary."""

    def __init__[ArgumentsT: BaseModel](
        self,
        *,
        definition: ToolDefinition,
        arguments_type: type[ArgumentsT],
        handler: Callable[[ArgumentsT], Awaitable[JsonValue]] | None = None,
        prepare: Callable[[ArgumentsT], Awaitable[ToolDispatch]] | None = None,
    ) -> None:
        self._definition = definition.model_copy(deep=True)
        if self._definition.input_schema != arguments_type.model_json_schema():
            raise ValueError(
                f"tool schema does not match its arguments model: {self._definition.name}"
            )

        def parse(arguments: dict[str, JsonValue]) -> ArgumentsT:
            if arguments_type.model_json_schema() != self._definition.input_schema:
                raise ToolExecutionError(
                    f"tool definition changed after binding: {self._definition.name}"
                )
            try:
                return arguments_type.model_validate_json(json.dumps(arguments), strict=True)
            except ValidationError as error:
                raise ToolExecutionError(
                    f"invalid {self._definition.name} arguments: {error}"
                ) from error

        async def prepare_call(arguments: dict[str, JsonValue]) -> ToolDispatch:
            parsed = parse(arguments)
            if prepare is not None:
                return await prepare(parsed)
            return ToolDispatch(arguments=arguments)

        async def invoke(arguments: dict[str, JsonValue]) -> JsonValue:
            if handler is None:
                raise ToolNotFoundError(f"no tool handler registered: {self._definition.name}")
            result = await handler(parse(arguments))
            validate_value({}, result)
            return result

        self._prepare = prepare_call
        self._invoke = invoke
        self._has_handler = handler is not None

    @classmethod
    def from_tool[ArgumentsT: BaseModel](cls, tool: Tool[ArgumentsT]) -> BoundTool:
        arguments_type = tool.arguments_type
        definition = tool.definition.model_copy(deep=True)

        async def handler(arguments: ArgumentsT) -> JsonValue:
            if tool.definition != definition or tool.arguments_type is not arguments_type:
                raise ToolExecutionError(
                    f"tool definition changed after binding: {definition.name}"
                )
            return await tool.invoke(arguments)

        return BoundTool(definition=definition, arguments_type=arguments_type, handler=handler)

    @property
    def definition(self) -> ToolDefinition:
        return self._definition.model_copy(deep=True)

    @property
    def has_handler(self) -> bool:
        return self._has_handler

    async def prepare(self, arguments: dict[str, JsonValue]) -> ToolDispatch:
        return await self._prepare(arguments)

    async def invoke(self, arguments: dict[str, JsonValue]) -> JsonValue:
        return await self._invoke(arguments)


class ToolCatalog(Protocol):
    def get(self, name: str) -> BoundTool: ...

    def definitions(self) -> tuple[ToolDefinition, ...]: ...


class ToolExecutionError(RuntimeError):
    pass


class ToolNotFoundError(LookupError):
    pass
