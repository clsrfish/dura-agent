"""Tool contracts shared by runtime, providers and extensions."""

from __future__ import annotations

import json
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from dura_agent.core.interaction import InputRequest

type ToolOutcome = Literal["succeeded", "failed", "unknown"]


class ToolCall(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_call_id: str
    name: str
    arguments: dict[str, JsonValue]


class ToolDefinition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str
    input_schema: dict[str, JsonValue]
    version: str = Field(default="1", min_length=1)
    execution: Literal["function", "input"] = "function"
    binding: dict[str, JsonValue] = Field(default_factory=dict)


class Tool[ArgumentsT: BaseModel](Protocol):
    """Typed authoring interface; the argument model defines both schema and validation."""

    @property
    def arguments_type(self) -> type[ArgumentsT]: ...

    @property
    def definition(self) -> ToolDefinition: ...

    async def invoke(self, arguments: ArgumentsT) -> JsonValue | InputRequest:
        """Input tools only construct requests, without side effects, and may be replayed."""
        ...


class BoundTool:
    """Bind a typed tool to a uniform JSON catalog entry and pin its definition.

    A heterogeneous catalog must not erase the argument/implementation relationship
    with Tool[BaseModel] or Any. A constructor closure preserves that relationship;
    invocation validates before calling, while events retain only the original JSON.
    """

    def __init__[ArgumentsT: BaseModel](self, tool: Tool[ArgumentsT]) -> None:
        arguments_type = tool.arguments_type
        self._definition = tool.definition.model_copy(deep=True)
        if self._definition.input_schema != arguments_type.model_json_schema():
            raise ValueError(
                f"tool schema does not match its arguments model: {self._definition.name}"
            )

        async def invoke(arguments: dict[str, JsonValue]) -> JsonValue | InputRequest:
            if (
                tool.definition != self._definition
                or tool.arguments_type is not arguments_type
                or arguments_type.model_json_schema() != self._definition.input_schema
            ):
                raise ToolExecutionError(
                    f"tool definition changed after binding: {self._definition.name}"
                )
            try:
                # JSON mode isolates validator mutations and supports JSON dates and enums.
                parsed = arguments_type.model_validate_json(json.dumps(arguments), strict=True)
            except ValidationError as error:
                raise ToolExecutionError(
                    f"invalid {self._definition.name} arguments: {error}"
                ) from error
            return await tool.invoke(parsed)

        self._invoke = invoke

    @property
    def definition(self) -> ToolDefinition:
        return self._definition.model_copy(deep=True)

    async def invoke(self, arguments: dict[str, JsonValue]) -> JsonValue | InputRequest:
        return await self._invoke(arguments)


class ToolCatalog(Protocol):
    """The execution layer's read-only view of the effective tool catalog."""

    def get(self, name: str) -> BoundTool: ...

    def definitions(self) -> tuple[ToolDefinition, ...]: ...


class ToolExecutionError(RuntimeError):
    pass


class ToolNotFoundError(LookupError):
    pass
