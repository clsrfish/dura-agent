"""Tool contracts shared by runtime, providers and extensions."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Literal, Protocol
from uuid import uuid4

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    field_validator,
)

from dura_agent.core._validation import (
    validate_actor,
    validate_receipt,
    validate_schema,
    validate_value,
)

type ToolOutcome = Literal["succeeded", "failed", "unknown"]


class ToolDispatch(BaseModel):
    """Delivery data for a tool call, persisted before any handler may execute it.

    arguments is the executor's payload, not a Core-defined UI or human-input schema.
    Receipt constraints are persisted so any worker can accept results atomically.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1)
    arguments: dict[str, JsonValue]
    result_schema: dict[str, JsonValue] = Field(default_factory=dict)
    allowed_actors: tuple[str, ...] = ()
    expires_at: AwareDatetime | None = None

    _schema = field_validator("result_schema")(validate_schema)

    @field_validator("arguments")
    @classmethod
    def validate_arguments(cls, arguments: dict[str, JsonValue]) -> dict[str, JsonValue]:
        json.dumps(arguments, allow_nan=False)
        return arguments

    @field_validator("allowed_actors")
    @classmethod
    def validate_actors(cls, actors: tuple[str, ...]) -> tuple[str, ...]:
        for actor in actors:
            validate_actor(actor)
        return actors

    def validate_result(
        self,
        value: JsonValue,
        *,
        actor_id: str,
        received_at: datetime,
        outcome: ToolOutcome = "succeeded",
    ) -> None:
        validate_receipt(
            actor_id=actor_id,
            allowed_actors=self.allowed_actors,
            expires_at=self.expires_at,
            received_at=received_at,
        )
        # Error details need not satisfy the successful result's schema.
        validate_value(self.result_schema if outcome == "succeeded" else {}, value)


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
    binding: dict[str, JsonValue] = Field(default_factory=dict)


class Tool[ArgumentsT: BaseModel](Protocol):
    """Typed authoring interface; the argument model defines both schema and validation."""

    @property
    def arguments_type(self) -> type[ArgumentsT]: ...

    @property
    def definition(self) -> ToolDefinition: ...

    async def invoke(self, arguments: ArgumentsT) -> JsonValue: ...


class BoundTool:
    """Bind a typed tool to a uniform JSON catalog entry and pin its definition.

    A heterogeneous catalog must not erase the argument/implementation relationship
    with Tool[BaseModel] or Any. A constructor closure preserves that relationship;
    invocation validates before calling, while events retain only the original JSON.
    """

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
                # JSON mode isolates validator mutations and supports JSON dates and enums.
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
        """Register a typed implementation as a handler, without changing the call protocol."""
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
        """Build a call's delivery data without executing the tool."""
        return await self._prepare(arguments)

    async def invoke(self, arguments: dict[str, JsonValue]) -> JsonValue:
        return await self._invoke(arguments)


class ToolCatalog(Protocol):
    """The execution layer's read-only view of the effective tool catalog."""

    def get(self, name: str) -> BoundTool: ...

    def definitions(self) -> tuple[ToolDefinition, ...]: ...


class ToolExecutionError(RuntimeError):
    pass


class ToolNotFoundError(LookupError):
    pass
