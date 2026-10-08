"""Tool contracts shared by runtime, providers and extensions."""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from dura_agent.core.interaction import InputRequest


class ToolDefinition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str
    input_schema: dict[str, JsonValue]
    version: str = Field(default="1", min_length=1)
    execution: Literal["function", "input"] = "function"
    binding: dict[str, JsonValue] = Field(default_factory=dict)


class Tool(Protocol):
    @property
    def definition(self) -> ToolDefinition: ...

    async def invoke(self, arguments: dict[str, JsonValue]) -> JsonValue | InputRequest:
        """Input tools only construct requests, without side effects, and may be replayed."""
        ...


class ToolCatalog(Protocol):
    """The execution layer's read-only view of the effective tool catalog."""

    def get(self, name: str) -> Tool: ...

    def definitions(self) -> tuple[ToolDefinition, ...]: ...


class ToolExecutionError(RuntimeError):
    pass


class ToolNotFoundError(LookupError):
    pass
