from __future__ import annotations

from collections.abc import Sequence

from pydantic import JsonValue

from dura_agent.core.interaction import InputRequest
from dura_agent.core.tools.contracts import (
    Tool,
    ToolDefinition,
    ToolExecutionError,
    ToolNotFoundError,
)


class _SnapshotTool:
    def __init__(self, tool: Tool) -> None:
        self._tool = tool
        self._definition = tool.definition.model_copy(deep=True)

    @property
    def definition(self) -> ToolDefinition:
        return self._definition.model_copy(deep=True)

    async def invoke(self, arguments: dict[str, JsonValue]) -> JsonValue | InputRequest:
        if self._tool.definition != self._definition:
            raise ToolExecutionError(
                f"tool definition changed after runtime composition: {self._definition.name}"
            )
        return await self._tool.invoke(arguments)


class ToolRegistry:
    def __init__(self, tools: Sequence[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        self._frozen = False
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if self._frozen:
            raise ValueError("tool registry snapshot is frozen")
        name = tool.definition.name
        if name in self._tools:
            raise ValueError(f"tool already registered: {name}")
        self._tools[name] = tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as error:
            raise ToolNotFoundError(name) from error

    def definitions(self) -> tuple[ToolDefinition, ...]:
        return tuple(tool.definition for tool in self._tools.values())

    def snapshot(self) -> ToolRegistry:
        """Freeze the catalog and guard live implementations against definition changes."""
        snapshot = ToolRegistry(tuple(_SnapshotTool(tool) for tool in self._tools.values()))
        snapshot._frozen = True
        return snapshot
