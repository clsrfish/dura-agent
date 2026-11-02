from __future__ import annotations

from collections.abc import Sequence

from dura_agent.core.tools.contracts import ToolDefinition
from dura_agent.runtime.tools.contracts import (
    BoundTool,
    ToolNotFoundError,
)


class ToolRegistry:
    def __init__(self, tools: Sequence[BoundTool] = ()) -> None:
        self._tools: dict[str, BoundTool] = {}
        self._frozen = False
        for tool in tools:
            self.register(tool)

    def register(self, tool: BoundTool) -> None:
        if self._frozen:
            raise ValueError("tool registry snapshot is frozen")
        if not isinstance(tool, BoundTool):
            raise TypeError("tools must be bound with BoundTool before registration")
        name = tool.definition.name
        if name in self._tools:
            raise ValueError(f"tool already registered: {name}")
        self._tools[name] = tool

    def get(self, name: str) -> BoundTool:
        try:
            return self._tools[name]
        except KeyError as error:
            raise ToolNotFoundError(name) from error

    def definitions(self) -> tuple[ToolDefinition, ...]:
        return tuple(tool.definition for tool in self._tools.values())

    def snapshot(self) -> ToolRegistry:
        """Freeze membership; reusable BoundTool instances already pin and check definitions."""
        snapshot = ToolRegistry(tuple(self._tools.values()))
        snapshot._frozen = True
        return snapshot
