"""Opt-in built-in tools, contributed through the same path as application tools."""

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from dura_agent.core.profile import ResourceDocument
from dura_agent.extensions.builtin.tools.echo import echo_tool
from dura_agent.extensions.builtin.tools.skills import (
    LoadSkillResourceTool,
    LoadSkillTool,
    SkillCatalog,
)
from dura_agent.extensions.contracts import Extension
from dura_agent.runtime.tools import BoundTool


class BuiltinToolsConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: list[str] = Field(default_factory=list)
    skills: list[ResourceDocument] = Field(default_factory=list)


def built_in_tool_names() -> tuple[str, ...]:
    return ("echo",)


def built_in_tools(enabled: Sequence[str] = ()) -> tuple[BoundTool, ...]:
    selected = set(enabled)
    unknown = selected.difference(built_in_tool_names())
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"unknown built-in tools: {names}")
    tools: list[BoundTool] = []
    if "echo" in selected:
        tools.append(echo_tool())
    return tuple(tools)


def builtin_tools_extension(
    *,
    enabled: Sequence[str] = (),
    skills: Sequence[ResourceDocument] = (),
) -> Extension:
    tools = list(built_in_tools(enabled))
    catalog = SkillCatalog.from_resources(skills)
    if catalog.definitions:
        tools.extend(
            (
                BoundTool.from_tool(LoadSkillTool(catalog)),
                BoundTool.from_tool(LoadSkillResourceTool(catalog)),
            )
        )
    return Extension(id="builtin_tools", version="1", tools=tuple(tools))
