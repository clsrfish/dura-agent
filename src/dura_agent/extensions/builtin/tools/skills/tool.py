from __future__ import annotations

import json

from pydantic import JsonValue

from dura_agent.core.tools import ToolDefinition, ToolExecutionError
from dura_agent.extensions.builtin.tools.skills.catalog import SkillCatalog


class LoadSkillTool:
    def __init__(self, catalog: SkillCatalog) -> None:
        self._catalog = catalog
        self._definition = ToolDefinition(
            name="load_skill",
            version="2",
            description=(
                "Load a skill's pinned instructions and available resource paths. "
                "Use load_skill_resource to read an individual resource's content. "
                "Loading does not execute scripts or grant permissions. Available skills: "
                + json.dumps(catalog.manifest(), ensure_ascii=False, sort_keys=True)
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "enum": [item.name for item in catalog.definitions]},
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        )

    @property
    def definition(self) -> ToolDefinition:
        return self._definition

    async def invoke(self, arguments: dict[str, JsonValue]) -> JsonValue:
        name = arguments.get("name")
        if not isinstance(name, str) or set(arguments) != {"name"}:
            raise ToolExecutionError("load_skill requires exactly one string field 'name'")
        try:
            return self._catalog.get(name).to_tool_result()
        except LookupError as error:
            raise ToolExecutionError(str(error)) from error


def load_skill_tool(catalog: SkillCatalog) -> LoadSkillTool:
    return LoadSkillTool(catalog)


class LoadSkillResourceTool:
    def __init__(self, catalog: SkillCatalog) -> None:
        self._catalog = catalog
        self._definition = ToolDefinition(
            name="load_skill_resource",
            description=(
                "Load one pinned text resource by skill name and exact relative path. "
                "Use load_skill to discover available paths. "
                "Loading does not execute scripts or grant permissions."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "enum": [item.name for item in catalog.definitions]},
                    "path": {"type": "string", "minLength": 1},
                },
                "required": ["name", "path"],
                "additionalProperties": False,
            },
            binding={"skills": [item for item in catalog.manifest()]},
        )

    @property
    def definition(self) -> ToolDefinition:
        return self._definition

    async def invoke(self, arguments: dict[str, JsonValue]) -> JsonValue:
        name = arguments.get("name")
        path = arguments.get("path")
        if (
            not isinstance(name, str)
            or not isinstance(path, str)
            or not path
            or set(arguments) != {"name", "path"}
        ):
            raise ToolExecutionError(
                "load_skill_resource requires string fields 'name' and nonempty 'path'"
            )
        try:
            skill = self._catalog.get(name)
        except LookupError as error:
            raise ToolExecutionError(str(error)) from error
        for resource in skill.resources:
            if resource.path == path:
                return {
                    "name": skill.name,
                    "version": skill.version,
                    "path": resource.path,
                    "content": resource.content,
                }
        raise ToolExecutionError(f"skill resource not found: {name}/{path}")


def load_skill_resource_tool(catalog: SkillCatalog) -> LoadSkillResourceTool:
    return LoadSkillResourceTool(catalog)
