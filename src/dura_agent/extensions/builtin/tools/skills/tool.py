from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict, Field, JsonValue, create_model

from dura_agent.core.tools import ToolDefinition
from dura_agent.extensions.builtin.tools.skills.catalog import SkillCatalog
from dura_agent.runtime.tools import BoundTool, ToolExecutionError


class LoadSkillArguments(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str


class LoadSkillResourceArguments(LoadSkillArguments):
    path: str = Field(min_length=1)


def _skill_arguments[ArgumentsT: LoadSkillArguments](
    arguments_type: type[ArgumentsT], catalog: SkillCatalog
) -> type[ArgumentsT]:
    return create_model(
        arguments_type.__name__,
        __base__=arguments_type,
        name=(str, Field(json_schema_extra={"enum": [item.name for item in catalog.definitions]})),
    )


class LoadSkillTool:
    def __init__(self, catalog: SkillCatalog) -> None:
        self._catalog = catalog
        self._arguments_type = _skill_arguments(LoadSkillArguments, catalog)
        self._definition = ToolDefinition(
            name="load_skill",
            description=(
                "Load a skill's pinned instructions and available resource paths. "
                "Use load_skill_resource to read an individual resource's content. "
                "Loading does not execute scripts or grant permissions. Available skills: "
                + json.dumps(catalog.manifest(), ensure_ascii=False, sort_keys=True)
            ),
            input_schema=self._arguments_type.model_json_schema(),
        )

    @property
    def arguments_type(self) -> type[LoadSkillArguments]:
        return self._arguments_type

    @property
    def definition(self) -> ToolDefinition:
        return self._definition

    async def invoke(self, arguments: LoadSkillArguments) -> JsonValue:
        try:
            return self._catalog.get(arguments.name).to_tool_result()
        except LookupError as error:
            raise ToolExecutionError(str(error)) from error


def load_skill_tool(catalog: SkillCatalog) -> BoundTool:
    return BoundTool.from_tool(LoadSkillTool(catalog))


class LoadSkillResourceTool:
    def __init__(self, catalog: SkillCatalog) -> None:
        self._catalog = catalog
        self._arguments_type = _skill_arguments(LoadSkillResourceArguments, catalog)
        self._definition = ToolDefinition(
            name="load_skill_resource",
            description=(
                "Load one pinned text resource by skill name and exact relative path. "
                "Use load_skill to discover available paths. "
                "Loading does not execute scripts or grant permissions."
            ),
            input_schema=self._arguments_type.model_json_schema(),
            binding={"skills": [item for item in catalog.manifest()]},
        )

    @property
    def arguments_type(self) -> type[LoadSkillResourceArguments]:
        return self._arguments_type

    @property
    def definition(self) -> ToolDefinition:
        return self._definition

    async def invoke(self, arguments: LoadSkillResourceArguments) -> JsonValue:
        name, path = arguments.name, arguments.path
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


def load_skill_resource_tool(catalog: SkillCatalog) -> BoundTool:
    return BoundTool.from_tool(LoadSkillResourceTool(catalog))
