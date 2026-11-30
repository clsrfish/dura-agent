"""Test-only local tool for execution, approval and recovery scenarios."""

from dataclasses import dataclass

from duraagent.harness.extensions.api import (
    BoundTool,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
    ToolContext,
    ToolDefinition,
)


@dataclass(frozen=True)
class AddArguments:
    left: int
    right: int


@dataclass(frozen=True)
class LocalToolsConfig:
    pass


def register(registry: ExtensionRegistry) -> ExtensionSpec:
    registry.register("test-local-tools", "1", LocalToolsConfig, lambda config: extension())
    return ExtensionSpec(id="test-local-tools", version="1")


async def add(arguments: AddArguments, context: ToolContext) -> int:
    return arguments.left + arguments.right


def extension() -> Extension:
    return Extension(
        id="test-local-tools",
        version="1",
        tools=(
            BoundTool(
                definition=ToolDefinition(
                    name="add",
                    description="Add two integers.",
                    input_schema={
                        "type": "object",
                        "properties": {"left": {"type": "integer"}, "right": {"type": "integer"}},
                        "required": ["left", "right"],
                        "additionalProperties": False,
                    },
                ),
                arguments_type=AddArguments,
                handler=add,
            ),
        ),
    )
