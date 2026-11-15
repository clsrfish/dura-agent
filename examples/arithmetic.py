"""Local tool fixture shared by examples and integration tests."""

from dataclasses import dataclass

from duraagent.harness.extensions.api import (
    BoundTool,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
    ToolDefinition,
)


@dataclass(frozen=True)
class AddArguments:
    left: int
    right: int


@dataclass(frozen=True)
class ArithmeticConfig:
    pass


def register(registry: ExtensionRegistry) -> ExtensionSpec:
    registry.register("arithmetic", "1", ArithmeticConfig, lambda config: arithmetic())
    return ExtensionSpec(id="arithmetic", version="1")


async def add(arguments: AddArguments, *, session_id: str, call_id: str) -> int:
    return arguments.left + arguments.right


def arithmetic() -> Extension:
    return Extension(
        id="arithmetic",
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
