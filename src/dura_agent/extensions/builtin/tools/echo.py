from __future__ import annotations

from typing import cast

from pydantic import JsonValue

from dura_agent.core.tools import Tool, ToolDefinition, ToolExecutionError
from dura_agent.core.tools.function import FunctionTool

ECHO_DEFINITION = ToolDefinition(
    name="echo",
    description="Return the input text as-is.",
    input_schema={
        "type": "object",
        "properties": {
            "text": {"type": "string"},
        },
        "required": ["text"],
    },
)


def echo_tool() -> Tool:
    return FunctionTool(
        definition=ECHO_DEFINITION,
        function=_echo,
    )


def _echo(arguments: dict[str, JsonValue]) -> JsonValue:
    value = arguments.get("text")
    if not isinstance(value, str):
        raise ToolExecutionError("echo tool requires string field 'text'")
    return cast(JsonValue, value)
