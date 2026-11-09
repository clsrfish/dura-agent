"""External inquiry tool definition and start preparation."""

from dataclasses import dataclass

from duraagent.harness.extensions.api import BoundTool, ToolDefinition
from duraagent.harness.runtime import ToolResultSpec


@dataclass(frozen=True)
class InquireArguments:
    prompt: str


async def _prepare_inquiry(arguments: InquireArguments) -> ToolResultSpec:
    return ToolResultSpec(
        result_schema={
            "type": "object",
            "properties": {"answer": {}},
            "required": ["answer"],
            "additionalProperties": False,
        },
    )


def inquire() -> BoundTool[InquireArguments]:
    return BoundTool(
        definition=ToolDefinition(
            name="inquire",
            description="Ask the user a question and receive a JSON answer.",
            input_schema={
                "type": "object",
                "properties": {"prompt": {"type": "string"}},
                "required": ["prompt"],
                "additionalProperties": False,
            },
        ),
        arguments_type=InquireArguments,
        prepare=_prepare_inquiry,
    )
