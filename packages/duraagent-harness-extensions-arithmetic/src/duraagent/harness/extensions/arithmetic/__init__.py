"""Arithmetic tools with optional explicit approval before tool execution."""

from dataclasses import dataclass

from duraagent.harness.domain import AnswerEvent, ToolCallRequestEvent
from duraagent.harness.extensions.api import (
    BoundTool,
    CallContributions,
    Extension,
    Json,
    ToolDefinition,
)
from duraagent.harness.runtime import CallContext, Continue, Reject, Wait


@dataclass(frozen=True)
class AddArguments:
    left: int
    right: int


async def add(arguments: AddArguments) -> int:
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


class ToolApproval:
    id = "tool-approval"
    version = "1"
    phases: tuple[str, ...] = ("before",)

    def __init__(self) -> None:
        self.binding: dict[str, Json] = {}

    async def intercept(self, context: CallContext) -> Continue | Reject | Wait:
        request = context.request
        if not isinstance(request, ToolCallRequestEvent):
            raise ValueError("Tool approval requires a Tool Call")
        answer = next(
            (
                event
                for event in context.events
                if isinstance(event, AnswerEvent) and event.name == "approved"
            ),
            None,
        )
        if answer is not None:
            if answer.value is True:
                return Continue()
            return Reject(
                reason="Tool execution was not approved"
                if answer.value is False
                else "Approval requires a JSON boolean: true or false"
            )
        question = context.question(
            "tool-approval",
            {
                "prompt": "Allow this tool call?",
                "tool": request.name,
                "arguments": request.arguments,
            },
            answer_kind="approved",
            answer_version=1,
        )
        return Wait(events=(question,), dependencies=(question.event_id,))


def approved_arithmetic() -> Extension:
    return Extension(
        id="approved-arithmetic",
        version="1",
        tools=arithmetic().tools,
        tool_call=CallContributions(interceptors=(ToolApproval(),)),
    )
