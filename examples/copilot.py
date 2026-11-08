"""Opt-in Copilot subscription example with a durable Session and one local tool."""

import argparse
import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from duraagent.harness.application import Continue, Reject, Wait, create_runtime
from duraagent.harness.application._contracts import CallContext
from duraagent.harness.domain import (
    Answer,
    ModelResult,
    ModelSettings,
    SessionChoices,
    ToolCallRequest,
)
from duraagent.harness.domain._validation import Json
from duraagent.harness.extensions import BoundTool, CallContributions, Extension, ToolDefinition
from duraagent.service.infrastructure.llm.providers.copilot import CopilotProvider
from duraagent.service.infrastructure.storage.sqlite import SqliteStore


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
        if not isinstance(request, ToolCallRequest):
            raise ValueError("Tool approval requires a Tool Call")
        answer = next(
            (
                fact
                for fact in context.facts
                if isinstance(fact, Answer) and fact.name == "approved"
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
        return Wait(facts=(question,), dependencies=(question.fact_id,))


def approved_arithmetic() -> Extension:
    return Extension(
        id="approved-arithmetic",
        version="1",
        tools=arithmetic().tools,
        tool_call=CallContributions(interceptors=(ToolApproval(),)),
    )


async def run(args):
    choices = SessionChoices(
        model=ModelSettings(name=args.model),
        system_prompt="Use the add tool for addition, then explain the result briefly.",
        tools=("add",),
    )
    store = SqliteStore(location=args.store, now=lambda: datetime.now(UTC))
    runtime = create_runtime(
        default_session_config=choices,
        provider=CopilotProvider(),
        store=store,
        tool_executions=store,
        extensions=(arithmetic(),),
    )
    await runtime.initialize()
    if args.message is not None:
        await runtime.submit_message(
            session_id=args.session, content=args.message, fact_id=args.input_id
        )
    await runtime.run(session_id=args.session)
    session = await runtime.restore(session_id=args.session)
    if session.next_request() is not None:
        raise RuntimeError(
            f"Session {args.session} has unfinished work; "
            "inspect its history before resuming or explicitly confirming an uncertain outcome"
        )
    result = next(
        (fact for fact in reversed(session.history) if isinstance(fact, ModelResult)), None
    )
    if result is None or result.outcome != "succeeded":
        raise RuntimeError(result.error if result is not None else "No model result")
    print(result.content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--login", action="store_true", help="Run interactive SDK authentication only"
    )
    parser.add_argument("--model", help="Explicit github_copilot/<model-id> from your account")
    parser.add_argument("--store", type=Path, default=Path(".local/copilot-example"))
    parser.add_argument("--session", default="copilot-example")
    parser.add_argument("--message", help="Omit to resume without admitting another input")
    parser.add_argument("--input-id", help="Stable identity when retrying input submission")
    args = parser.parse_args()
    if args.login:
        from litellm.llms.github_copilot.authenticator import Authenticator

        Authenticator().get_access_token()
        print("Copilot sign-in completed; credentials are managed by LiteLLM.")
        return
    if not args.model:
        parser.error("--model is required unless --login is used")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
