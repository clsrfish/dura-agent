"""Opt-in Copilot subscription example with a durable Session and one local tool."""

import argparse
import asyncio
from datetime import UTC, datetime
from pathlib import Path

from duraagent.harness.domain import (
    ModelResultEvent,
    ModelSettings,
    SessionChoices,
)
from duraagent.harness.extensions.arithmetic import arithmetic
from duraagent.harness.runtime import create_runtime
from duraagent.services.infrastructure.llm.providers.copilot import CopilotProvider
from duraagent.services.infrastructure.storage.sqlite import SqliteStore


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
            session_id=args.session, content=args.message, event_id=args.input_id
        )
    await runtime.run(session_id=args.session)
    session = await runtime.restore(session_id=args.session)
    if session.next_request() is not None:
        raise RuntimeError(
            f"Session {args.session} has unfinished work; "
            "inspect its history before resuming or explicitly confirming an uncertain outcome"
        )
    result = next(
        (event for event in reversed(session.history) if isinstance(event, ModelResultEvent)), None
    )
    if result is None or result.outcome != "succeeded":
        raise RuntimeError(result.error if result is not None else "No model result")
    print(result.content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--login", action="store_true", help="Run interactive Copilot authentication only"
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
