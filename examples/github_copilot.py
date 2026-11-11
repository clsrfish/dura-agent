"""Opt-in GitHub Copilot example with a durable Session and one local tool."""

import argparse
import asyncio
from datetime import UTC, datetime
from pathlib import Path

from duraagent.harness.domain import (
    ModelResultEvent,
    ModelSettings,
    ResumeRequestedEvent,
    SessionChoices,
)
from duraagent.harness.extensions.arithmetic import arithmetic
from duraagent.harness.runtime import create_runtime
from duraagent.services.infrastructure.llm.providers.github_copilot import GitHubCopilotProvider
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
        provider=GitHubCopilotProvider(instance_id=args.provider_id),
        store=store,
        tool_executions=store,
        extensions=(arithmetic(),),
    )
    await runtime.initialize()
    await runtime.start()
    try:
        if args.message is not None:
            await runtime.submit_message(
                session_id=args.session, content=args.message, event_id=args.input_id
            )
        else:
            await runtime.submit_event(ResumeRequestedEvent(session_id=args.session))
        await runtime.wait_idle(session_id=args.session)
    finally:
        await runtime.close()
    session = await runtime.restore(session_id=args.session)
    if session.next_request() is not None:
        raise RuntimeError(
            f"Session {args.session} has unfinished work; "
            "inspect its history and pending assignments before explicitly resuming"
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
        "--login", action="store_true", help="Run interactive GitHub Copilot authentication only"
    )
    parser.add_argument(
        "--model", help="Exact instance/vendor/model name returned by dura-agent models"
    )
    parser.add_argument("--provider-id", default="github-copilot")
    parser.add_argument("--store", type=Path, default=Path(".local/github-copilot-example"))
    parser.add_argument("--session", default="github-copilot-example")
    parser.add_argument("--message", help="Omit to submit an explicit resume without a new prompt")
    parser.add_argument("--input-id", help="Stable identity when retrying input submission")
    args = parser.parse_args()
    if args.login:
        from litellm.llms.github_copilot.authenticator import Authenticator

        Authenticator().get_access_token()
        print("GitHub Copilot sign-in completed; credentials are managed by LiteLLM.")
        return
    if not args.model:
        parser.error("--model is required unless --login is used")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
