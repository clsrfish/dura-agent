"""Standalone console host; clients do not own core construction or lifecycle."""

import argparse
import asyncio
import importlib
import json
import sqlite3
import sys
from contextlib import redirect_stdout
from datetime import UTC, datetime
from pathlib import Path

from dura_agent.application import RunLeaseLostError, create_runtime
from dura_agent.extensions import Extension
from dura_agent.infrastructure.copilot import CopilotProvider
from dura_agent.infrastructure.sqlite import SqliteStore
from dura_agent.interfaces import RequestError
from dura_agent.interfaces.runtime import RuntimeEndpoint
from dura_agent_client import cli


def _extensions(specifications: list[str]) -> tuple[Extension, ...]:
    extensions = []
    for specification in specifications:
        module, separator, name = specification.partition(":")
        if not separator or not module or not name:
            raise ValueError("An extension must identify MODULE:FACTORY")
        factory = getattr(importlib.import_module(module), name, None)
        if not callable(factory):
            raise ValueError(f"Extension factory is not callable: {specification}")
        extension = factory()
        if not isinstance(extension, Extension):
            raise ValueError(f"Factory must return an Extension: {specification}")
        extensions.append(extension)
    return tuple(extensions)


async def _run(args: argparse.Namespace) -> int:
    store = SqliteStore(location=args.store, now=lambda: datetime.now(UTC))
    if args.command != "create" and not store.path.is_file():
        raise LookupError(f"Store does not exist: {args.store}")
    inspecting = args.command in {"status", "history"}
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=CopilotProvider(),
        extensions=() if inspecting else _extensions(args.extension),
    )
    if not inspecting:
        await runtime.initialize()
    return await cli.execute(args, RuntimeEndpoint(runtime))


def main(argv: list[str] | None = None) -> int:
    parser = cli.parser()
    parser.add_argument(
        "--store",
        type=Path,
        default=Path.home() / ".local" / "share" / "dura-agent",
        help="SQLite store directory (default: ~/.local/share/dura-agent)",
    )
    parser.add_argument(
        "--extension",
        action="append",
        default=[],
        metavar="MODULE:FACTORY",
        help="Trusted host capability factory returning an Extension; repeatable",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "login":
            from litellm.llms.github_copilot.authenticator import Authenticator

            authenticator = Authenticator()
            with redirect_stdout(sys.stderr):
                authenticator.get_access_token()
            token_file = Path(authenticator.access_token_file)
            if not token_file.is_file() or token_file.stat().st_size == 0:
                raise OSError("Copilot credentials were not saved; check the SDK token directory")
            print(json.dumps({"authentication": "cached", "model_access_verified": False}))
            return 0
        return asyncio.run(_run(args))
    except ModuleNotFoundError as error:
        message = (
            "Copilot dependencies are missing or incomplete; install dura-agent[copilot]"
            if error.name is not None and error.name.partition(".")[0] == "litellm"
            else str(error)
        )
        print(f"error: {message}", file=sys.stderr)
        return 1
    except (
        RequestError,
        ValueError,
        LookupError,
        OSError,
        sqlite3.Error,
        RunLeaseLostError,
    ) as error:
        print(f"error: {str(error) or type(error).__name__}", file=sys.stderr)
        return 1
