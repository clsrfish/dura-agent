"""Service process composition and host-side GitHub Copilot authentication."""

import argparse
import importlib
import json
import os
import sqlite3
import sys
from collections.abc import Mapping
from contextlib import redirect_stdout
from datetime import UTC, datetime
from pathlib import Path

from aiohttp import web

from duraagent.harness.extensions.api import Extension
from duraagent.harness.runtime import Runtime, create_runtime

from .infrastructure.llm.providers.github_copilot import GitHubCopilotProvider
from .infrastructure.storage.sqlite import SqliteStore
from .interfaces.server import create_app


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


async def create_runtimes(
    locations: Mapping[str, Path],
    *,
    extensions: tuple[Extension, ...] = (),
    provider_id: str = "github-copilot",
) -> dict[str, Runtime]:
    runtimes = {}
    provider = GitHubCopilotProvider(instance_id=provider_id)
    for name, location in locations.items():
        store = SqliteStore(location=location, now=lambda: datetime.now(UTC))
        runtime = create_runtime(
            store=store,
            tool_executions=store,
            provider=provider,
            extensions=extensions,
        )
        await runtime.initialize()
        runtimes[name] = runtime
    return runtimes


def login() -> None:
    from litellm.llms.github_copilot.authenticator import Authenticator

    authenticator = Authenticator()
    with redirect_stdout(sys.stderr):
        authenticator.get_access_token()
    token_file = Path(authenticator.access_token_file)
    if not token_file.is_file() or token_file.stat().st_size == 0:
        raise OSError(
            "GitHub Copilot credentials were not saved; check the LiteLLM token directory"
        )
    print(json.dumps({"authentication": "cached", "model_access_verified": False}))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", action="append", default=[], metavar="NAME=STORE_DIRECTORY")
    parser.add_argument("--extension", action="append", default=[], metavar="MODULE:FACTORY")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--provider-id",
        default="github-copilot",
        help="Stable identity of this configured GitHub Copilot provider instance",
    )
    parser.add_argument("command", choices=("serve", "login"))
    args = parser.parse_args(argv)
    try:
        if args.command == "login":
            login()
            return 0
        token = os.environ.get("DURA_AGENT_TOKEN", "")
        if len(token) < 32:
            raise ValueError("Set DURA_AGENT_TOKEN to a random secret of at least 32 characters")
        locations = {}
        for item in args.runtime:
            name, separator, path = item.partition("=")
            if not separator or not name.strip() or not path.strip() or name in locations:
                raise ValueError("Runtimes require unique NAME=STORE_DIRECTORY entries")
            locations[name] = Path(path).expanduser()
        if not locations:
            locations["main"] = Path.home() / ".local" / "share" / "dura-agent"
        extensions = _extensions(args.extension)

        async def application():
            return create_app(
                await create_runtimes(
                    locations, extensions=extensions, provider_id=args.provider_id
                ),
                token=token,
            )

        web.run_app(
            application(),
            host="127.0.0.1",
            port=args.port,
            handler_cancellation=False,
            shutdown_timeout=30,
        )
        return 0
    except ModuleNotFoundError as error:
        message = (
            "GitHub Copilot dependencies are missing; install duraagent-services[github-copilot]"
            if error.name is not None and error.name.partition(".")[0] == "litellm"
            else str(error)
        )
        print(f"error: {message}", file=sys.stderr)
        return 1
    except (ValueError, LookupError, OSError, sqlite3.Error) as error:
        print(f"error: {str(error) or type(error).__name__}", file=sys.stderr)
        return 1
