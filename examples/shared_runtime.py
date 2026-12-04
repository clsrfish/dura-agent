"""One process hosting a Service and a console communicating over real HTTP."""

import argparse
import asyncio
import logging
import secrets
import sqlite3
from collections.abc import AsyncIterator, Mapping
from contextlib import aclosing, asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from aiohttp import web

from duraagent.clients.cli import console
from duraagent.clients.cli.transport import HttpConnection
from duraagent.harness.extensions.api import ExtensionRegistry
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.extensions.github_copilot import register
from duraagent.harness.runtime import RunLeaseLostError, Runtime, create_runtime
from duraagent.services.bootstrap import create_app
from duraagent.services.infrastructure.storage.sqlite import SqliteStore

logger = logging.getLogger(__name__)


async def create_runtimes(locations: Mapping[str, Path]) -> dict[str, Runtime]:
    runtimes: dict[str, Runtime] = {}
    for name, location in locations.items():
        store = SqliteStore(location=location, now=lambda: datetime.now(UTC))
        registry = ExtensionRegistry()
        declaration = register(registry)
        runtime = create_runtime(
            store=store,
            tool_executions=store,
            extensions=(builtin(),),
            extension_registry=registry,
            extension_specs=(declaration,),
        )
        await runtime.initialize()
        runtimes[name] = runtime
    return runtimes


@asynccontextmanager
async def connect(locations: Mapping[str, Path]) -> AsyncIterator[dict[str, HttpConnection]]:
    runtimes = await create_runtimes(locations)
    runners: list[web.AppRunner] = []
    connections: dict[str, HttpConnection] = {}
    try:
        for name, runtime in runtimes.items():
            token = secrets.token_urlsafe(32)
            runner = web.AppRunner(create_app(runtime, token=token), handler_cancellation=False)
            await runner.setup()
            runners.append(runner)
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            url = f"http://127.0.0.1:{runner.addresses[0][1]}"
            connections[name] = HttpConnection(url, token=token)
        yield connections
    finally:
        for runner in reversed(runners):
            await runner.cleanup()


async def run(locations: Mapping[str, Path]) -> None:
    async with (
        connect(locations) as connections,
        aclosing(console.terminal_commands()) as commands,
    ):
        await console.run(connections, commands)


def _location(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("A Runtime must identify NAME=STORE_DIRECTORY")
    return name, Path(path).expanduser()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime",
        action="append",
        required=True,
        type=_location,
        metavar="NAME=STORE_DIRECTORY",
        help="Host a named Runtime with this SQLite store; repeatable",
    )
    args = parser.parse_args(argv)
    locations = dict(args.runtime)
    if len(locations) != len(args.runtime):
        parser.error("Runtime names must be unique")
    try:
        asyncio.run(run(locations))
        return 0
    except KeyboardInterrupt:
        logger.warning("Interrupted")
        return 130
    except (ValueError, LookupError, OSError, sqlite3.Error, RunLeaseLostError) as error:
        logger.error("error: %s", str(error) or type(error).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
