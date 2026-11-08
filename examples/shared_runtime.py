"""Host multiple live Runtimes for an in-process interactive console."""

import argparse
import asyncio
import sqlite3
import sys
from collections.abc import Mapping
from contextlib import aclosing
from datetime import UTC, datetime
from pathlib import Path

from dura_agent.application import RunLeaseLostError, create_runtime
from dura_agent.infrastructure.copilot import CopilotProvider
from dura_agent.infrastructure.sqlite import SqliteStore
from dura_agent.interfaces import RuntimeProtocol
from dura_agent.interfaces.runtime import RuntimeEndpoint
from dura_agent_client import console
from examples.copilot import approved_arithmetic


async def create_endpoints(locations: Mapping[str, Path]) -> dict[str, RuntimeProtocol]:
    connections: dict[str, RuntimeProtocol] = {}
    for name, location in locations.items():
        store = SqliteStore(location=location, now=lambda: datetime.now(UTC))
        runtime = create_runtime(
            store=store,
            tool_executions=store,
            provider=CopilotProvider(),
            extensions=(approved_arithmetic(),),
        )
        await runtime.initialize()
        connections[name] = RuntimeEndpoint(runtime)
    return connections


async def run(locations: Mapping[str, Path]) -> None:
    connections = await create_endpoints(locations)
    async with aclosing(console.terminal_commands()) as commands:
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
        print("Interrupted", file=sys.stderr)
        return 130
    except (ValueError, LookupError, OSError, sqlite3.Error, RunLeaseLostError) as error:
        print(f"error: {str(error) or type(error).__name__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
