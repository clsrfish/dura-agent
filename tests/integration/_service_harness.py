"""Restart a real socket Service per command to exercise durable CLI workflows.

Store/extension arguments configure the test host, not the production Client.
"""

import argparse
import asyncio
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

from aiohttp import ClientError
from aiohttp.test_utils import TestServer

from duraagent.clients import cli
from duraagent.clients.cli.transport import HttpConnection, ServiceError
from duraagent.harness.runtime import create_runtime
from duraagent.services import bootstrap
from duraagent.services.infrastructure.llm.providers.github_copilot import GitHubCopilotProvider
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from duraagent.services.interfaces.server import create_app
from duraagent.services.protocol import RequestError

TOKEN = "test-only-service-token-not-a-credential"


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--extension", action="append", default=[])
    host, arguments = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    if arguments == ["login"]:
        return bootstrap.main(["login"])
    args = cli.parser().parse_args(arguments)

    async def invoke():
        extensions = (
            () if args.command in {"status", "history"} else bootstrap._extensions(host.extension)
        )
        store = SqliteStore(location=host.store, now=lambda: datetime.now(UTC))
        runtime = create_runtime(
            store=store,
            tool_executions=store,
            provider=GitHubCopilotProvider(),
            extensions=extensions,
        )
        await runtime.initialize()
        async with TestServer(create_app({"main": runtime}, token=TOKEN)) as server:
            result = await cli.execute(
                args, HttpConnection(str(server.make_url("/")), runtime="main", token=TOKEN)
            )
            if args.command in {"send", "resume", "receipt"}:
                try:
                    await runtime.wait_idle(session_id=args.session)
                except Exception:
                    logging.exception("Test host execution failed after admission")
            return result

    try:
        return asyncio.run(invoke())
    except (RequestError, ServiceError, ClientError, ValueError, LookupError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
