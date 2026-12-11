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
from duraagent.harness.extensions.api import ExtensionConfigOverride, ExtensionRegistry
from duraagent.harness.extensions.github_copilot.auth import main as provider_main
from duraagent.harness.runtime import create_runtime
from duraagent.services import bootstrap
from duraagent.services.bootstrap import create_app
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from duraagent.services.protocol import RequestError

TOKEN = "test-only-service-token-not-a-credential"


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--extension", action="append", default=[])
    host, arguments = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    if arguments == ["login"]:
        return provider_main(["login"])
    args = cli.parser().parse_args(arguments)

    async def invoke():
        is_readonly_session = args.resource == "session" and args.action in {"status", "history"}
        registry, declarations, _ = (
            (ExtensionRegistry(), (), ())
            if is_readonly_session
            else bootstrap.reconcile_service_extensions(
                host.store,
                overrides={"github-copilot": ExtensionConfigOverride(enabled=True)},
                extra_specs=host.extension,
            )
        )
        store = SqliteStore(location=host.store, now=lambda: datetime.now(UTC))
        runtime = create_runtime(
            store=store,
            tool_executions=store,
            extension_registry=registry,
            extension_specs=declarations,
        )
        await runtime.initialize()
        async with TestServer(create_app(runtime, token=TOKEN)) as server:
            result = await cli.execute(args, HttpConnection(str(server.make_url("/")), token=TOKEN))
            if args.resource == "session" and args.action in {
                "send",
                "resume",
                "receipt",
                "external-event",
            }:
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
