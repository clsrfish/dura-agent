"""Long-lived command-stream client with an explicit endpoint on every command."""

import asyncio
import json
import logging
import os
import shlex
import stat
import sys
from collections.abc import AsyncGenerator, AsyncIterable, Mapping

from aiohttp import ClientError

from duraagent.clients import cli
from duraagent.services.protocol import RequestError

from .transport import Connection, ServiceError

logger = logging.getLogger(__name__)


async def terminal_commands() -> AsyncGenerator[str, None]:
    reader = asyncio.StreamReader()
    descriptor = sys.stdin.fileno()
    blocking = os.get_blocking(descriptor)
    pipe = os.fdopen(os.dup(descriptor), "rb")
    transport = None
    try:
        if not stat.S_ISREG(os.fstat(pipe.fileno()).st_mode):
            transport, _ = await asyncio.get_running_loop().connect_read_pipe(
                lambda: asyncio.StreamReaderProtocol(reader), pipe
            )
        while True:
            print("dura> ", end="", file=sys.stderr, flush=True)
            line = pipe.readline() if transport is None else await reader.readline()
            if not line:
                return
            yield (
                line.decode(sys.stdin.encoding or "utf-8", errors=sys.stdin.errors or "strict")
                .removesuffix("\n")
                .removesuffix("\r")
            )
    finally:
        # Duplicated descriptors share the nonblocking flag changed by the transport.
        os.set_blocking(descriptor, blocking)
        if transport is not None:
            transport.close()
        else:
            pipe.close()


async def run(connections: Mapping[str, Connection], commands: AsyncIterable[str]) -> None:
    """Run commands against named connections; their lifetimes belong to the caller."""
    if not connections:
        raise ValueError("The console requires at least one Runtime endpoint")
    parser = cli.parser()
    async for line in commands:
        try:
            words = shlex.split(line)
            if not words:
                continue
            if words == ["quit"]:
                return
            if words == ["runtimes"]:
                print(json.dumps({"runtimes": list(connections)}))
                continue
            if words == ["help"]:
                print(
                    "Use: <runtime> <command> [arguments]\n"
                    "Console commands: runtimes, help, quit\n" + parser.format_help(),
                    file=sys.stderr,
                )
                continue
            name, *arguments = words
            if name not in connections:
                raise ValueError(f"Unknown Runtime endpoint: {name!r}; use runtimes")
        except ValueError as error:
            logger.error("error: %s", error)
            continue
        try:
            args = parser.parse_args(arguments)
        except SystemExit:
            continue
        try:
            await cli.execute(args, connections[name])
        except (RequestError, ServiceError, ClientError, OSError) as error:
            logger.error("error: %s", str(error) or type(error).__name__)
