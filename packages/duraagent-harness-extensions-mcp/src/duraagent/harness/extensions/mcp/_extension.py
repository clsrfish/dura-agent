"""MCP extension manager, factory, and ExtensionRegistry entry point."""

from __future__ import annotations

import asyncio
import contextlib
import json
from dataclasses import asdict
from typing import Any, cast

import httpx

from duraagent.harness.extensions.api import (
    BoundTool,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
)

from ._client import MCPClient
from ._config import MCPConfig, MCPRegistryConfig
from ._errors import MCPProtocolError
from ._tools import build_bound_tool, is_tool_selected


class MCPManager:
    """Manages configured MCP server connections and their dynamically discovered tools."""

    def __init__(
        self,
        config: MCPConfig,
        *,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not isinstance(config, MCPConfig):
            raise TypeError("MCPManager requires an MCPConfig instance")
        self._config = config
        self._http_transport = http_transport
        self._clients: dict[str, MCPClient] = {}
        self._tools: list[BoundTool[Any]] = []
        self._started = False
        self._lock = asyncio.Lock()

    @property
    def started(self) -> bool:
        return self._started

    @property
    def tools(self) -> tuple[BoundTool[Any], ...]:
        return tuple(self._tools)

    async def start(self) -> None:
        """Connect all configured MCP servers and discover their tools."""
        async with self._lock:
            if self._started:
                return
            connected: list[tuple[str, MCPClient]] = []
            discovered: list[BoundTool[Any]] = []
            seen_names: set[str] = set()
            try:
                for server in self._config.servers:
                    client = MCPClient(
                        server,
                        client_name=self._config.client_name,
                        client_version=self._config.client_version,
                        http_transport=self._http_transport,
                    )
                    await client.connect()
                    connected.append((server.name, client))
                    descriptors = await client.list_tools()
                    for descriptor in descriptors:
                        exposed_name = f"{server.resolved_prefix()}{descriptor.name}"
                        if not is_tool_selected(
                            server, raw_name=descriptor.name, exposed_name=exposed_name
                        ):
                            continue
                        if exposed_name in seen_names:
                            raise MCPProtocolError(
                                f"Duplicate exposed MCP tool name: {exposed_name!r}"
                            )
                        seen_names.add(exposed_name)
                        discovered.append(build_bound_tool(server, client, descriptor))
            except BaseException:
                for _, client in reversed(connected):
                    with contextlib.suppress(Exception):
                        await client.close()
                raise

            self._clients = dict(connected)
            self._tools[:] = discovered
            self._started = True

    async def stop(self) -> None:
        """Close all active MCP server connections and clear discovered tools."""
        async with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
            self._tools.clear()
            self._started = False
            errors: list[Exception] = []
            for client in reversed(clients):
                try:
                    await client.close()
                except Exception as error:
                    errors.append(error)
            if len(errors) == 1:
                raise errors[0]
            if len(errors) > 1:
                raise ExceptionGroup("One or more MCP servers failed to close", errors)

    def extension(self) -> Extension:
        """Build a Harness Extension backed by this manager's lifecycle and live tool catalog."""
        # Runtime copies Extension via dataclasses.replace() and builds fresh Compositions per
        # Session after Runtime.start(), so sharing self._tools exposes discovered tools cleanly.
        return Extension(
            id="mcp",
            version="1",
            config=self._config.public_config(),
            tools=cast(tuple[BoundTool[Any], ...], self._tools),
            start=self.start,
            stop=self.stop,
        )


def mcp(
    config: MCPConfig,
    *,
    http_transport: httpx.AsyncBaseTransport | None = None,
) -> Extension:
    """Create an MCP client Extension for the configured servers."""
    if not isinstance(config, MCPConfig):
        raise TypeError("mcp() requires an MCPConfig instance")
    return MCPManager(config, http_transport=http_transport).extension()


def register(registry: ExtensionRegistry) -> ExtensionSpec:
    """Register the MCP client extension with an ExtensionRegistry."""
    managers: dict[str, MCPManager] = {}

    def factory(config: MCPRegistryConfig) -> Extension:
        key = json.dumps(asdict(config), sort_keys=True)
        manager = managers.get(key)
        if manager is None:
            manager = MCPManager(config.to_mcp_config())
            managers[key] = manager
        return manager.extension()

    registry.register("mcp", "1", MCPRegistryConfig, factory)
    return ExtensionSpec(id="mcp", version="1")
