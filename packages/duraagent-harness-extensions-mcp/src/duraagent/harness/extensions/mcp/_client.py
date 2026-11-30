"""MCP protocol client handling initialization, tool discovery, and tool calls."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import dataclass

import httpx

from duraagent.harness.domain._validation import Json, nonblank, valid_schema

from ._config import MCPServerConfig
from ._errors import MCPProtocolError
from ._transport import MCPTransport, StdioMCPTransport, StreamableHTTPMCPTransport

MCP_PROTOCOL_VERSION = "2025-03-26"


@dataclass(frozen=True, kw_only=True)
class MCPToolDescriptor:
    """Normalized tool metadata returned by an MCP server's tools/list."""

    name: str
    description: str
    input_schema: dict[str, Json]


def _default_transport(
    config: MCPServerConfig,
    *,
    http_transport: httpx.AsyncBaseTransport | None = None,
) -> MCPTransport:
    if config.transport == "stdio":
        return StdioMCPTransport(config)
    return StreamableHTTPMCPTransport(config, http_transport=http_transport)


def _normalize_input_schema(raw: object, *, server_name: str, tool_name: str) -> dict[str, Json]:
    if raw is None:
        return {"type": "object", "properties": {}}
    if not isinstance(raw, dict):
        raise MCPProtocolError(
            f"MCP tool {tool_name!r} on server {server_name!r} has non-object inputSchema"
        )
    schema = deepcopy(raw)
    try:
        valid_schema(schema)
    except ValueError as error:
        raise MCPProtocolError(
            f"MCP tool {tool_name!r} on server {server_name!r} has invalid inputSchema: {error}"
        ) from error
    return schema


class MCPClient:
    """Client for a single configured MCP server."""

    def __init__(
        self,
        config: MCPServerConfig,
        *,
        client_name: str = "duraagent-mcp",
        client_version: str = "0.1.0",
        transport: MCPTransport | None = None,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self._client_name = client_name
        self._client_version = client_version
        self._transport = (
            transport
            if transport is not None
            else _default_transport(config, http_transport=http_transport)
        )
        self._connected = False
        self.protocol_version: str | None = None
        self.server_info: dict[str, Json] = {}

    @property
    def connected(self) -> bool:
        return self._connected

    async def connect(self) -> None:
        """Start transport and complete the MCP initialize handshake."""
        if self._connected:
            return
        await self._transport.start()
        try:
            init_result = await self._transport.request(
                "initialize",
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {
                        "name": self._client_name,
                        "version": self._client_version,
                    },
                },
                timeout=float(self.config.startup_timeout_seconds),
            )
            negotiated = init_result.get("protocolVersion")
            if isinstance(negotiated, str) and negotiated.strip():
                self.protocol_version = negotiated
                self._transport.set_protocol_version(negotiated)
            else:
                self.protocol_version = MCP_PROTOCOL_VERSION
                self._transport.set_protocol_version(MCP_PROTOCOL_VERSION)
            info = init_result.get("serverInfo")
            self.server_info = deepcopy(info) if isinstance(info, dict) else {}
            await self._transport.notify("notifications/initialized")
            self._connected = True
        except BaseException:
            await self.close()
            raise

    async def list_tools(self) -> tuple[MCPToolDescriptor, ...]:
        """Discover all tools exposed by the server, following nextCursor pagination."""
        if not self._connected:
            raise MCPProtocolError(f"MCP server {self.config.name!r} is not connected")
        descriptors: list[MCPToolDescriptor] = []
        seen_names: set[str] = set()
        seen_cursors: set[str] = set()
        cursor: str | None = None

        while True:
            params: dict[str, Json] | None = {"cursor": cursor} if cursor is not None else None
            result = await self._transport.request(
                "tools/list",
                params,
                timeout=float(self.config.startup_timeout_seconds),
            )
            raw_tools = result.get("tools", [])
            if not isinstance(raw_tools, list):
                raise MCPProtocolError(
                    f"MCP server {self.config.name!r} returned non-list 'tools' in tools/list"
                )
            for entry in raw_tools:
                if not isinstance(entry, dict):
                    raise MCPProtocolError(
                        f"MCP server {self.config.name!r} returned non-object tool entry"
                    )
                raw_name = entry.get("name")
                try:
                    nonblank(raw_name, "tool name")
                except ValueError as error:
                    raise MCPProtocolError(
                        f"MCP server {self.config.name!r} returned invalid tool name"
                    ) from error
                assert isinstance(raw_name, str)
                if raw_name in seen_names:
                    raise MCPProtocolError(
                        f"MCP server {self.config.name!r} returned duplicate tool {raw_name!r}"
                    )
                seen_names.add(raw_name)
                raw_desc = entry.get("description")
                description = raw_desc if isinstance(raw_desc, str) else ""
                schema = _normalize_input_schema(
                    entry.get("inputSchema"),
                    server_name=self.config.name,
                    tool_name=raw_name,
                )
                descriptors.append(
                    MCPToolDescriptor(
                        name=raw_name,
                        description=description,
                        input_schema=schema,
                    )
                )

            next_cursor = result.get("nextCursor")
            if next_cursor is None or next_cursor == "":
                break
            if not isinstance(next_cursor, str):
                raise MCPProtocolError(
                    f"MCP server {self.config.name!r} returned non-string nextCursor"
                )
            if next_cursor in seen_cursors:
                raise MCPProtocolError(
                    f"MCP server {self.config.name!r} repeated pagination cursor {next_cursor!r}"
                )
            seen_cursors.add(next_cursor)
            cursor = next_cursor

        return tuple(descriptors)

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Json],
        *,
        cancelled: asyncio.Event | None = None,
        timeout: float | None = None,
    ) -> dict[str, Json]:
        """Invoke a tool on the connected MCP server."""
        if not self._connected:
            raise MCPProtocolError(f"MCP server {self.config.name!r} is not connected")
        effective_timeout = (
            float(self.config.request_timeout_seconds) if timeout is None else timeout
        )
        return await self._transport.request(
            "tools/call",
            {"name": name, "arguments": arguments},
            timeout=effective_timeout,
            cancelled=cancelled,
        )

    async def close(self) -> None:
        """Close the underlying transport cleanly."""
        self._connected = False
        await self._transport.close()
