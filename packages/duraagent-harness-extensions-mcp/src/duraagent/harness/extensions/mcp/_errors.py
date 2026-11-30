"""Error types for the MCP client extension."""

from __future__ import annotations


class MCPError(RuntimeError):
    """Base error for MCP client lifecycle, transport, and protocol failures."""


class MCPTransportError(MCPError):
    """Transport-level failure communicating with an MCP server."""


class MCPProtocolError(MCPError):
    """Invalid JSON-RPC or MCP protocol response from an MCP server."""

    def __init__(self, message: str, *, code: int | None = None, data: object = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data


class MCPTimeoutError(MCPError, TimeoutError):
    """An MCP request exceeded its configured timeout."""
