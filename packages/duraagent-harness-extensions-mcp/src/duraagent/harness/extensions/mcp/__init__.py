"""MCP (Model Context Protocol) client extension for the DuraAgent Harness."""

from ._client import MCP_PROTOCOL_VERSION, MCPClient, MCPToolDescriptor
from ._config import MCPConfig, MCPRegistryConfig, MCPRegistryServerConfig, MCPServerConfig
from ._errors import MCPError, MCPProtocolError, MCPTimeoutError, MCPTransportError
from ._extension import MCPManager, mcp, register

__all__ = [
    "MCP_PROTOCOL_VERSION",
    "MCPClient",
    "MCPConfig",
    "MCPError",
    "MCPManager",
    "MCPProtocolError",
    "MCPRegistryConfig",
    "MCPRegistryServerConfig",
    "MCPServerConfig",
    "MCPTimeoutError",
    "MCPToolDescriptor",
    "MCPTransportError",
    "mcp",
    "register",
]
