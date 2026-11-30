"""Dynamic BoundTool synthesis and result normalization for MCP tools."""

from __future__ import annotations

import asyncio
import keyword
from copy import deepcopy
from dataclasses import asdict, field, make_dataclass
from typing import Any

from duraagent.harness.domain._validation import Json, finite_json
from duraagent.harness.domain.value_objects import ToolDefinition
from duraagent.harness.extensions.api import BoundTool, ToolContext

from ._client import MCPClient, MCPToolDescriptor
from ._config import MCPServerConfig
from ._errors import MCPProtocolError


def is_tool_selected(server: MCPServerConfig, *, raw_name: str, exposed_name: str) -> bool:
    """Check allow/deny filters for a discovered MCP tool."""
    if raw_name in server.denied_tools or exposed_name in server.denied_tools:
        return False
    if server.allowed_tools is not None:
        return raw_name in server.allowed_tools or exposed_name in server.allowed_tools
    return True


def _schema_allows_null(prop_schema: object) -> bool:
    if not isinstance(prop_schema, dict):
        return True
    schema_type = prop_schema.get("type")
    if schema_type == "null":
        return True
    if isinstance(schema_type, list) and "null" in schema_type:
        return True
    for key in ("anyOf", "oneOf"):
        variants = prop_schema.get(key)
        if isinstance(variants, list) and any(
            isinstance(item, dict) and _schema_allows_null(item) for item in variants
        ):
            return True
    return False


def _build_arguments_type(
    *,
    server_name: str,
    tool_name: str,
    input_schema: dict[str, Json],
) -> tuple[type[Any], set[str], dict[str, bool]]:
    """Build a frozen dataclass matching the MCP tool's declared properties."""
    properties = input_schema.get("properties", {})
    if not isinstance(properties, dict):
        properties = {}
    raw_required = input_schema.get("required", [])
    required_set = (
        {item for item in raw_required if isinstance(item, str)}
        if isinstance(raw_required, list)
        else set()
    )

    required_fields: list[tuple[str, Any]] = []
    optional_fields: list[tuple[str, Any, Any]] = []
    allows_null: dict[str, bool] = {}

    for prop_name, prop_schema in properties.items():
        if (
            not isinstance(prop_name, str)
            or not prop_name.isidentifier()
            or keyword.iskeyword(prop_name)
        ):
            raise MCPProtocolError(
                f"MCP tool {tool_name!r} on server {server_name!r} declares unsupported "
                f"parameter name {prop_name!r}"
            )
        allows_null[prop_name] = _schema_allows_null(prop_schema)
        if prop_name in required_set:
            required_fields.append((prop_name, object))
        else:
            optional_fields.append((prop_name, object, field(default=None)))

    safe_class_name = "".join(ch if ch.isalnum() else "_" for ch in f"MCPArgs_{tool_name}")
    dataclass_fields: list[Any] = [*required_fields, *optional_fields]
    args_type = make_dataclass(safe_class_name, dataclass_fields, frozen=True, kw_only=True)
    return args_type, required_set, allows_null


def _normalize_tool_result(
    *,
    server_name: str,
    tool_name: str,
    raw_result: dict[str, Json],
) -> dict[str, Json]:
    """Convert an MCP tools/call response into a deterministic JSON tool output."""
    raw_content = raw_result.get("content", [])
    if not isinstance(raw_content, list):
        raise MCPProtocolError(
            f"MCP tool {tool_name!r} on server {server_name!r} returned non-list 'content'"
        )
    content: list[Json] = deepcopy(raw_content)
    text_parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            text_value = block.get("text")
            if isinstance(text_value, str):
                text_parts.append(text_value)

    is_error = bool(raw_result.get("isError", False))
    normalized: dict[str, Json] = {
        "server": server_name,
        "tool": tool_name,
        "is_error": is_error,
        "content": content,
        "text": "\n".join(text_parts),
    }
    if "structuredContent" in raw_result:
        normalized["structured_content"] = deepcopy(raw_result["structuredContent"])
    finite_json(normalized)
    return normalized


def build_bound_tool(
    server: MCPServerConfig,
    client: MCPClient,
    descriptor: MCPToolDescriptor,
) -> BoundTool[Any]:
    """Create a Harness BoundTool backed by a remote MCP tool."""
    exposed_name = f"{server.resolved_prefix()}{descriptor.name}"
    arguments_type, required_set, allows_null = _build_arguments_type(
        server_name=server.name,
        tool_name=descriptor.name,
        input_schema=descriptor.input_schema,
    )

    async def handler(arguments: Any, context: ToolContext) -> Json:
        if context.is_cancelled:
            raise asyncio.CancelledError("MCP tool call cancelled")
        raw_payload = asdict(arguments)
        payload: dict[str, Json] = {}
        for key, value in raw_payload.items():
            if value is None and key not in required_set and not allows_null.get(key, True):
                continue
            payload[key] = value
        raw_result = await client.call_tool(
            descriptor.name,
            payload,
            cancelled=context.cancelled,
        )
        return _normalize_tool_result(
            server_name=server.name,
            tool_name=descriptor.name,
            raw_result=raw_result,
        )

    return BoundTool(
        definition=ToolDefinition(
            name=exposed_name,
            description=descriptor.description,
            input_schema=descriptor.input_schema,
            binding={
                "mcp_server": server.name,
                "mcp_tool": descriptor.name,
            },
        ),
        arguments_type=arguments_type,
        handler=handler,
    )
