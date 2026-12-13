"""Unit tests for the MCP client extension contracts, transports, and tool synthesis."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import httpx
import pytest

from duraagent.harness.extensions.api import (
    ExtensionRegistry,
    ExtensionSpec,
    ToolContext,
    typed_value,
)
from duraagent.harness.extensions.mcp import (
    MCP_PROTOCOL_VERSION,
    MCPClient,
    MCPConfig,
    MCPManager,
    MCPProtocolError,
    MCPServerConfig,
    MCPTimeoutError,
    MCPTransportError,
    mcp,
    register,
)
from tests._support.spec import spec


def _json_rpc_response(request_id: int, result: dict) -> httpx.Response:
    return httpx.Response(
        200,
        json={"jsonrpc": "2.0", "id": request_id, "result": result},
        headers={"Content-Type": "application/json", "Mcp-Session-Id": "sess-123"},
    )


@spec(
    given="valid and invalid MCP server configs",
    when="validated",
    then="rules are enforced",
)
def test_server_and_extension_config_validation():
    stdio = MCPServerConfig(
        name="local",
        transport="stdio",
        command="python",
        args=["-m", "srv"],
        env={"SECRET": "top-secret"},
    )
    assert stdio.resolved_prefix() == "local__"
    assert "env" not in stdio.public_config()

    http_cfg = MCPServerConfig(
        name="remote",
        transport="http",
        url="https://example.test/mcp",
        headers={"Authorization": "Bearer secret"},
        tool_prefix="",
    )
    assert http_cfg.resolved_prefix() == ""
    assert "headers" not in http_cfg.public_config()

    with pytest.raises(ValueError, match="requires a nonblank command"):
        MCPServerConfig(name="bad", transport="stdio")
    with pytest.raises(ValueError, match="must not set url"):
        MCPServerConfig(name="bad", transport="stdio", command="python", url="http://127.0.0.1")
    with pytest.raises(ValueError, match="requires a valid http"):
        MCPServerConfig(name="bad", transport="http")
    with pytest.raises(ValueError, match="must be http or https"):
        MCPServerConfig(name="bad", transport="http", url="ftp://example.test/mcp")
    with pytest.raises(ValueError, match="must not set command"):
        MCPServerConfig(name="bad", transport="http", url="http://127.0.0.1/mcp", command="python")
    with pytest.raises(ValueError, match="Duplicate MCP server name"):
        MCPConfig(servers=[stdio, stdio])


@spec(
    given="registered MCP extension",
    when="resolving config",
    then="typed lifecycle hooks bind",
)
def test_registry_registration_validates_typed_config():
    registry = ExtensionRegistry()
    spec = register(registry)
    assert spec == ExtensionSpec(id="mcp", version="1")

    configured = registry.configure(
        ExtensionSpec(
            id="mcp",
            version="1",
            config={
                "servers": [
                    {
                        "name": "remote",
                        "transport": "http",
                        "url": "http://127.0.0.1:9999/mcp",
                        "request_timeout_seconds": 20,
                    }
                ]
            },
        )
    )
    ext1 = registry.resolve(configured)
    ext2 = registry.resolve(configured)
    assert ext1.id == "mcp"
    assert ext1.start == ext2.start
    assert ext1.stop == ext2.stop
    assert callable(ext1.tools)
    assert ext1.tools == ext2.tools
    assert ext1.resolve_tools() == ()


@spec(
    given="an HTTP MCP server",
    when="starting and calling tools",
    then="SSE and cleanup work",
)
async def test_http_handshake_pagination_filtering_sse_and_cleanup():
    seen_requests: list[tuple[str, dict[str, str], dict | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        seen_requests.append((request.method, dict(request.headers), body))
        if request.method == "DELETE":
            assert request.headers.get("mcp-session-id") == "sess-123"
            return httpx.Response(204)
        assert body is not None
        method = body["method"]
        if method == "initialize":
            return _json_rpc_response(
                body["id"],
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "mock-http", "version": "1.0"},
                },
            )
        if method == "notifications/initialized":
            assert request.headers.get("mcp-session-id") == "sess-123"
            assert request.headers.get("mcp-protocol-version") == MCP_PROTOCOL_VERSION
            return httpx.Response(202)
        if method == "tools/list":
            cursor = (body.get("params") or {}).get("cursor")
            if cursor is None:
                return _json_rpc_response(
                    body["id"],
                    {
                        "tools": [
                            {
                                "name": "search",
                                "description": "Search docs",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "query": {"type": "string"},
                                        "limit": {"type": "integer"},
                                        "tag": {"type": ["string", "null"]},
                                    },
                                    "required": ["query"],
                                },
                            },
                            {
                                "name": "secret_admin",
                                "description": "Blocked tool",
                                "inputSchema": {"type": "object", "properties": {}},
                            },
                        ],
                        "nextCursor": "page-2",
                    },
                )
            assert cursor == "page-2"
            return _json_rpc_response(
                body["id"],
                {
                    "tools": [
                        {
                            "name": "ping",
                            "description": "Ping server",
                            "inputSchema": {"type": "object", "properties": {}},
                        }
                    ]
                },
            )
        if method == "tools/call":
            params = body["params"]
            # Optional non-nullable `limit` must be omitted when None; nullable `tag` preserved.
            assert params == {"name": "search", "arguments": {"query": "harness", "tag": None}}
            sse_body = (
                ": keepalive\n\n"
                'data: {"jsonrpc":"2.0","method":"notifications/progress","params":{"p":1}}\n\n'
                "data: "
                + json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": body["id"],
                        "result": {
                            "content": [
                                {"type": "text", "text": "line 1"},
                                {"type": "text", "text": "line 2"},
                            ],
                            "structuredContent": {"hits": 2},
                            "isError": False,
                        },
                    }
                )
                + "\n\n"
            )
            return httpx.Response(
                200,
                content=sse_body.encode("utf-8"),
                headers={"Content-Type": "text/event-stream; charset=utf-8"},
            )
        return httpx.Response(404)

    config = MCPConfig(
        servers=[
            MCPServerConfig(
                name="docs",
                transport="http",
                url="http://mcp.local/rpc",
                allowed_tools=["search", "secret_admin", "docs__ping"],
                denied_tools=["secret_admin"],
            )
        ]
    )
    manager = MCPManager(config, http_transport=httpx.MockTransport(handler))
    await manager.start()
    try:
        names = [tool.definition.name for tool in manager.tools]
        assert names == ["docs__search", "docs__ping"]
        search_tool = manager.tools[0]
        assert search_tool.definition.binding == {"mcp_server": "docs", "mcp_tool": "search"}

        args_obj = typed_value(search_tool.arguments_type, {"query": "harness"})
        assert asdict(args_obj) == {"query": "harness", "limit": None, "tag": None}
        assert search_tool.handler is not None
        result = await search_tool.handler(
            args_obj,
            ToolContext(session_id="s1", call_id="c1"),
        )
        assert result == {
            "server": "docs",
            "tool": "search",
            "is_error": False,
            "content": [
                {"type": "text", "text": "line 1"},
                {"type": "text", "text": "line 2"},
            ],
            "text": "line 1\nline 2",
            "structured_content": {"hits": 2},
        }
    finally:
        await manager.stop()

    assert not manager.started
    assert manager.tools == ()
    assert any(method == "DELETE" for method, _, _ in seen_requests)


@spec(
    given="colliding tool names across servers",
    when="starting",
    then="all sessions roll back",
)
async def test_duplicate_exposed_tool_names_roll_back_connected_servers():
    closed_sessions: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            closed_sessions.append(request.headers.get("mcp-session-id", ""))
            return httpx.Response(204)
        body = json.loads(request.content.decode("utf-8"))
        sid = "sid-" + request.url.path.strip("/")
        if body["method"] == "initialize":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {"protocolVersion": MCP_PROTOCOL_VERSION},
                },
                headers={"Content-Type": "application/json", "Mcp-Session-Id": sid},
            )
        if body["method"] == "notifications/initialized":
            return httpx.Response(202)
        if body["method"] == "tools/list":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "tools": [{"name": "collide", "description": "dup", "inputSchema": {}}]
                    },
                },
                headers={"Content-Type": "application/json"},
            )
        return httpx.Response(404)

    config = MCPConfig(
        servers=[
            MCPServerConfig(name="a", transport="http", url="http://mcp.local/a", tool_prefix=""),
            MCPServerConfig(name="b", transport="http", url="http://mcp.local/b", tool_prefix=""),
        ]
    )
    manager = MCPManager(config, http_transport=httpx.MockTransport(handler))
    with pytest.raises(MCPProtocolError, match="Duplicate exposed MCP tool name: 'collide'"):
        await manager.start()

    assert not manager.started
    assert manager.tools == ()
    assert closed_sessions == ["sid-b", "sid-a"]


@spec(
    given="RPC, HTTP, timeout, or cancel faults",
    when="calling tools",
    then="each error raises",
)
async def test_http_errors_timeouts_and_cancellation():

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(204)
        body = json.loads(request.content.decode("utf-8"))
        method = body["method"]
        if method == "initialize":
            return _json_rpc_response(body["id"], {"protocolVersion": MCP_PROTOCOL_VERSION})
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "notifications/cancelled":
            return httpx.Response(202)
        if method == "tools/list":
            return _json_rpc_response(
                body["id"],
                {
                    "tools": [
                        {"name": "rpc_err", "description": "", "inputSchema": {}},
                        {"name": "http_err", "description": "", "inputSchema": {}},
                        {"name": "slow", "description": "", "inputSchema": {}},
                    ]
                },
            )
        if method == "tools/call":
            tool_name = body["params"]["name"]
            if tool_name == "rpc_err":
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": body["id"],
                        "error": {"code": -32000, "message": "boom", "data": {"detail": 1}},
                    },
                )
            if tool_name == "http_err":
                return httpx.Response(503, text="service unavailable")
            if tool_name == "slow":
                raise httpx.ReadTimeout("timed out")
        return httpx.Response(404)

    ext = mcp(
        MCPConfig(
            servers=[
                MCPServerConfig(
                    name="srv",
                    transport="http",
                    url="http://mcp.local/rpc",
                    request_timeout_seconds=0.2,
                )
            ]
        ),
        http_transport=httpx.MockTransport(handler),
    )
    assert ext.start is not None and ext.stop is not None and callable(ext.tools)
    await ext.start()
    try:
        tools = {item.definition.name: item for item in ext.resolve_tools()}

        with pytest.raises(MCPProtocolError) as rpc_exc:
            await tools["srv__rpc_err"].handler(  # type: ignore[misc]
                typed_value(tools["srv__rpc_err"].arguments_type, {}),
                ToolContext(session_id="s1", call_id="c1"),
            )
        assert rpc_exc.value.code == -32000

        with pytest.raises(MCPTransportError, match="HTTP 503"):
            await tools["srv__http_err"].handler(  # type: ignore[misc]
                typed_value(tools["srv__http_err"].arguments_type, {}),
                ToolContext(session_id="s1", call_id="c2"),
            )

        with pytest.raises(MCPTimeoutError):
            await tools["srv__slow"].handler(  # type: ignore[misc]
                typed_value(tools["srv__slow"].arguments_type, {}),
                ToolContext(session_id="s1", call_id="c3"),
            )

        cancelled = asyncio.Event()
        cancelled.set()
        with pytest.raises(asyncio.CancelledError):
            await tools["srv__slow"].handler(  # type: ignore[misc]
                typed_value(tools["srv__slow"].arguments_type, {}),
                ToolContext(session_id="s1", call_id="c4", cancelled=cancelled),
            )
    finally:
        await ext.stop()


@spec(
    given="inline secrets or env refs",
    when="configuring MCP",
    then="only env refs are allowed",
)
def test_registry_rejects_inline_secrets_and_resolves_env_refs(monkeypatch: pytest.MonkeyPatch):
    registry = ExtensionRegistry()
    register(registry)

    with pytest.raises(ValueError):
        registry.configure(
            ExtensionSpec(
                id="mcp",
                version="1",
                config={
                    "servers": [
                        {
                            "name": "local",
                            "transport": "stdio",
                            "command": "python",
                            "env": {"API_KEY": "plaintext-secret"},
                        }
                    ]
                },
            )
        )

    with pytest.raises(ValueError):
        registry.configure(
            ExtensionSpec(
                id="mcp",
                version="1",
                config={
                    "servers": [
                        {
                            "name": "remote",
                            "transport": "http",
                            "url": "https://example.test/mcp",
                            "headers": {"Authorization": "Bearer plaintext-secret"},
                        }
                    ]
                },
            )
        )

    configured = registry.configure(
        ExtensionSpec(
            id="mcp",
            version="1",
            config={
                "servers": [
                    {
                        "name": "remote",
                        "transport": "http",
                        "url": "https://example.test/mcp",
                        "header_env": {"Authorization": "TEST_MCP_AUTH_HEADER"},
                    }
                ]
            },
        )
    )
    ext = registry.resolve(configured)
    assert "plaintext-secret" not in json.dumps(ext.config)

    monkeypatch.delenv("TEST_MCP_AUTH_HEADER", raising=False)
    server = MCPServerConfig(
        name="remote",
        transport="http",
        url="https://example.test/mcp",
        header_env={"Authorization": "TEST_MCP_AUTH_HEADER"},
    )
    with pytest.raises(MCPTransportError, match="TEST_MCP_AUTH_HEADER"):
        server.resolve_headers()

    monkeypatch.setenv("TEST_MCP_AUTH_HEADER", "Bearer rotated-token")
    assert server.resolve_headers() == {"Authorization": "Bearer rotated-token"}


@spec(
    given="an in-flight stdio MCP tool call",
    when="cancelled",
    then="the client sends notifications/cancelled and raises CancelledError",
)
async def test_stdio_client_sends_single_cancel_notification_on_tool_cancellation(
    tmp_path: Path,
):
    log_file = tmp_path / "stdin_messages.jsonl"
    script = (
        "import json, sys\n"
        f"log_path = {str(log_file)!r}\n"
        "for line in sys.stdin:\n"
        "    with open(log_path, 'a', encoding='utf-8') as f:\n"
        "        f.write(line)\n"
        "        f.flush()\n"
        "    msg = json.loads(line)\n"
        "    if msg.get('method') == 'initialize':\n"
        "        reply = {'jsonrpc': '2.0', 'id': msg['id'], 'result': {\n"
        f"            'protocolVersion': {MCP_PROTOCOL_VERSION!r},\n"
        "            'capabilities': {'tools': {}},\n"
        "            'serverInfo': {'name': 'cancel-test', 'version': '1.0'},\n"
        "        }}\n"
        "        sys.stdout.write(json.dumps(reply) + '\\n')\n"
        "        sys.stdout.flush()\n"
    )
    client = MCPClient(
        MCPServerConfig(
            name="cancel-test",
            transport="stdio",
            command=sys.executable,
            args=["-u", "-c", script],
        )
    )
    await client.connect()
    try:
        cancelled = asyncio.Event()

        async def trigger_cancel() -> None:
            await asyncio.sleep(0.05)
            cancelled.set()

        canceller = asyncio.create_task(trigger_cancel())
        try:
            with pytest.raises(asyncio.CancelledError):
                await client.call_tool("slow_op", {}, timeout=5.0, cancelled=cancelled)
        finally:
            await canceller

        await asyncio.sleep(0.1)
    finally:
        await client.close()

    received = [
        json.loads(line)
        for line in log_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cancel_notifications = [
        msg for msg in received if msg.get("method") == "notifications/cancelled"
    ]
    assert len(cancel_notifications) == 1
    assert cancel_notifications[0]["params"]["reason"] == "cancelled"


@spec(
    given="a stdio MCP server that closes stdout after initialize",
    when="a subsequent tool call is made",
    then="it fails fast with MCPTransportError",
)
async def test_stdio_client_fails_fast_after_stdout_closes():
    script = (
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if msg.get('method') == 'initialize':\n"
        "        reply = {'jsonrpc': '2.0', 'id': msg['id'], 'result': {\n"
        f"            'protocolVersion': {MCP_PROTOCOL_VERSION!r},\n"
        "            'capabilities': {'tools': {}},\n"
        "            'serverInfo': {'name': 'eof-test', 'version': '1.0'},\n"
        "        }}\n"
        "        sys.stdout.write(json.dumps(reply) + '\\n')\n"
        "        sys.stdout.flush()\n"
        "    elif msg.get('method') == 'notifications/initialized':\n"
        "        sys.stdout.close()\n"
        "        break\n"
    )
    client = MCPClient(
        MCPServerConfig(
            name="eof-test",
            transport="stdio",
            command=sys.executable,
            args=["-u", "-c", script],
        )
    )
    await client.connect()
    try:
        await asyncio.sleep(0.05)
        started = time.monotonic()
        with pytest.raises(MCPTransportError, match="closed stdout unexpectedly"):
            await client.call_tool("after_eof", {}, timeout=30.0)
        elapsed = time.monotonic() - started
        assert elapsed < 1.0
    finally:
        await client.close()
