"""Integration tests for the MCP client extension with Harness Runtime and ToolApproval."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from aiohttp import web

from duraagent.harness.domain import (
    ModelToolCall,
    SessionChoices,
    ToolCallRequestEvent,
    ToolResultEvent,
)
from duraagent.harness.extensions.api import ExtensionRegistry, ExtensionSpec, Json
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.extensions.mcp import (
    MCP_PROTOCOL_VERSION,
    MCPConfig,
    MCPServerConfig,
    MCPTimeoutError,
    mcp,
    register,
)
from duraagent.harness.runtime import ModelResponse, SessionConfigurationError, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from tests._support.spec import spec

FAKE_STDIO_SERVER = Path(__file__).with_name("_fake_mcp_stdio_server.py")


def _stdio_server_config(
    *,
    name: str = "docs",
    variant: str = "v1",
    note_file: Path | None = None,
    pid_file: Path | None = None,
    request_timeout_seconds: float = 10.0,
) -> MCPServerConfig:
    env: dict[str, str] = {"MCP_TEST_VARIANT": variant}
    if note_file is not None:
        env["MCP_TEST_NOTE_FILE"] = str(note_file)
    if pid_file is not None:
        env["MCP_TEST_PID_FILE"] = str(pid_file)
    return MCPServerConfig(
        name=name,
        transport="stdio",
        command=sys.executable,
        args=["-u", str(FAKE_STDIO_SERVER)],
        env=env,
        request_timeout_seconds=request_timeout_seconds,
    )


def _process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@spec(
    given="a real stdio MCP subprocess server",
    when="connected through Runtime lifecycle",
    then="discover tools, execute calls, and shut down cleanly",
)
async def test_stdio_mcp_lifecycle_and_tool_execution(make_runtime, tmp_path):
    pid_file = tmp_path / "server.pid"
    ext = mcp(MCPConfig(servers=[_stdio_server_config(pid_file=pid_file)]))
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-echo",
                        name="docs__echo",
                        arguments={"message": "hello", "prefix": "[mcp] "},
                    ),
                    ModelToolCall(
                        tool_call_id="tc-fail",
                        name="docs__fail_tool",
                        arguments={},
                    ),
                ),
            ),
            ModelResponse(session_id="template", call_id="template", content="done"),
        ]
    )

    runtime, _ = await make_runtime(provider, extensions=(ext,))
    async with runtime:
        await runtime.submit_message(session_id="stdio-session", content="Run MCP tools")
        await runtime.wait_idle(session_id="stdio-session")
        session = await runtime.restore(session_id="stdio-session")

    assert session.quiescent
    results = [event for event in session.history if isinstance(event, ToolResultEvent)]
    assert len(results) == 2
    assert results[0].outcome == "succeeded"
    assert results[0].result == {
        "server": "docs",
        "tool": "echo",
        "is_error": False,
        "content": [{"type": "text", "text": "[mcp] hello"}],
        "text": "[mcp] hello",
    }
    assert results[1].outcome == "succeeded"
    assert results[1].result["is_error"] is True  # type: ignore[index]
    assert results[1].result["text"] == "upstream failure"  # type: ignore[index]

    # Child process must be cleanly terminated after Runtime.close().
    pid = int(pid_file.read_text(encoding="utf-8").strip())
    assert not _process_exists(pid)


@spec(
    given="a real local Streamable HTTP MCP server",
    when="connected via Runtime lifecycle",
    then="execute tools over SSE and tear down the session cleanly",
)
async def test_streamable_http_mcp_server_with_sse_and_session_teardown(make_runtime):
    terminated_sessions: list[str] = []

    async def handle_mcp(request: web.Request) -> web.StreamResponse:
        if request.method == "DELETE":
            terminated_sessions.append(request.headers.get("Mcp-Session-Id", ""))
            return web.Response(status=204)
        payload = await request.json()
        method = payload["method"]
        if method == "initialize":
            return web.json_response(
                {
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "local-http-mcp", "version": "1.0"},
                    },
                },
                headers={"Mcp-Session-Id": "http-sess-42"},
            )
        if method == "notifications/initialized":
            return web.Response(status=202)
        if method == "tools/list":
            return web.json_response(
                {
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "tools": [
                            {
                                "name": "add",
                                "description": "Add two integers.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "a": {"type": "integer"},
                                        "b": {"type": "integer"},
                                    },
                                    "required": ["a", "b"],
                                    "additionalProperties": False,
                                },
                            }
                        ]
                    },
                }
            )
        if method == "tools/call":
            args = payload["params"]["arguments"]
            total = args["a"] + args["b"]
            sse = (
                "event: message\n"
                "data: "
                + json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": payload["id"],
                        "result": {
                            "content": [{"type": "text", "text": str(total)}],
                            "structuredContent": {"sum": total},
                            "isError": False,
                        },
                    }
                )
                + "\n\n"
            )
            return web.Response(
                body=sse.encode("utf-8"),
                content_type="text/event-stream",
            )
        return web.Response(status=404)

    app = web.Application()
    app.router.add_route("POST", "/mcp", handle_mcp)
    app.router.add_route("DELETE", "/mcp", handle_mcp)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        sockets = site._server.sockets  # type: ignore[union-attr]
        port = sockets[0].getsockname()[1]
        ext = mcp(
            MCPConfig(
                servers=[
                    MCPServerConfig(
                        name="math",
                        transport="http",
                        url=f"http://127.0.0.1:{port}/mcp",
                    )
                ]
            )
        )
        provider = MockModelProvider(
            [
                ModelResponse(
                    session_id="template",
                    call_id="template",
                    content="",
                    tool_calls=(
                        ModelToolCall(
                            tool_call_id="tc-add",
                            name="math__add",
                            arguments={"a": 19, "b": 23},
                        ),
                    ),
                ),
                ModelResponse(session_id="template", call_id="template", content="42"),
            ]
        )
        runtime, _ = await make_runtime(provider, extensions=(ext,))
        async with runtime:
            await runtime.submit_message(session_id="http-session", content="Add 19 and 23")
            await runtime.wait_idle(session_id="http-session")
            session = await runtime.restore(session_id="http-session")
    finally:
        await runner.cleanup()

    assert session.quiescent
    tool_results = [event for event in session.history if isinstance(event, ToolResultEvent)]
    assert len(tool_results) == 1
    assert tool_results[0].result["text"] == "42"  # type: ignore[index]
    assert tool_results[0].result["structured_content"] == {"sum": 42}  # type: ignore[index]
    assert terminated_sessions == ["http-sess-42"]


@spec(
    given="a mutating MCP tool with builtin ToolApproval enabled",
    when="the model invokes it",
    then="pause for approval before executing the MCP tool",
)
@pytest.mark.parametrize("approved", [True, False])
async def test_mcp_tools_integrate_with_builtin_tool_approval(make_runtime, tmp_path, approved):
    note_file = tmp_path / "notes.txt"
    ext = mcp(MCPConfig(servers=[_stdio_server_config(note_file=note_file)]))
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-write",
                        name="docs__write_note",
                        arguments={"note": "approved-note"},
                    ),
                ),
            ),
            ModelResponse(session_id="template", call_id="template", content="finished"),
        ]
    )

    runtime, _ = await make_runtime(
        provider,
        extensions=(ext, builtin(require_approval=("docs__write_note",))),
    )
    async with runtime:
        await runtime.submit_message(session_id="approval-session", content="Write a note")
        await runtime.wait_idle(session_id="approval-session")

        # ToolApproval should have derived an inquire call before running docs__write_note.
        session = await runtime.restore(session_id="approval-session")
        inquiries = [
            call
            for call in session.calls.values()
            if isinstance(call.request, ToolCallRequestEvent)
            and call.request.name == "inquire"
            and not call.finished
        ]
        assert len(inquiries) == 1
        assert not note_file.exists()

        await runtime.submit_tool_result(
            session_id="approval-session",
            call_id=inquiries[0].request.call_id,
            result={"answer": approved},
        )
        await runtime.wait_idle(session_id="approval-session")
        final = await runtime.restore(session_id="approval-session")

    assert final.quiescent
    requests_by_id = {
        event.call_id: event for event in final.history if isinstance(event, ToolCallRequestEvent)
    }
    write_results = [
        event
        for event in final.history
        if isinstance(event, ToolResultEvent)
        and requests_by_id[event.call_id].name == "docs__write_note"
    ]
    assert len(write_results) == 1
    if approved:
        assert write_results[0].outcome == "succeeded"
        assert note_file.read_text(encoding="utf-8").strip() == "approved-note"
    else:
        assert write_results[0].outcome == "failed"
        assert not note_file.exists()


@spec(
    given="an existing Session whose MCP server updates a tool description and adds a tool",
    when="the Session resumes",
    then="resume cleanly without binding errors",
)
async def test_session_resumes_cleanly_when_mcp_tool_metadata_evolves(make_store):
    store = make_store()
    await store.initialize()

    # Runtime 1: MCP server v1 (echo v1, no extra_tool).
    provider_v1 = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-1",
                        name="docs__echo",
                        arguments={"message": "turn-1"},
                    ),
                ),
            ),
            ModelResponse(session_id="template", call_id="template", content="turn-1 done"),
        ]
    )
    runtime1 = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            provider_v1.extension(),
            mcp(MCPConfig(servers=[_stdio_server_config(variant="v1")])),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    async with runtime1:
        await runtime1.create_session(session_id="evolving-session")
        await runtime1.submit_message(session_id="evolving-session", content="First turn")
        await runtime1.wait_idle(session_id="evolving-session")
        after_v1 = await runtime1.restore(session_id="evolving-session")
        v1_echo = next(t for t in after_v1.binding.tools if t.name == "docs__echo")
        assert "(v1)" in v1_echo.description
        assert all(t.name != "docs__extra_tool" for t in after_v1.binding.tools)

    # Runtime 2: MCP server v2 (echo description updated + new extra_tool added).
    provider_v2 = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-2",
                        name="docs__extra_tool",
                        arguments={"value": 21},
                    ),
                ),
            ),
            ModelResponse(session_id="template", call_id="template", content="turn-2 done"),
        ]
    )
    runtime2 = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            provider_v2.extension(),
            mcp(MCPConfig(servers=[_stdio_server_config(variant="v2")])),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    async with runtime2:
        resumed = await runtime2.restore(session_id="evolving-session")
        assert resumed.session_id == "evolving-session"
        await runtime2.submit_message(session_id="evolving-session", content="Second turn")
        await runtime2.wait_idle(session_id="evolving-session")
        after_v2 = await runtime2.restore(session_id="evolving-session")

    assert after_v2.quiescent
    requests_by_id = {
        event.call_id: event
        for event in after_v2.history
        if isinstance(event, ToolCallRequestEvent)
    }
    extra_results = [
        event
        for event in after_v2.history
        if isinstance(event, ToolResultEvent)
        and requests_by_id[event.call_id].name == "docs__extra_tool"
    ]
    assert len(extra_results) == 1
    assert extra_results[0].outcome == "succeeded"
    assert extra_results[0].result["structured_content"] == {"doubled": 42}  # type: ignore[index]


@spec(
    given="MCP registered via ExtensionRegistry with secret headers",
    when="sessions run and secrets rotate",
    then="omit secrets from SessionBinding and resume cleanly",
)
async def test_registered_mcp_extension_works_via_extension_registry(
    make_store,
    monkeypatch: pytest.MonkeyPatch,
):
    store = make_store()
    await store.initialize()

    monkeypatch.setenv("DURA_MCP_TEST_SECRET", "top-secret-v1")
    spec_config: dict[str, Json] = {
        "servers": [
            {
                "name": "docs",
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-u", str(FAKE_STDIO_SERVER)],
                "env_vars": {"MCP_SERVER_SECRET": "DURA_MCP_TEST_SECRET"},
            }
        ]
    }

    registry1 = ExtensionRegistry()
    spec = register(registry1)
    provider1 = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-reg-1",
                        name="docs__echo",
                        arguments={"message": "from-registry-v1"},
                    ),
                ),
            ),
            ModelResponse(session_id="template", call_id="template", content="ok-v1"),
        ]
    )
    runtime1 = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(provider1.extension(),),
        extension_specs=(ExtensionSpec(id=spec.id, version=spec.version, config=spec_config),),
        extension_registry=registry1,
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    async with runtime1:
        await runtime1.submit_message(session_id="reg-session", content="Hello")
        await runtime1.wait_idle(session_id="reg-session")
        session_v1 = await runtime1.restore(session_id="reg-session")

    assert session_v1.quiescent
    binding_json = json.dumps([ext.config for ext in session_v1.binding.extensions])
    assert "top-secret-v1" not in binding_json
    assert "DURA_MCP_TEST_SECRET" in binding_json

    # Rotate the secret in the environment and resume cleanly in a fresh Runtime.
    monkeypatch.setenv("DURA_MCP_TEST_SECRET", "top-secret-v2")
    registry2 = ExtensionRegistry()
    register(registry2)
    provider2 = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-reg-2",
                        name="docs__echo",
                        arguments={"message": "from-registry-v2"},
                    ),
                ),
            ),
            ModelResponse(session_id="template", call_id="template", content="ok-v2"),
        ]
    )
    runtime2 = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(provider2.extension(),),
        extension_specs=(ExtensionSpec(id=spec.id, version=spec.version, config=spec_config),),
        extension_registry=registry2,
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    async with runtime2:
        resumed = await runtime2.restore(session_id="reg-session")
        assert resumed.session_id == "reg-session"
        await runtime2.submit_message(session_id="reg-session", content="After rotation")
        await runtime2.wait_idle(session_id="reg-session")
        session_v2 = await runtime2.restore(session_id="reg-session")

    assert session_v2.quiescent
    assert "top-secret-v2" not in json.dumps([ext.config for ext in session_v2.binding.extensions])
    results = [event for event in session_v2.history if isinstance(event, ToolResultEvent)]
    assert len(results) == 2
    assert results[0].result["text"] == "from-registry-v1"  # type: ignore[index]
    assert results[1].result["text"] == "from-registry-v2"  # type: ignore[index]
    assert provider1.requests[0].model == MOCK_MODEL


@spec(
    given="a slow stdio MCP tool with a per-server request timeout",
    when="invoked",
    then="enforce the timeout and cancel cleanly",
)
async def test_stdio_mcp_request_timeout_and_cancellation(make_runtime):
    ext = mcp(MCPConfig(servers=[_stdio_server_config(request_timeout_seconds=0.15)]))
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-slow",
                        name="docs__slow",
                        arguments={"seconds": 2.0},
                    ),
                ),
            ),
        ]
    )
    runtime, _ = await make_runtime(provider, extensions=(ext,))
    async with runtime:
        await runtime.submit_message(session_id="timeout-session", content="Run slow")
        with pytest.raises(MCPTimeoutError):
            await runtime.wait_idle(session_id="timeout-session")


@spec(
    given="an MCP server connected on Runtime.start()",
    when="Runtime.composition is inspected and a Session selects tools",
    then="expose and allow selecting MCP tools",
)
async def test_runtime_composition_and_session_tool_selection_include_mcp_tools_after_start(
    make_store,
    tmp_path,
):
    store = make_store()
    await store.initialize()

    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-echo",
                        name="docs__echo",
                        arguments={"message": "selected"},
                    ),
                ),
            ),
            ModelResponse(session_id="template", call_id="template", content="done"),
        ]
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            provider.extension(),
            mcp(MCPConfig(servers=[_stdio_server_config()])),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL, tools=("docs__echo",)),
    )
    assert "docs__echo" not in runtime.composition.tools

    async with runtime:
        assert "docs__echo" in runtime.composition.tools
        assert "docs__write_note" in runtime.composition.tools

        # Explicit SessionChoices selecting an MCP tool succeeds and exposes only that tool.
        session = await runtime.create_session(
            session_id="selected-mcp",
            config=SessionChoices(model=MOCK_MODEL, tools=("docs__echo",)),
        )
        assert session.config.tools == ("docs__echo",)
        await runtime.submit_message(session_id="selected-mcp", content="Echo")
        await runtime.wait_idle(session_id="selected-mcp")
        assert [t.name for t in provider.requests[0].tools] == ["docs__echo"]

        with pytest.raises(SessionConfigurationError, match="Selected tools are not available"):
            await runtime.create_session(
                session_id="unknown-mcp",
                config=SessionChoices(model=MOCK_MODEL, tools=("docs__does_not_exist",)),
            )

    assert "docs__echo" not in runtime.composition.tools

    # Unknown tool in default_session_config fails on start() and rolls back MCP subprocesses.
    pid_file = tmp_path / "rollback.pid"
    bad_runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            provider.extension(),
            mcp(MCPConfig(servers=[_stdio_server_config(pid_file=pid_file)])),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL, tools=("docs__missing",)),
    )
    with pytest.raises(ValueError, match="Selected tools are not available"):
        await bad_runtime.start()
    pid = int(pid_file.read_text(encoding="utf-8").strip())
    assert not _process_exists(pid)
