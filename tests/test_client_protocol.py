import argparse
import json
import os
import subprocess
import sys
from copy import deepcopy
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

import duraagent.harness.extensions.arithmetic as arithmetic_extension
from duraagent.clients import cli
from duraagent.clients.cli.transport import HttpConnection, ServiceError
from duraagent.harness.domain import ToolProposal
from duraagent.harness.runtime import ModelResponse, create_runtime
from duraagent.harness.testing import MockModelProvider
from duraagent.services.application.runtime import RuntimeEndpoint
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from duraagent.services.protocol import RequestError, RuntimeProtocol


@pytest.mark.parametrize(
    "initial",
    [
        {"type": "checkpoint", "cursor": True},
        {"type": "checkpoint", "cursor": -2},
        {"type": "checkpoint", "cursor": "0"},
        {"type": "checkpoint"},
        {"type": "event", "item": {}},
        [],
    ],
)
async def test_live_subscription_requires_a_valid_initial_checkpoint(initial):
    async def events(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive_json(timeout=5)
        await ws.send_json(initial)
        await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/v1/runtimes/main/sessions/session/events", events)
    async with TestServer(app) as server:
        connection = HttpConnection(str(server.make_url("/")), runtime="main", token="test-token")
        with pytest.raises(ServiceError):
            async with connection.events(session_id="session"):
                pytest.fail("Invalid checkpoint must not establish subscription readiness")


@pytest.mark.parametrize(
    ("kind", "position", "message"),
    [
        ("event", 7, "not contiguous"),
        ("event", 5, "not contiguous"),
        ("checkpoint", 6, "checkpoint skips history"),
        ("checkpoint", True, "checkpoint skips history"),
        ("unknown", 5, "Unknown WebSocket envelope"),
    ],
)
async def test_live_client_rejects_gaps_duplicates_and_invalid_checkpoints(kind, position, message):
    async def events(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive_json(timeout=5)
        await ws.send_json({"type": "checkpoint", "cursor": 5})
        frame = {"type": kind, "cursor": position}
        if kind == "event":
            frame = {
                "type": "event",
                "item": {
                    "index": position,
                    "recorded_at": "2026-01-01T00:00:00+00:00",
                    "event": {"version": 1, "record": {"type": "UserInputEvent", "fields": {}}},
                },
            }
        await ws.send_json(frame)
        await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/v1/runtimes/main/sessions/session/events", events)
    async with TestServer(app) as server:
        connection = HttpConnection(str(server.make_url("/")), runtime="main", token="test-token")
        async with connection.events(session_id="session") as stream:
            with pytest.raises(ServiceError, match=message):
                await anext(stream)


@pytest.fixture
def snapshot():
    return {
        "session_id": "session",
        "choices": {
            "system_prompt": "",
            "model": {
                "name": "github_copilot/model",
                "reasoning_effort": None,
                "context_window_tokens": None,
            },
            "max_operations_per_run": 16,
            "tools": None,
        },
        "state": "idle",
        "pending_inputs": [],
        "active_calls": [],
        "questions": [],
        "latest_model_result": None,
    }


@pytest.mark.parametrize(
    ("arguments", "method", "parameters"),
    [
        (
            ["create", "session", "--model", "github_copilot/model"],
            "create",
            {
                "session_id": "session",
                "model": "github_copilot/model",
                "system_prompt": "",
                "reasoning_effort": None,
            },
        ),
        (
            ["send", "session", "message", "--input-id", "input"],
            "send",
            {"session_id": "session", "content": "message", "input_id": "input"},
        ),
        (["resume", "session"], "resume", {"session_id": "session"}),
        (["status", "session"], "status", {"session_id": "session"}),
        (["history", "session"], "history", {"session_id": "session"}),
        (
            ["answer", "session", "question", "true"],
            "answer",
            {"session_id": "session", "question_id": "question", "value": True},
        ),
        (
            ["confirm", "session", "call", "--outcome", "succeeded", "--result", '{"total":5}'],
            "confirm",
            {
                "session_id": "session",
                "call_id": "call",
                "outcome": "succeeded",
                "result": {"total": 5},
            },
        ),
    ],
)
async def test_cli_uses_only_protocol_operations(arguments, method, parameters, snapshot, capsys):
    connection = Mock(spec_set=RuntimeProtocol)
    response = [] if method == "history" else snapshot
    getattr(connection, method).return_value = response
    assert await cli.execute(cli.parser().parse_args(arguments), connection) == 0
    assert json.loads(capsys.readouterr().out) == response
    getattr(connection, method).assert_awaited_once_with(**parameters)
    assert len(connection.mock_calls) == 1


@pytest.mark.parametrize(
    ("state", "code"),
    [("idle", 0), ("failed", 1), ("pending", 3), ("waiting", 3), ("unresolved", 3)],
)
async def test_client_maps_protocol_state_without_inspecting_runtime(state, code, snapshot, capsys):
    connection = Mock(spec_set=RuntimeProtocol)
    snapshot["state"] = state
    connection.resume.return_value = snapshot
    assert await cli.execute(cli.parser().parse_args(["resume", "session"]), connection) == code
    assert json.loads(capsys.readouterr().out)["state"] == state
    connection.status.return_value = snapshot
    assert await cli.execute(cli.parser().parse_args(["status", "session"]), connection) == 0


async def test_client_can_change_protocol_endpoints_without_a_core(snapshot, capsys):
    first, second = Mock(spec_set=RuntimeProtocol), Mock(spec_set=RuntimeProtocol)
    first.status.return_value = deepcopy(snapshot)
    second.status.return_value = deepcopy(snapshot)
    second.status.return_value["choices"]["model"]["name"] = "github_copilot/second"
    arguments = cli.parser().parse_args(["status", "session"])
    for connection in (first, second, first):
        assert await cli.execute(arguments, connection) == 0
        assert json.loads(capsys.readouterr().out) == connection.status.return_value
    assert first.status.await_count == 2 and second.status.await_count == 1


async def test_protocol_errors_are_not_replaced_by_success_output(capsys):
    connection = Mock(spec_set=RuntimeProtocol)
    connection.resume.side_effect = LookupError("Unknown Session")
    with pytest.raises(LookupError, match="Unknown Session"):
        await cli.execute(cli.parser().parse_args(["resume", "missing"]), connection)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("command", ["login", "unsupported"])
async def test_non_protocol_commands_cannot_trigger_execution(command, capsys):
    connection = Mock(spec_set=RuntimeProtocol)
    with pytest.raises(RequestError):
        await cli.execute(argparse.Namespace(command=command), connection)
    assert connection.mock_calls == []
    assert capsys.readouterr().out == ""


def test_client_imports_without_core_implementations():
    script = """
import sys
for module in (
    'duraagent.harness',
    'duraagent.harness.runtime', 'duraagent.harness.domain', 'duraagent.services.infrastructure',
    'duraagent.harness.extensions', 'duraagent.harness.codec', 'duraagent.harness.testing',
    'duraagent.services.application.runtime', 'duraagent.harness.bootstrap', 'litellm',
    'duraagent.services.interfaces.server',
):
    sys.modules[module] = None
from duraagent.clients import cli
from duraagent.clients.cli import console
assert cli.parser().parse_args(['status', 'session']).command == 'status'
assert callable(console.run)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": ""},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


async def test_runtime_endpoint_returns_detached_json_data(tmp_path):
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ToolProposal(proposal_id="one", name="add", arguments={"left": 2, "right": 3}),
                ),
            ),
        ]
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(arithmetic_extension.approved_arithmetic(),),
    )
    await runtime.initialize()
    connection: RuntimeProtocol = RuntimeEndpoint(runtime)
    with pytest.raises(RequestError) as error:
        await connection.send(session_id="missing", content="Do not implicitly create")
    assert error.value.code == "session_not_found"
    assert await store.read_history(session_id="missing") == ()
    created = await connection.create(session_id="session", model="github_copilot/model")
    assert json.loads(json.dumps(created, allow_nan=False)) == created
    waiting = await connection.send(session_id="session", content="Add 2 and 3", input_id="input")
    assert waiting["state"] == "waiting"
    assert json.loads(json.dumps(waiting, allow_nan=False)) == waiting
    original = deepcopy(waiting)
    waiting["questions"][0]["value"]["arguments"]["left"] = 999
    waiting["active_calls"][0]["dependencies"].clear()
    waiting["choices"]["model"]["name"] = "changed"
    refreshed = await connection.status(session_id="session")
    original.pop("admission")
    assert refreshed == original
    history = await connection.history(session_id="session")
    assert json.loads(json.dumps(history, allow_nan=False)) == history
    history[0]["event"].clear()
    assert (await connection.history(session_id="session"))[0]["event"]
    assert len(provider.requests) == 1
