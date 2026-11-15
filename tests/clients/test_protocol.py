import argparse
import json
import logging
import os
import subprocess
import sys
from copy import deepcopy
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import ClientConnectionError, web
from aiohttp.test_utils import TestServer
from jsonschema import Draft202012Validator, ValidationError

from duraagent.clients import cli
from duraagent.clients.cli._wire import (
    INPUT_RECEIPT_SCHEMA,
    MODELS_SCHEMA,
    SESSION_SCHEMA,
    SESSIONS_SCHEMA,
)
from duraagent.clients.cli.transport import Connection, HttpConnection, ServiceError
from duraagent.services.protocol import RequestError


@pytest.mark.parametrize("transport", ["http", "websocket"])
@pytest.mark.parametrize(
    ("code", "status"),
    [
        ("unauthorized", 401),
        ("runtime_not_found", 404),
        ("invalid_request", 400),
        ("session_not_found", 404),
        ("session_exists", 409),
        ("binding_mismatch", 409),
        ("execution_conflict", 409),
    ],
)
async def test_service_errors_survive_each_client_transport(transport, code, status):
    async def reject(request):
        error = {"code": code, "message": "Rejected"}
        if transport == "http":
            return web.json_response({"error": error}, status=status)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive_json()
        await ws.send_json({"type": "error", "error": error})
        await ws.close(code=1008)
        return ws

    app = web.Application()
    app.router.add_get("/v1/runtimes/main/sessions/session", reject)
    app.router.add_get("/v1/runtimes/main/sessions/session/events", reject)
    async with TestServer(app) as server:
        connection = HttpConnection(str(server.make_url("/")), runtime="main", token="test")
        with pytest.raises(RequestError) as caught:
            if transport == "http":
                await connection.status(session_id="session")
            else:
                async with connection.events(session_id="session"):
                    pytest.fail("A rejected subscription must not become ready")
        assert caught.value.code == code and caught.value.message == "Rejected"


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
        "version": 1,
        "config": {
            "system_prompt": "",
            "model": {
                "name": "github-copilot/openai/model",
                "reasoning_effort": None,
                "context_window_tokens": None,
            },
            "max_operations_per_run": 16,
            "tools": None,
            "extension_config": {},
        },
        "metadata": {},
        "pending_inputs": [],
        "calls": [],
    }


def test_resources_and_admission_receipts_have_distinct_wire_contracts(snapshot):
    receipt = {"session_id": "session", "event_id": "input", "created": True}
    Draft202012Validator(SESSION_SCHEMA).validate(snapshot)
    Draft202012Validator(INPUT_RECEIPT_SCHEMA).validate(receipt)
    with pytest.raises(ValidationError):
        Draft202012Validator(SESSION_SCHEMA).validate(receipt)
    with pytest.raises(ValidationError):
        Draft202012Validator(INPUT_RECEIPT_SCHEMA).validate(snapshot)
    for extra in ("state", "latest_model_result", "admission"):
        with pytest.raises(ValidationError):
            Draft202012Validator(SESSION_SCHEMA).validate({**snapshot, extra: None})


@pytest.mark.parametrize(
    "payload",
    [
        {},
        ["github-copilot/openai/model"],
        [{"name": "github-copilot/openai/model"}],
        [{"name": "x", "provider_id": "", "provider_type": "p", "vendor": "v", "model_id": "m"}],
    ],
)
async def test_model_catalog_requires_complete_identity_resources(payload):
    with pytest.raises(ValidationError):
        Draft202012Validator(MODELS_SCHEMA).validate(payload)

    async def models(request):
        return web.json_response(payload)

    app = web.Application()
    app.router.add_get("/v1/runtimes/main/models", models)
    async with TestServer(app) as server:
        connection = HttpConnection(str(server.make_url("/")), runtime="main", token="test-token")
        with pytest.raises(ValidationError):
            await connection.models()


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"sessions": []},
        ["session"],
        [{}],
        [{"session_id": None}],
        [{"session_id": 1}],
        [{"session_id": ""}],
        [{"session_id": " \n\t"}],
        [{"session_id": "session", "state": "idle"}],
        [{"session_id": "session"}, {"session_id": "session"}],
    ],
)
async def test_session_directory_requires_unique_identity_resources(payload):
    with pytest.raises(ValidationError):
        Draft202012Validator(SESSIONS_SCHEMA).validate(payload)

    async def sessions(request):
        return web.json_response(payload)

    app = web.Application()
    app.router.add_get("/v1/runtimes/main/sessions", sessions)
    async with TestServer(app) as server:
        connection = HttpConnection(str(server.make_url("/")), runtime="main", token="test-token")
        with pytest.raises(ValidationError):
            await connection.sessions()


@pytest.mark.parametrize(
    ("arguments", "method", "parameters"),
    [
        (["models"], "models", {}),
        (["sessions"], "sessions", {}),
        (
            ["create", "session", "--model", "github-copilot/openai/model"],
            "create",
            {
                "session_id": "session",
                "model": "github-copilot/openai/model",
            },
        ),
        (
            ["send", "session", "message", "--input-id", "input"],
            "send",
            {"session_id": "session", "content": "message", "input_id": "input"},
        ),
        (["resume", "session"], "resume", {"session_id": "session", "input_id": None}),
        (["status", "session"], "status", {"session_id": "session"}),
        (["history", "session"], "history", {"session_id": "session"}),
        (
            ["resume", "session", "--input-id", "resume-1"],
            "resume",
            {"session_id": "session", "input_id": "resume-1"},
        ),
        (
            ["receipt", "session", "call", '{"total":5}'],
            "submit_tool_result",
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
    connection = Mock(spec_set=Connection)
    response = (
        []
        if method in {"models", "sessions", "history"}
        else snapshot
        if method in {"create", "status"}
        else {"session_id": "session", "event_id": "input", "created": True}
    )
    getattr(connection, method).return_value = response
    assert await cli.execute(cli.parser().parse_args(arguments), connection) == 0
    assert json.loads(capsys.readouterr().out) == response
    getattr(connection, method).assert_awaited_once_with(**parameters)
    assert len(connection.mock_calls) == 1


@pytest.mark.parametrize("created", [False, True])
async def test_client_reports_admission_without_querying_or_waiting(created, capsys):
    connection = Mock(spec_set=Connection)
    receipt = {"session_id": "session", "event_id": "resume", "created": created}
    connection.resume.return_value = receipt
    assert await cli.execute(cli.parser().parse_args(["resume", "session"]), connection) == 0
    assert json.loads(capsys.readouterr().out) == receipt
    assert len(connection.mock_calls) == 1


async def test_client_can_change_protocol_endpoints_without_a_core(snapshot, capsys):
    first, second = Mock(spec_set=Connection), Mock(spec_set=Connection)
    first.status.return_value = deepcopy(snapshot)
    second.status.return_value = deepcopy(snapshot)
    second.status.return_value["config"]["model"]["name"] = "github-copilot/openai/second"
    arguments = cli.parser().parse_args(["status", "session"])
    for connection in (first, second, first):
        assert await cli.execute(arguments, connection) == 0
        assert json.loads(capsys.readouterr().out) == connection.status.return_value
    assert first.status.await_count == 2 and second.status.await_count == 1


async def test_protocol_errors_are_not_replaced_by_success_output(capsys):
    connection = Mock(spec_set=Connection)
    connection.resume.side_effect = LookupError("Unknown Session")
    with pytest.raises(LookupError, match="Unknown Session"):
        await cli.execute(cli.parser().parse_args(["resume", "missing"]), connection)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "failure",
    [
        RequestError(code="session_not_found", message="Unknown Session"),
        ServiceError("HTTP 500: Internal service failure"),
        ClientConnectionError("Connection lost"),
        ValueError("Invalid response"),
        ValidationError("Invalid resource"),
        OSError("Socket unavailable"),
        TimeoutError(),
    ],
)
async def test_cli_request_failures_are_logged_without_success_output(
    failure, monkeypatch, capsys, caplog
):
    connection = Mock(spec_set=Connection)
    connection.models.side_effect = failure
    monkeypatch.setattr(cli, "HttpConnection", Mock(return_value=connection))
    assert await cli.run(cli.parser().parse_args(["models"])) == 1
    assert caplog.record_tuples == [
        (cli.__name__, logging.ERROR, f"error: {str(failure) or type(failure).__name__}")
    ]
    assert capsys.readouterr() == ("", "")
    connection.models.assert_awaited_once_with()


def test_cli_interrupt_preserves_exit_code(monkeypatch, capsys):
    run = AsyncMock(side_effect=KeyboardInterrupt)
    monkeypatch.setattr(cli, "run", run)
    assert cli.main(["models"]) == 130
    run.assert_awaited_once()
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("command", ["login", "unsupported"])
async def test_non_protocol_commands_cannot_trigger_execution(command, capsys):
    connection = Mock(spec_set=Connection)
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
    'duraagent.services.bootstrap', 'duraagent.services.interfaces',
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
