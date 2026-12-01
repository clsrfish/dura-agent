import argparse
import json
import logging
from copy import deepcopy
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import ClientConnectionError
from jsonschema import ValidationError

from duraagent.clients import cli
from duraagent.clients.cli.transport import Connection, ServiceError
from duraagent.services.protocol import RequestError
from tests._support.cli_resources import snapshot as snapshot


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
            [
                "create",
                "session",
                "--model",
                "github-copilot/openai/model",
                "--metadata",
                '{"tag":"v1"}',
            ],
            "create",
            {
                "session_id": "session",
                "model": "github-copilot/openai/model",
                "metadata": {"tag": "v1"},
            },
        ),
        (
            ["metadata", "session", '{"tag":"v2","old":null}', "--event-id", "evt-1"],
            "update_metadata",
            {
                "session_id": "session",
                "metadata": {"tag": "v2", "old": None},
                "event_id": "evt-1",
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
        (
            [
                "external-event",
                "session",
                "webhook",
                "pr.opened",
                '{"pr":42}',
                "--event-id",
                "ext-1",
                "--causation-id",
                "cause-1",
                "--correlation-id",
                "corr-1",
            ],
            "submit_external_event",
            {
                "session_id": "session",
                "source": "webhook",
                "name": "pr.opened",
                "value": {"pr": 42},
                "event_id": "ext-1",
                "causation_id": "cause-1",
                "correlation_id": "corr-1",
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
