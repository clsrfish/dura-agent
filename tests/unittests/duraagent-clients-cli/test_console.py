"""Interactive CLI console loop and command dispatch contracts."""

import asyncio
import json
import logging
import os
import sys
from unittest.mock import Mock

import pytest
from aiohttp import ClientConnectionError

from duraagent.clients.cli import console
from duraagent.clients.cli.transport import Connection, ServiceError
from duraagent.services.protocol import RequestError
from tests._support.spec import spec


async def commands(*lines):
    for line in lines:
        yield line


@spec(
    given="named endpoints",
    when="commands run until quit",
    then="each hits its target",
)
async def test_console_selects_an_endpoint_on_every_command(capsys):
    left, right = Mock(spec_set=Connection), Mock(spec_set=Connection)
    left.status.return_value = {"session_id": "left"}
    right.status.return_value = {"session_id": "right"}
    await console.run(
        {"left": left, "right": right},
        commands(
            "runtimes",
            "left session status same",
            "right session status same",
            "left session status same",
            "quit",
            "right session status never",
        ),
    )
    assert left.status.await_count == 2
    right.status.assert_awaited_once_with(session_id="same")
    output = capsys.readouterr().out
    assert json.loads(output.splitlines()[0]) == {"runtimes": ["left", "right"]}
    assert output.count('"session_id": "left"') == 2
    assert output.count('"session_id": "right"') == 1


@spec(
    given="a failing console command",
    when="run",
    then="it logs the error and stays connected",
)
@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("left session send same 'unterminated", "error: No closing quotation"),
        ("missing session status same", "error: Unknown Runtime endpoint: 'missing'; use runtimes"),
        ("left session resume absent", "error: [session_not_found] Unknown Session"),
    ],
)
async def test_command_errors_are_logged_and_do_not_disconnect_client(
    line, message, capsys, caplog
):
    endpoint = Mock(spec_set=Connection)
    endpoint.resume.side_effect = RequestError(code="session_not_found", message="Unknown Session")
    endpoint.status.return_value = {"session_id": "same"}
    await console.run({"left": endpoint}, commands(line, "left session status same"))
    output = capsys.readouterr()
    assert caplog.record_tuples == [(console.__name__, logging.ERROR, message)]
    assert output.err == ""
    assert json.loads(output.out) == {"session_id": "same"}
    endpoint.status.assert_awaited_once_with(session_id="same")
    endpoint.send.assert_not_called()
    endpoint.submit_tool_result.assert_not_called()


@spec(
    given="bad console args",
    when="parsed",
    then="usage prints to stderr and client stays up",
)
@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("left", "required"),
        ("left session receipt same call NaN", "error:"),
        ("left login", "invalid choice"),
    ],
)
async def test_argument_errors_use_stderr_and_do_not_disconnect_client(
    line, message, capsys, caplog
):
    endpoint = Mock(spec_set=Connection)
    endpoint.status.return_value = {"session_id": "same"}
    await console.run({"left": endpoint}, commands(line, "left session status same"))
    output = capsys.readouterr()
    assert "usage:" in output.err and message in output.err
    assert caplog.records == []
    assert json.loads(output.out) == {"session_id": "same"}
    endpoint.status.assert_awaited_once_with(session_id="same")
    endpoint.send.assert_not_called()
    endpoint.submit_tool_result.assert_not_called()


@spec(
    given="blank lines, help, and EOF",
    when="run in console",
    then="no endpoint is called",
)
async def test_blank_help_and_eof_do_not_call_the_core(capsys):
    endpoint = Mock(spec_set=Connection)
    await console.run({"left": endpoint}, commands("", "help", "left --help"))
    output = capsys.readouterr()
    assert "<runtime> <command>" in output.err
    assert "session" in output.out
    assert endpoint.mock_calls == []


@spec(
    given="a transport error",
    when="running a command",
    then="it logs without retry and stays up",
)
@pytest.mark.parametrize(
    "failure",
    [
        ServiceError("HTTP 500: Internal service failure"),
        ClientConnectionError("Connection lost"),
        OSError("Socket unavailable"),
        TimeoutError(),
    ],
)
async def test_transport_errors_leave_console_available_without_retry(failure, capsys, caplog):
    endpoint = Mock(spec_set=Connection)
    endpoint.send.side_effect = failure
    endpoint.status.return_value = {"session_id": "same"}
    await console.run(
        {"left": endpoint},
        commands(
            "left session send same message --event-id evt-1",
            "left session status same",
            "quit",
        ),
    )
    output = capsys.readouterr()
    assert caplog.record_tuples == [
        (console.__name__, logging.ERROR, f"error: {str(failure) or type(failure).__name__}")
    ]
    assert output.err == ""
    assert json.loads(output.out) == {"session_id": "same"}
    endpoint.send.assert_awaited_once_with(session_id="same", content="message", input_id="evt-1")
    endpoint.status.assert_awaited_once_with(session_id="same")


@spec(
    given="an empty endpoint mapping",
    when="starting the console",
    then="ValueError is raised",
)
async def test_console_requires_a_host_endpoint():
    with pytest.raises(ValueError, match="at least one"):
        await console.run({}, commands())


@spec(
    given="file stdin",
    when="terminal_commands hits EOF",
    then="lines yield and stdin stays open",
)
async def test_terminal_input_handles_eof_without_closing_host_stdin(tmp_path, monkeypatch, capsys):
    source = tmp_path / "commands"
    source.write_text("left status same\n")
    with source.open() as stream:
        monkeypatch.setattr(sys, "stdin", stream)
        assert [line async for line in console.terminal_commands()] == ["left status same"]
        assert not stream.closed
    output = capsys.readouterr()
    assert output.out == "" and output.err == "dura> dura> "


@spec(
    given="a POSIX pipe stdin",
    when="terminal_commands finishes",
    then="blocking mode restores",
)
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX asynchronous pipes")
async def test_pipe_input_restores_host_descriptor_flags(monkeypatch):
    reader, writer = os.pipe()
    try:
        os.write(writer, b"left status same\n")
    finally:
        os.close(writer)
    with os.fdopen(reader) as stream:
        monkeypatch.setattr(sys, "stdin", stream)
        blocking = os.get_blocking(stream.fileno())
        assert [line async for line in console.terminal_commands()] == ["left status same"]
        assert not stream.closed
        assert os.get_blocking(stream.fileno()) == blocking


@spec(
    given="an in-flight console task",
    when="cancelled",
    then="CancelledError propagates once",
)
async def test_client_cancellation_is_not_swallowed_or_retried():
    entered = asyncio.Event()

    async def sending(**kwargs):
        entered.set()
        await asyncio.Event().wait()

    endpoint = Mock(spec_set=Connection)
    endpoint.send.side_effect = sending
    client = asyncio.create_task(
        console.run({"left": endpoint}, commands("left session send same message --event-id evt-1"))
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
    finally:
        client.cancel()
        with pytest.raises(asyncio.CancelledError):
            await client
    endpoint.send.assert_awaited_once_with(session_id="same", content="message", input_id="evt-1")


@spec(
    given="an unexpected endpoint fault",
    when="running console",
    then="the exception propagates",
)
@pytest.mark.parametrize("failure", [ValueError("Invalid history"), LookupError("Internal lookup")])
async def test_console_does_not_swallow_unexpected_endpoint_faults(failure, capsys):
    endpoint = Mock(spec_set=Connection)
    endpoint.resume.side_effect = failure

    async def commands():
        yield "left session resume session"
        yield "left session status session"

    with pytest.raises(type(failure)) as caught:
        await console.run({"left": endpoint}, commands())
    assert caught.value is failure
    endpoint.status.assert_not_called()
    assert capsys.readouterr().out == ""
