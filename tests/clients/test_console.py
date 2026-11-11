import asyncio
import json
import os
import sys
from unittest.mock import Mock

import pytest
from aiohttp import ClientConnectionError

from duraagent.clients.cli import console
from duraagent.clients.cli.transport import ServiceError
from duraagent.services.protocol import RequestError, RuntimeProtocol


async def commands(*lines):
    for line in lines:
        yield line


async def test_console_selects_an_endpoint_on_every_command(capsys):
    left, right = Mock(spec_set=RuntimeProtocol), Mock(spec_set=RuntimeProtocol)
    left.status.return_value = {"state": "idle", "session_id": "left"}
    right.status.return_value = {"state": "idle", "session_id": "right"}
    await console.run(
        {"left": left, "right": right},
        commands(
            "runtimes",
            "left status same",
            "right status same",
            "left status same",
            "quit",
            "right status never",
        ),
    )
    assert left.status.await_count == 2
    right.status.assert_awaited_once_with(session_id="same")
    output = capsys.readouterr().out
    assert json.loads(output.splitlines()[0]) == {"runtimes": ["left", "right"]}
    assert output.count('"session_id": "left"') == 2
    assert output.count('"session_id": "right"') == 1


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("left send same 'unterminated", "No closing quotation"),
        ("missing status same", "Unknown Runtime endpoint"),
        ("left", "required"),
        ("left receipt same call start NaN", "error:"),
        ("left login", "invalid choice"),
        ("left resume absent", "Unknown Session"),
    ],
)
async def test_command_errors_are_visible_and_do_not_disconnect_client(line, message, capsys):
    endpoint = Mock(spec_set=RuntimeProtocol)
    endpoint.resume.side_effect = RequestError(code="session_not_found", message="Unknown Session")
    endpoint.status.return_value = {"state": "idle"}
    await console.run({"left": endpoint}, commands(line, "left status same"))
    output = capsys.readouterr()
    assert message in output.err
    assert json.loads(output.out) == {"state": "idle"}
    endpoint.status.assert_awaited_once_with(session_id="same")
    endpoint.send.assert_not_called()
    endpoint.submit_tool_result.assert_not_called()


async def test_blank_help_and_eof_do_not_call_the_core(capsys):
    endpoint = Mock(spec_set=RuntimeProtocol)
    await console.run({"left": endpoint}, commands("", "help", "left --help"))
    output = capsys.readouterr()
    assert "<runtime> <command>" in output.err
    assert "create" in output.out
    assert endpoint.mock_calls == []


@pytest.mark.parametrize(
    "failure",
    [
        ServiceError("HTTP 500: Internal service failure"),
        ClientConnectionError("Connection lost"),
        OSError("Socket unavailable"),
        TimeoutError(),
    ],
)
async def test_transport_errors_leave_console_available_without_retry(failure, capsys):
    endpoint = Mock(spec_set=RuntimeProtocol)
    endpoint.send.side_effect = failure
    endpoint.status.return_value = {"state": "idle"}
    await console.run(
        {"left": endpoint},
        commands("left send same message", "left status same", "quit"),
    )
    output = capsys.readouterr()
    assert f"error: {str(failure) or type(failure).__name__}" in output.err
    assert json.loads(output.out) == {"state": "idle"}
    endpoint.send.assert_awaited_once_with(session_id="same", content="message", input_id=None)
    endpoint.status.assert_awaited_once_with(session_id="same")


async def test_console_requires_a_host_endpoint():
    with pytest.raises(ValueError, match="at least one"):
        await console.run({}, commands())


async def test_terminal_input_handles_eof_without_closing_host_stdin(tmp_path, monkeypatch, capsys):
    source = tmp_path / "commands"
    source.write_text("left status same\n")
    with source.open() as stream:
        monkeypatch.setattr(sys, "stdin", stream)
        assert [line async for line in console.terminal_commands()] == ["left status same"]
        assert not stream.closed
    assert capsys.readouterr().out == ""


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


async def test_client_cancellation_is_not_swallowed_or_retried():
    entered = asyncio.Event()

    async def sending(**kwargs):
        entered.set()
        await asyncio.Event().wait()

    endpoint = Mock(spec_set=RuntimeProtocol)
    endpoint.send.side_effect = sending
    client = asyncio.create_task(
        console.run({"left": endpoint}, commands("left send same message"))
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
    finally:
        client.cancel()
        with pytest.raises(asyncio.CancelledError):
            await client
    endpoint.send.assert_awaited_once_with(session_id="same", content="message", input_id=None)


@pytest.mark.parametrize("failure", [ValueError("Invalid history"), LookupError("Internal lookup")])
async def test_console_does_not_swallow_unexpected_endpoint_faults(failure, capsys):
    endpoint = Mock(spec_set=RuntimeProtocol)
    endpoint.resume.side_effect = failure

    async def commands():
        yield "left resume session"
        yield "left status session"

    with pytest.raises(type(failure)) as caught:
        await console.run({"left": endpoint}, commands())
    assert caught.value is failure
    endpoint.status.assert_not_called()
    assert capsys.readouterr().out == ""
