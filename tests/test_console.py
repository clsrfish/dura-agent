import asyncio
import json
import os
import select
import signal
import subprocess
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

import duraagent.harness.extensions.arithmetic as arithmetic_extension
from duraagent.clients.cli import console
from duraagent.harness.domain import ToolProposal
from duraagent.harness.runtime import ModelResponse
from duraagent.harness.testing import MockModelProvider
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from duraagent.services.protocol import RequestError, RuntimeProtocol
from examples import shared_runtime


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
        ("left answer same question NaN", "error:"),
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
    endpoint.answer.assert_not_called()


async def test_blank_help_and_eof_do_not_call_the_core(capsys):
    endpoint = Mock(spec_set=RuntimeProtocol)
    await console.run({"left": endpoint}, commands("", "help", "left --help"))
    output = capsys.readouterr()
    assert "<runtime> <command>" in output.err
    assert "create" in output.out
    assert endpoint.mock_calls == []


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


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX asynchronous pipes")
def test_host_console_entrypoint_keeps_distinct_stores_and_restores_after_restart(tmp_path):
    arguments = [
        sys.executable,
        "-m",
        "examples.shared_runtime",
        "--runtime",
        f"left={tmp_path / 'left'}",
        "--runtime",
        f"right={tmp_path / 'right'}",
    ]

    def invoke(lines):
        result = subprocess.run(
            arguments,
            input=lines,
            cwd=Path(__file__).parents[1],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
        assert "error:" not in result.stderr
        reports, output, decoder = [], result.stdout.strip(), json.JSONDecoder()
        while output:
            report, end = decoder.raw_decode(output)
            reports.append(report)
            output = output[end:].lstrip()
        return reports

    reports = invoke(
        "left create same --model github_copilot/left\n"
        "right create same --model github_copilot/right\n"
        "left status same\nright status same\nquit\n"
    )
    assert len(reports) == 4
    assert reports[0] == reports[2] and reports[1] == reports[3]
    assert reports[2]["choices"]["model"]["name"] == "github_copilot/left"
    assert reports[3]["choices"]["model"]["name"] == "github_copilot/right"
    assert invoke("left status same\nright status same\nquit\n") == reports[2:]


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


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX terminal input and signals")
def test_idle_host_exits_on_interrupt_without_a_blocked_input_thread(tmp_path):
    with subprocess.Popen(
        [sys.executable, "-m", "examples.shared_runtime", "--runtime", f"left={tmp_path}"],
        cwd=Path(__file__).parents[1],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as process:
        try:
            ready, _, _ = select.select([process.stderr], [], [], 10)
            assert ready and process.stderr.read(6) == b"dura> "
            process.send_signal(signal.SIGINT)
            assert process.wait(timeout=5) == 130
            assert b"Interrupted" in process.stderr.read()
        finally:
            process.stdin.close()
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--runtime", "missing-separator"],
        ["--runtime", "=store"],
        ["--runtime", "left="],
        ["--runtime", "left=one", "--runtime", "left=two"],
    ],
)
def test_host_validates_locations_before_starting_runtimes(arguments, monkeypatch):
    start = AsyncMock()
    monkeypatch.setattr(shared_runtime, "run", start)
    with pytest.raises(SystemExit) as error:
        shared_runtime.main(arguments)
    assert error.value.code == 2
    start.assert_not_called()


async def test_live_host_shares_runtimes_across_console_and_python_clients(
    tmp_path, monkeypatch, capsys, network_hosts
):
    entered, release = asyncio.Event(), asyncio.Event()
    effects, initialized = [], []
    initialize, add = SqliteStore.initialize, arithmetic_extension.add

    async def initialize_store(store):
        initialized.append(store.path)
        await initialize(store)

    async def controlled_add(arguments):
        effects.append((arguments.left, arguments.right))
        entered.set()
        await release.wait()
        return await add(arguments)

    monkeypatch.setattr(SqliteStore, "initialize", initialize_store)
    monkeypatch.setattr(arithmetic_extension, "add", controlled_add)
    providers = [
        MockModelProvider(
            [
                ModelResponse(
                    session_id="template",
                    call_id="template",
                    content="",
                    tool_calls=(
                        ToolProposal(
                            proposal_id="one",
                            name="add",
                            arguments={"left": 2, "right": 3},
                        ),
                    ),
                ),
                ModelResponse(session_id="template", call_id="template", content=content),
            ]
        )
        for content in ("5", "Not approved")
    ]
    provider_iterator = iter(providers)
    monkeypatch.setattr(shared_runtime, "CopilotProvider", lambda: next(provider_iterator))
    connections = await network_hosts(
        {
            "left": tmp_path / "left",
            "right": tmp_path / "right",
        }
    )
    await console.run(
        connections,
        commands(
            "left create same --model github_copilot/model",
            "right create same --model github_copilot/model",
            'left send same "Add 2 and 3" --input-id same-input',
            "quit",
        ),
    )
    capsys.readouterr()
    left = await connections["left"].status(session_id="same")
    right = await connections["right"].send(
        session_id="same",
        content="Add 2 and 3",
        input_id="same-input",
    )
    assert left["state"] == right["state"] == "waiting"
    assert effects == []
    executing = asyncio.create_task(
        connections["left"].answer(
            session_id="same",
            question_id=left["questions"][0]["question_id"],
            value=True,
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        await console.run(connections, commands("left resume same", "right status same", "quit"))
        output = capsys.readouterr().out
        assert '"state": "pending"' in output and '"state": "waiting"' in output
        assert not executing.done()
    finally:
        release.set()
        await asyncio.wait_for(executing, timeout=5)
    assert (await executing)["latest_model_result"]["content"] == "5"
    await console.run(
        connections,
        commands(
            f"right answer same {right['questions'][0]['question_id']} false",
            "quit",
        ),
    )
    assert (await connections["right"].status(session_id="same"))["state"] == "idle"
    retry = await connections["left"].send(
        session_id="same",
        content="Retry after console exit",
        input_id="same-input",
    )
    assert retry["admission"]["created"] is False
    assert effects == [(2, 3)]
    assert len(initialized) == 2 and len(set(initialized)) == 2
    assert [len(provider.requests) for provider in providers] == [2, 2]


@pytest.fixture
async def network_hosts():
    async with AsyncExitStack() as stack:

        async def open_host(locations):
            return await stack.enter_async_context(shared_runtime.connect(locations))

        yield open_host
