import asyncio
import json
import logging
import os
import select
import signal
import subprocess
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from duraagent.clients.cli import console
from duraagent.harness.domain import ModelToolCall
from duraagent.harness.extensions.api import BoundProvider, Extension, ExtensionSpec
from duraagent.harness.runtime import ModelResponse
from duraagent.harness.testing import MockModelProvider
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from examples import arithmetic as arithmetic_extension

example = spec_from_file_location(
    "shared_runtime_example", Path(__file__).resolve().parents[2] / "examples/shared_runtime.py"
)
assert example is not None and example.loader is not None
shared_runtime = module_from_spec(example)
example.loader.exec_module(shared_runtime)


def register_provider(registry, provider):
    @dataclass(frozen=True)
    class Settings:
        pass

    registry.register(
        "test-provider",
        "1",
        Settings,
        lambda settings: Extension(
            id="test-provider",
            version="1",
            providers=(
                BoundProvider(
                    provider_id="github-copilot", provider_type="mock", provider=provider
                ),
            ),
        ),
    )
    return ExtensionSpec(id="test-provider", version="1")


async def commands(*lines):
    for line in lines:
        yield line


async def eventually(read, predicate):
    async with asyncio.timeout(10):
        while True:
            value = await read()
            if predicate(value):
                return value
            await asyncio.sleep(0.01)


async def inquiry_resource(connection):
    return await eventually(
        lambda: connection.status(session_id="same"),
        lambda resource: any(
            call["kind"] == "tool"
            and call["request"]["record"]["fields"]["name"] == "inquire"
            and call["start"] is not None
            and call["result"] is None
            for call in resource["calls"]
        ),
    )


async def final_history(connection):
    return await eventually(
        lambda: connection.history(session_id="same"),
        lambda history: (
            history[-1]["event"]["record"]["type"] == "ModelResultEvent"
            and not history[-1]["event"]["record"]["fields"]["tool_calls"]["tuple"]
        ),
    )


@pytest.mark.parametrize(
    ("module", "arguments", "message"),
    [
        (
            "duraagent.clients.cli",
            ["models"],
            "Connection requires an HTTP(S) URL, Runtime name and token",
        ),
        (
            "duraagent.services",
            ["serve"],
            "Set DURA_AGENT_TOKEN to a random secret of at least 32 characters",
        ),
        (
            "duraagent.clients.web",
            ["--service-url", "file:///invalid"],
            "--service-url must be an HTTP(S) origin without credentials or a path",
        ),
    ],
)
def test_command_errors_remain_on_stderr_without_logging_configuration(module, arguments, message):
    result = subprocess.run(
        [sys.executable, "-m", module, *arguments],
        env={**os.environ, "DURA_AGENT_TOKEN": "", "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == f"error: {message}\n"


@pytest.mark.parametrize(
    ("failure", "level", "message", "code"),
    [
        (KeyboardInterrupt(), logging.WARNING, "Interrupted", 130),
        (ValueError("Invalid runtime"), logging.ERROR, "error: Invalid runtime", 1),
        (TimeoutError(), logging.ERROR, "error: TimeoutError", 1),
    ],
)
def test_example_failures_are_logged_with_original_exit_codes(
    failure, level, message, code, tmp_path, monkeypatch, capsys, caplog
):
    run = AsyncMock(side_effect=failure)
    monkeypatch.setattr(shared_runtime, "run", run)
    assert shared_runtime.main(["--runtime", f"left={tmp_path}"]) == code
    assert caplog.record_tuples == [(shared_runtime.__name__, level, message)]
    assert capsys.readouterr() == ("", "")
    run.assert_awaited_once_with({"left": tmp_path})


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
            cwd=Path(__file__).resolve().parents[2],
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
        "left create same --model github-copilot/openai/left\n"
        "right create same --model github-copilot/openai/right\n"
        "left status same\nright status same\nquit\n"
    )
    assert len(reports) == 4
    assert reports[0] == reports[2] and reports[1] == reports[3]
    assert reports[2]["config"]["model"]["name"] == "github-copilot/openai/left"
    assert reports[3]["config"]["model"]["name"] == "github-copilot/openai/right"
    assert invoke("left status same\nright status same\nquit\n") == reports[2:]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX terminal input and signals")
def test_idle_host_exits_on_interrupt_without_a_blocked_input_thread(tmp_path):
    with subprocess.Popen(
        [sys.executable, "-m", "examples.shared_runtime", "--runtime", f"left={tmp_path}"],
        cwd=Path(__file__).resolve().parents[2],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as process:
        try:
            ready, _, _ = select.select([process.stderr], [], [], 10)
            assert ready and process.stderr.read(6) == b"dura> "
            process.send_signal(signal.SIGINT)
            assert process.wait(timeout=5) == 130
            assert process.stderr.read() == b"Interrupted\n"
            assert process.stdout.read() == b""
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

    async def controlled_add(arguments, *, session_id, call_id):
        effects.append((arguments.left, arguments.right))
        entered.set()
        await release.wait()
        return await add(arguments, session_id=session_id, call_id=call_id)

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
                        ModelToolCall(
                            tool_call_id="one",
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
    monkeypatch.setattr(
        shared_runtime,
        "register",
        lambda registry: register_provider(registry, next(provider_iterator)),
    )
    connections = await network_hosts(
        {
            "left": tmp_path / "left",
            "right": tmp_path / "right",
        }
    )
    await console.run(
        connections,
        commands(
            "left create same --model github-copilot/openai/model",
            "right create same --model github-copilot/openai/model",
            'left send same "Add 2 and 3" --input-id same-input',
            "quit",
        ),
    )
    capsys.readouterr()
    left = await inquiry_resource(connections["left"])
    assert (
        await connections["right"].send(
            session_id="same",
            content="Add 2 and 3",
            input_id="same-input",
        )
    )["created"]
    right = await inquiry_resource(connections["right"])
    assert effects == []
    left_inquiry = next(
        call for call in left["calls"] if call["kind"] == "tool" and call["start"] is not None
    )
    right_inquiry = next(
        call for call in right["calls"] if call["kind"] == "tool" and call["start"] is not None
    )
    executing = asyncio.create_task(
        connections["left"].submit_tool_result(
            session_id="same",
            call_id=left_inquiry["call_id"],
            result={"answer": True},
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        await console.run(connections, commands("left status same", "right status same", "quit"))
        output = capsys.readouterr().out
        assert output.count('"status": "executing"') == 2
        assert (await asyncio.wait_for(executing, timeout=5))["created"]
    finally:
        release.set()
        await asyncio.wait_for(executing, timeout=5)
    history = await final_history(connections["left"])
    assert history[-1]["event"]["record"]["fields"]["content"] == "5"
    await console.run(
        connections,
        commands(
            f"right receipt same {right_inquiry['call_id']} "
            """'{"answer":false}'""",
            "quit",
        ),
    )
    await final_history(connections["right"])
    retry = await connections["left"].send(
        session_id="same",
        content="Retry after console exit",
        input_id="same-input",
    )
    assert retry["created"] is False
    assert effects == [(2, 3)]
    assert len(initialized) == 2 and len(set(initialized)) == 2
    assert [len(provider.requests) for provider in providers] == [2, 2]


async def test_provider_failure_over_http_keeps_console_and_host_available(
    tmp_path, monkeypatch, capsys, network_hosts
):
    failure = RuntimeError("Provider rejected request")
    provider = MockModelProvider([failure])
    monkeypatch.setattr(
        shared_runtime, "register", lambda registry: register_provider(registry, provider)
    )
    connections = await network_hosts({"left": tmp_path})
    await console.run(
        connections,
        commands(
            "left create same --model github-copilot/openai/model",
            "left send same message --input-id first",
            "quit",
        ),
    )
    output = capsys.readouterr()
    assert output.err == ""
    decoder = json.JSONDecoder()
    _, end = decoder.raw_decode(output.out.lstrip())
    receipt = json.loads(output.out.lstrip()[end:])
    assert receipt == {"session_id": "same", "event_id": "first", "created": True}
    history = await final_history(connections["left"])
    assert history[-1]["event"]["record"]["fields"]["outcome"] == "failed"
    assert history[-1]["event"]["record"]["fields"]["error"] == str(failure)
    await console.run(connections, commands("left status same", "quit"))
    inspected = json.loads(capsys.readouterr().out)
    assert inspected == await connections["left"].status(session_id="same")
    assert inspected["calls"] == []
    assert len(provider.requests) == 1


@pytest.fixture
async def network_hosts():
    async with AsyncExitStack() as stack:

        async def open_host(locations):
            return await stack.enter_async_context(shared_runtime.connect(locations))

        yield open_host
