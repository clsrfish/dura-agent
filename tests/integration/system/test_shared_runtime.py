"""Shared Runtime coordination across multiple attached clients."""

import asyncio
import json
import os
from datetime import UTC, datetime
from typing import cast
from unittest.mock import AsyncMock

import pytest

from duraagent.clients import cli
from duraagent.clients.cli.transport import Connection
from duraagent.harness.domain import (
    ModelResultEvent,
    ModelSettings,
    ModelToolCall,
    SessionChoices,
    ToolCallRequestEvent,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.runtime import ModelResponse, SessionBindingError, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.application.runtime import RuntimeEndpoint
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from duraagent.services.protocol import RequestError
from tests._support import local_tools
from tests._support.spec import spec


@pytest.fixture
async def host():
    runtimes = []

    async def start(runtime):
        runtimes.append(runtime)
        await runtime.start()

    yield start
    for runtime in runtimes:
        await runtime.close()


@spec(
    given="CLI and API on one runtime",
    when="driving a session",
    then="one core executes once",
)
async def test_cli_and_python_api_share_one_core_and_one_execution(
    tmp_path, monkeypatch, capsys, host
):
    entered, release = asyncio.Event(), asyncio.Event()
    effects = []
    add = local_tools.add

    async def controlled_add(arguments, context):
        effects.append((os.getpid(), asyncio.get_running_loop()))
        entered.set()
        await release.wait()
        return await add(arguments, context)

    monkeypatch.setattr(local_tools, "add", controlled_add)
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    initialize = AsyncMock(wraps=store.initialize)
    monkeypatch.setattr(store, "initialize", initialize)
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="one", name="add", arguments={"left": 2, "right": 3}
                    ),
                ),
            ),
            ModelResponse(session_id="template", call_id="template", content="5"),
        ]
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            local_tools.extension(),
            builtin(require_approval=("add",)),
            provider.extension(),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    await host(runtime)
    connection = cast(Connection, RuntimeEndpoint(runtime))
    assert (
        await cli.execute(
            cli.parser().parse_args(
                [
                    "session",
                    "create",
                    "--session-id",
                    "shared",
                    "--model",
                    "mock/vendor/cli-model",
                ]
            ),
            connection,
        )
        == 0
    )
    capsys.readouterr()
    assert (
        await cli.execute(
            cli.parser().parse_args(
                ["session", "send", "shared", "Add 2 and 3", "--event-id", "message"]
            ),
            connection,
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["created"]
    await runtime.wait_idle(session_id="shared")
    report = await connection.status(session_id="shared")
    inquiry = next(
        call for call in report["calls"] if call["kind"] == "tool" and call["start"] is not None
    )
    inquiry_start = inquiry["start"]
    assert isinstance(inquiry_start, dict)
    record = inquiry_start["record"]
    assert isinstance(record, dict)
    fields = record["fields"]
    assert isinstance(fields, dict)
    call_id = fields["call_id"]
    inspected_start = (await runtime.inspect(session_id="shared")).calls[inquiry["call_id"]].start
    assert inspected_start is not None
    assert inspected_start.call_id == call_id
    assert effects == []

    api_run = asyncio.create_task(
        connection.submit_tool_result(
            session_id="shared",
            call_id=inquiry["call_id"],
            result={"answer": True},
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert (
            await cli.execute(cli.parser().parse_args(["session", "status", "shared"]), connection)
            == 0
        )
        current = json.loads(capsys.readouterr().out)
        assert any(
            call["start"] is not None and call["result"] is None for call in current["calls"]
        )
    finally:
        release.set()
        await asyncio.wait_for(api_run, timeout=5)
    await runtime.wait_idle(session_id="shared")
    assert effects == [(os.getpid(), asyncio.get_running_loop())]
    assert len(provider.requests) == 2
    before = (await runtime.restore(session_id="shared")).history
    assert (
        await cli.execute(cli.parser().parse_args(["session", "resume", "shared"]), connection) == 0
    )
    assert json.loads(capsys.readouterr().out)["created"]
    await runtime.wait_idle(session_id="shared")
    assert isinstance(before[-1], ModelResultEvent)
    assert before[-1].content == "5"
    assert (await runtime.inspect(session_id="shared")).history[:-1] == before
    assert len([event for event in before if isinstance(event, ToolResultEvent)]) == 2
    initialize.assert_awaited_once()
    assert runtime.composition.providers["mock"].provider is provider and runtime.store is store


@spec(
    given="per-session models from CLI and API",
    when="run",
    then="runtime defaults stay intact",
)
async def test_clients_can_choose_session_models_without_mutating_shared_defaults(
    tmp_path, capsys, host
):
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    provider = MockModelProvider(
        [
            ModelResponse(session_id="template", call_id="template", content="one"),
            ModelResponse(session_id="template", call_id="template", content="two"),
        ]
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(provider.extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    await host(runtime)
    connection = cast(Connection, RuntimeEndpoint(runtime))
    await cli.execute(
        cli.parser().parse_args(
            [
                "session",
                "create",
                "--session-id",
                "cli",
                "--model",
                "mock/vendor/cli-model",
            ]
        ),
        connection,
    )
    await connection.create(
        session_id="api",
        model="mock/vendor/api-model",
    )
    await connection.send(session_id="api", content="API input")
    await runtime.wait_idle(session_id="api")
    await cli.execute(cli.parser().parse_args(["session", "send", "cli", "CLI input"]), connection)
    await runtime.wait_idle(session_id="cli")
    capsys.readouterr()
    assert [request.model.name for request in provider.requests] == [
        "mock/vendor/api-model",
        "mock/vendor/cli-model",
    ]
    assert runtime.defaults == SessionChoices(
        model=MOCK_MODEL,
    )
    await runtime.create_session(
        session_id="api",
        config=SessionChoices(model=ModelSettings(name="replacement")),
    )
    assert (await runtime.inspect(session_id="api")).config.model.name == "mock/vendor/api-model"
    with pytest.raises(ValueError, match="not available"):
        await runtime.create_session(
            session_id="invalid",
            config=SessionChoices(model=MOCK_MODEL, tools=("missing",)),
        )
    assert await store.read_history(session_id="invalid") == ()


@spec(
    given="a reader with different extensions",
    when="inspecting",
    then="status works not restore",
)
async def test_shared_runtime_inspection_does_not_require_execution_binding(tmp_path):
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    writer = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            local_tools.extension(),
            builtin(require_approval=("add",)),
            MockModelProvider([]).extension(),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await writer.initialize()
    await writer.create_session(session_id="bound")
    reader = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(MockModelProvider([]).extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    assert (await RuntimeEndpoint(reader).status(session_id="bound"))["session_id"] == "bound"
    with pytest.raises(SessionBindingError):
        await reader.restore(session_id="bound")


@spec(
    given="two runtimes sharing a session_id",
    when="CLI and API run",
    then="states stay isolated",
)
async def test_cli_and_python_clients_target_multiple_runtimes_with_the_same_session_id(
    tmp_path, capsys, host
):
    runtimes, providers, connections = {}, {}, {}
    for name in ("left", "right"):
        store = SqliteStore(location=tmp_path / name, now=lambda: datetime.now(UTC))
        provider = MockModelProvider(
            [
                ModelResponse(session_id="template", call_id="template", content=f"API {name}"),
                ModelResponse(session_id="template", call_id="template", content=f"CLI {name}"),
            ]
        )
        runtime = create_runtime(
            store=store,
            tool_executions=store,
            extensions=(provider.extension(),),
            default_session_config=SessionChoices(model=MOCK_MODEL, system_prompt=name),
        )
        await runtime.initialize()
        await host(runtime)
        runtimes[name], providers[name] = runtime, provider
        connections[name] = RuntimeEndpoint(runtime)
        assert (
            await cli.execute(
                cli.parser().parse_args(
                    [
                        "session",
                        "create",
                        "--session-id",
                        "same-session",
                        "--model",
                        f"mock/vendor/{name}",
                    ]
                ),
                connections[name],
            )
            == 0
        )
        capsys.readouterr()

    for name, connection in connections.items():
        await connection.send(
            session_id="same-session",
            content=f"API input {name}",
            input_id="same-api-input",
        )
        await runtimes[name].wait_idle(session_id="same-session")

    arguments = cli.parser().parse_args(
        [
            "session",
            "send",
            "same-session",
            "CLI input",
            "--event-id",
            "same-cli-input",
        ]
    )
    histories = {}
    for name, runtime in runtimes.items():
        assert await cli.execute(arguments, connections[name]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["created"]
        await runtime.wait_idle(session_id="same-session")
        session = await runtime.inspect(session_id="same-session")
        assert session.history[-1].content == f"CLI {name}"
        histories[name] = session.history
        assert [
            event.content for event in session.history if isinstance(event, UserInputEvent)
        ] == [
            f"API input {name}",
            "CLI input",
        ]
        assert len(providers[name].requests) == 2
        assert all(
            request.model.name == f"mock/vendor/{name}" and request.system_prompt == name
            for request in providers[name].requests
        )
        assert runtime.defaults == SessionChoices(
            model=MOCK_MODEL,
            system_prompt=name,
        )

    for name in ("right", "left"):
        runtime = runtimes[name]
        assert (
            await cli.execute(
                cli.parser().parse_args(["session", "resume", "same-session"]), connections[name]
            )
            == 0
        )
        assert json.loads(capsys.readouterr().out)["created"]
        await runtime.wait_idle(session_id="same-session")
        assert (await runtime.inspect(session_id="same-session")).history[:-1] == histories[name]
        assert len(providers[name].requests) == 2


@spec(
    given="two runtimes sharing a session_id",
    when="routing receipts",
    then="wrong runtime fails",
)
async def test_inquiry_routing_uses_target_runtime_not_session_id_alone(tmp_path, capsys, host):
    runtimes, providers, questions, connections = {}, {}, {}, {}
    for name in ("left", "right"):
        store = SqliteStore(location=tmp_path / name, now=lambda: datetime.now(UTC))
        provider = MockModelProvider(
            [
                ModelResponse(
                    session_id="template",
                    call_id="template",
                    content="",
                    tool_calls=(
                        ModelToolCall(
                            tool_call_id="same-proposal",
                            name="add",
                            arguments={"left": 2, "right": 3},
                        ),
                    ),
                ),
                ModelResponse(
                    session_id="template", call_id="template", content=f"Finished {name}"
                ),
            ]
        )
        runtime = create_runtime(
            store=store,
            tool_executions=store,
            extensions=(
                local_tools.extension(),
                builtin(require_approval=("add",)),
                provider.extension(),
            ),
            default_session_config=SessionChoices(model=ModelSettings(name=f"mock/vendor/{name}")),
        )
        await runtime.initialize()
        await host(runtime)
        await runtime.create_session(session_id="same-session")
        connections[name] = RuntimeEndpoint(runtime)
        assert (
            await cli.execute(
                cli.parser().parse_args(["session", "send", "same-session", "Add 2 and 3"]),
                connections[name],
            )
            == 0
        )
        assert json.loads(capsys.readouterr().out)["created"]
        await runtime.wait_idle(session_id="same-session")
        report = await connections[name].status(session_id="same-session")
        questions[name] = next(
            call for call in report["calls"] if call["kind"] == "tool" and call["start"] is not None
        )
        runtimes[name], providers[name] = runtime, provider

    before = (await runtimes["right"].inspect(session_id="same-session")).history

    def receipt_arguments(name):
        inquiry = questions[name]
        return [
            "session",
            "receipt",
            "same-session",
            inquiry["call_id"],
            '{"answer":true}',
        ]

    with pytest.raises(RequestError) as error:
        await cli.execute(
            cli.parser().parse_args(receipt_arguments("left")),
            connections["right"],
        )
    assert error.value.code == "invalid_request"
    assert (await runtimes["right"].inspect(session_id="same-session")).history == before
    assert await runtimes["right"].store.pending_inputs(session_id="same-session") == ()

    assert (
        await cli.execute(
            cli.parser().parse_args(receipt_arguments("left")),
            connections["left"],
        )
        == 0
    )
    capsys.readouterr()
    right = await runtimes["right"].inspect(session_id="same-session")
    assert right.calls[questions["right"]["call_id"]].start is not None
    assert len(providers["right"].requests) == 1
    await connections["right"].submit_tool_result(
        session_id="same-session",
        call_id=questions["right"]["call_id"],
        result={"answer": False},
    )
    for name, outcome in (("left", "succeeded"), ("right", "failed")):
        await runtimes[name].wait_idle(session_id="same-session")
        session = await runtimes[name].inspect(session_id="same-session")
        requests = {
            event.call_id: event
            for event in session.history
            if isinstance(event, ToolCallRequestEvent)
        }
        result = next(
            event
            for event in session.history
            if isinstance(event, ToolResultEvent) and requests[event.call_id].name == "add"
        )
        assert result.outcome == outcome
        assert session.active_call is None and len(providers[name].requests) == 2
