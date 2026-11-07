import asyncio
import json
import os
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest

from dura_agent.application import ModelResponse, create_runtime
from dura_agent.clients import cli
from dura_agent.domain import ModelSettings, SessionChoices, ToolProposal, ToolResult
from dura_agent.infrastructure.sqlite import SqliteStore
from dura_agent.testing import MockModelProvider
from examples import copilot


async def test_cli_and_python_api_share_one_core_and_one_execution(tmp_path, monkeypatch, capsys):
    entered, release = asyncio.Event(), asyncio.Event()
    effects = []
    add = copilot.add

    async def controlled_add(arguments):
        effects.append((os.getpid(), asyncio.get_running_loop()))
        entered.set()
        await release.wait()
        return await add(arguments)

    monkeypatch.setattr(copilot, "add", controlled_add)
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
                    ToolProposal(proposal_id="one", name="add", arguments={"left": 2, "right": 3}),
                ),
            ),
            ModelResponse(session_id="template", call_id="template", content="5"),
        ]
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(copilot.approved_arithmetic(),),
    )
    await runtime.initialize()
    assert (
        await cli.execute(
            cli.parser().parse_args(["create", "shared", "--model", "github_copilot/cli-model"]),
            runtime,
        )
        == 0
    )
    capsys.readouterr()
    assert (
        await cli.execute(
            cli.parser().parse_args(["send", "shared", "Add 2 and 3", "--input-id", "message"]),
            runtime,
        )
        == 3
    )
    report = json.loads(capsys.readouterr().out)
    question_id = report["questions"][0]["question_id"]
    assert (await runtime.inspect(session_id="shared")).required_questions[0].fact_id == question_id
    assert effects == []

    await runtime.answer_question(session_id="shared", question_id=question_id, value=True)
    api_run = asyncio.create_task(runtime.run(session_id="shared"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert await cli.execute(cli.parser().parse_args(["resume", "shared"]), runtime) == 3
        assert json.loads(capsys.readouterr().out)["state"] == "pending"
    finally:
        release.set()
        await asyncio.wait_for(api_run, timeout=5)
    assert effects == [(os.getpid(), asyncio.get_running_loop())]
    assert len(provider.requests) == 2
    before = (await runtime.restore(session_id="shared")).history
    assert await cli.execute(cli.parser().parse_args(["resume", "shared"]), runtime) == 0
    assert json.loads(capsys.readouterr().out)["latest_model_result"]["content"] == "5"
    assert (await runtime.inspect(session_id="shared")).history == before
    assert len([fact for fact in before if isinstance(fact, ToolResult)]) == 1
    initialize.assert_awaited_once()
    assert runtime.provider is provider and runtime.store is store


async def test_clients_can_choose_session_models_without_mutating_shared_defaults(tmp_path, capsys):
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    provider = MockModelProvider(
        [
            ModelResponse(session_id="template", call_id="template", content="one"),
            ModelResponse(session_id="template", call_id="template", content="two"),
        ]
    )
    runtime = create_runtime(store=store, tool_executions=store, provider=provider)
    await runtime.initialize()
    await cli.execute(
        cli.parser().parse_args(
            [
                "create",
                "cli",
                "--model",
                "github_copilot/cli-model",
                "--system-prompt",
                "CLI instructions",
            ]
        ),
        runtime,
    )
    await runtime.create_session(
        session_id="api",
        config=SessionChoices(
            model=ModelSettings(name="github_copilot/api-model"),
            system_prompt="API instructions",
        ),
    )
    await runtime.submit_message(session_id="api", content="API input")
    await runtime.run(session_id="api")
    await cli.execute(cli.parser().parse_args(["send", "cli", "CLI input"]), runtime)
    capsys.readouterr()
    assert [(request.model.name, request.system_prompt) for request in provider.requests] == [
        ("github_copilot/api-model", "API instructions"),
        ("github_copilot/cli-model", "CLI instructions"),
    ]
    assert runtime.defaults == SessionChoices()
    await runtime.create_session(
        session_id="api",
        config=SessionChoices(model=ModelSettings(name="replacement")),
    )
    assert (await runtime.inspect(session_id="api")).config.model.name == "github_copilot/api-model"
    with pytest.raises(ValueError, match="not available"):
        await runtime.create_session(
            session_id="invalid",
            config=SessionChoices(tools=("missing",)),
        )
    assert await store.read_history(session_id="invalid") == ()


async def test_shared_runtime_inspection_does_not_require_execution_binding(tmp_path):
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    writer = create_runtime(
        store=store,
        tool_executions=store,
        provider=MockModelProvider([]),
        extensions=(copilot.approved_arithmetic(),),
    )
    await writer.initialize()
    await writer.create_session(session_id="bound")
    reader = create_runtime(store=store, tool_executions=store, provider=MockModelProvider([]))
    assert (await reader.inspect(session_id="bound")).session_id == "bound"
    with pytest.raises(ValueError, match="binding"):
        await reader.restore(session_id="bound")
