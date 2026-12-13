"""Embedded agent example configuration and contract checks."""

from argparse import Namespace
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from duraagent.harness.domain import ModelResultEvent, ResumeRequestedEvent
from examples import embedded_agent
from tests._support.spec import spec


@spec(
    given="embedded_agent args",
    when="run executes",
    then="it runs without local tools",
)
@pytest.mark.parametrize("message", ["Hello", None])
async def test_example_runs_a_conversation_without_local_tools(
    tmp_path, monkeypatch, capsys, message
):
    session = Mock()
    session.next_request.return_value = None
    session.history = (ModelResultEvent(session_id="demo", call_id="model", content="Hello"),)
    runtime = AsyncMock()
    runtime.restore.return_value = session
    create = Mock(return_value=runtime)
    monkeypatch.setattr(embedded_agent, "create_runtime", create)
    args = Namespace(
        model="github-copilot/openai/model",
        provider_id="github-copilot",
        store=tmp_path,
        session="demo",
        message=message,
        input_id="input",
    )

    await embedded_agent.run(args)

    configuration = create.call_args.kwargs
    assert configuration.get("extensions", ()) == ()
    assert configuration["default_session_config"].tools is None
    assert configuration["default_session_config"].system_prompt == "Answer briefly."
    assert configuration["default_session_config"].model.name == args.model
    runtime.initialize.assert_awaited_once()
    runtime.start.assert_awaited_once()
    if message is not None:
        runtime.submit_message.assert_awaited_once_with(
            session_id="demo", content=message, event_id="input"
        )
        runtime.submit_event.assert_not_awaited()
    else:
        runtime.submit_message.assert_not_awaited()
        event = runtime.submit_event.await_args.args[0]
        assert isinstance(event, ResumeRequestedEvent)
        assert event.session_id == "demo"
    runtime.wait_idle.assert_awaited_once_with(session_id="demo")
    runtime.close.assert_awaited_once()
    assert capsys.readouterr() == ("Hello\n", "")


@spec(
    given="model and message CLI args",
    when="main runs",
    then="embedded_agent defaults are used",
)
def test_entrypoint_uses_embedded_agent_defaults(monkeypatch):
    run = AsyncMock()
    monkeypatch.setattr(embedded_agent, "run", run)
    monkeypatch.setattr(
        "sys.argv",
        ["embedded_agent", "--model", "github-copilot/openai/model", "--message", "Hello"],
    )

    embedded_agent.main()

    run.assert_awaited_once()
    args = run.await_args.args[0]
    assert args.store == Path(".local/embedded-agent-example")
    assert args.session == "embedded-agent-example"
    assert args.provider_id == "github-copilot"
    assert args.message == "Hello"
