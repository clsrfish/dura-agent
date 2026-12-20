"""CLI tool approval workflow across separate processes."""

import asyncio
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from duraagent.harness.domain import (
    CallStartedEvent,
    ResumeRequestedEvent,
    Session,
    ToolCallRequestEvent,
    ToolResultEvent,
)
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from tests._support.paths import ROOT
from tests._support.spec import spec

FACTORY = "_cli_example_worker:approval"


@pytest.fixture
def application(tmp_path):
    store = SqliteStore(location=tmp_path / "store", now=lambda: datetime.now(UTC))
    journal = tmp_path / "effects.jsonl"

    def command(*arguments, factory=FACTORY, expected=0):
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("_cli_example_worker.py")),
                str(journal),
                "--store",
                str(store.path.parent),
                "--extension",
                "tests._support.local_tools:register",
                "--extension",
                factory,
                *arguments,
            ],
            cwd=ROOT,
            env={
                **os.environ,
                "PYTHONPATH": str(ROOT),
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                "GITHUB_COPILOT_TOKEN_DIR": str(tmp_path / "credentials"),
            },
            text=True,
            capture_output=True,
            timeout=30,
        )
        assert result.returncode == expected, result.stdout + result.stderr
        return json.loads(result.stdout) if result.stdout else None

    def session():
        history = asyncio.run(store.read_history(session_id="approval"))
        return Session.replay(entry.event for entry in history)

    def effects():
        return (
            [json.loads(line) for line in journal.read_text().splitlines()]
            if journal.exists()
            else []
        )

    return command, session, effects


def create(command):
    return command(
        "session",
        "create",
        "--session-id",
        "approval",
        "--model",
        "github-copilot/openai/gpt-4.1",
    )


@spec(
    given="a Session waiting on a tool approval inquiry across separate CLI processes",
    when="answering the inquiry with a receipt and re-submitting resume or duplicate receipts",
    then=(
        "only JSON true executes the tool once across processes, and duplicate receipts are "
        "idempotent"
    ),
)
@pytest.mark.parametrize("answer", ["true", "false", '"false"', "1", "null", '{"approved":true}'])
def test_approval_workflow_survives_separate_cli_processes(application, answer):
    command, session, effects = application
    assert create(command)["calls"] == []
    assert effects() == []
    receipt = command("session", "send", "approval", "Add 2 and 3", "--event-id", "addition-1")
    assert receipt["created"]
    waiting = command("session", "status", "approval")
    inquiry = next(
        call for call in waiting["calls"] if call["kind"] == "tool" and call["start"] is not None
    )
    assert inquiry["start"]["record"]["fields"]["call_id"] == inquiry["call_id"]
    request = session().calls[inquiry["call_id"]].request
    assert request.name == "inquire" and request.origin.key == "approval"
    assert "add" in request.arguments["prompt"]
    assert [entry["kind"] for entry in effects()] == ["model"]
    assert (
        sum(
            isinstance(event, CallStartedEvent) and event.result_spec is not None
            for event in session().history
        )
        == 1
    )

    before = session().history
    assert (
        command("session", "status", "approval", factory="missing:factory")["calls"]
        == waiting["calls"]
    )
    assert command("session", "resume", "approval")["created"]
    assert command("session", "status", "approval")["calls"] == waiting["calls"]
    assert session().history[:-1] == before
    assert isinstance(session().history[-1], ResumeRequestedEvent) and len(effects()) == 1
    completed = command(
        "session",
        "receipt",
        "approval",
        inquiry["call_id"],
        json.dumps({"answer": json.loads(answer)}),
        factory="duraagent.harness.extensions.builtin:register",
    )
    assert completed["created"] and command("session", "status", "approval")["calls"] == []
    calls = effects()
    approved = answer == "true"
    assert [entry["kind"] for entry in calls] == (
        ["model", "tool", "model"] if approved else ["model", "model"]
    )
    assert calls[0]["pid"] != calls[-1]["pid"]
    settled = session()
    assert settled.quiescent and settled.calls == {}
    requests = {
        event.call_id: event for event in settled.history if isinstance(event, ToolCallRequestEvent)
    }
    tool_results = [
        event
        for event in session().history
        if isinstance(event, ToolResultEvent) and requests[event.call_id].name == "add"
    ]
    assert len(tool_results) == 1
    assert tool_results[0].outcome == ("succeeded" if approved else "failed")
    if approved:
        assert tool_results[0].result == 5
        assert settled.history[-1].content == "5"
    else:
        reason = (
            "Tool execution was not approved"
            if answer == "false"
            else "Approval requires a JSON boolean: true or false"
        )
        assert tool_results[0].result == reason
        assert settled.history[-1].content == f"Denied: {reason}"
    assert sum(
        isinstance(event, CallStartedEvent) and event.result_spec is not None
        for event in session().history
    ) == 1 + int(approved)
    accepted_answer = next(
        event
        for event in settled.history
        if isinstance(event, ToolResultEvent) and event.call_id == inquiry["call_id"]
    )
    assert accepted_answer.result == {"answer": json.loads(answer)}

    before = session().history
    resumed = command("session", "resume", "approval")
    assert resumed["created"] and command("session", "status", "approval")["calls"] == []
    before = session().history
    assert len(command("session", "history", "approval")) == len(before)
    duplicate = command(
        "session",
        "receipt",
        "approval",
        inquiry["call_id"],
        json.dumps({"answer": json.loads(answer)}),
    )
    assert duplicate["created"] is False
    assert session().history == before and effects() == calls


@spec(
    given="a Session where one invocation of an approval-gated tool was approved",
    when="a second turn invokes the same tool again",
    then="a distinct approval inquiry is created and required before the second tool call runs",
)
def test_approval_is_scoped_to_each_tool_call_not_the_whole_session(application):
    command, session, effects = application
    create(command)
    assert command("session", "send", "approval", "First addition", "--event-id", "first")[
        "created"
    ]
    first = command("session", "status", "approval")
    first_question = next(
        call for call in first["calls"] if call["kind"] == "tool" and call["start"] is not None
    )
    command(
        "session",
        "receipt",
        "approval",
        first_question["call_id"],
        '{"answer":true}',
    )
    assert command("session", "send", "approval", "Second addition", "--event-id", "second")[
        "created"
    ]
    second = command("session", "status", "approval")
    second_question = next(
        call for call in second["calls"] if call["kind"] == "tool" and call["start"] is not None
    )
    assert second_question != first_question
    assert [item["kind"] for item in effects()] == ["model", "tool", "model", "model"]
    command(
        "session",
        "receipt",
        "approval",
        second_question["call_id"],
        '{"answer":true}',
    )
    history = session().history
    assert (
        sum(
            isinstance(event, ToolCallRequestEvent) and event.name == "inquire" for event in history
        )
        == 2
    )
    requests = [
        event
        for event in history
        if isinstance(event, ToolCallRequestEvent) and event.name == "add"
    ]
    assert len(requests) == 2 and requests[0].call_id != requests[1].call_id
    origin0, origin1 = requests[0].origin, requests[1].origin
    assert origin0 is not None and origin1 is not None
    assert origin0.key == origin1.key == "addition"
    assert origin0.call_id != origin1.call_id
    assert [item["kind"] for item in effects()].count("tool") == 2
