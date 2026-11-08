import asyncio
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from duraagent.harness.domain import (
    AnswerEvent,
    QuestionEvent,
    Session,
    ToolAssignmentEvent,
    ToolCallRequestEvent,
    ToolResultEvent,
)
from duraagent.services.infrastructure.storage.sqlite import SqliteStore

ROOT = Path(__file__).resolve().parents[2]
FACTORY = "duraagent.harness.extensions.arithmetic:approved_arithmetic"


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
        "create",
        "approval",
        "--model",
        "github_copilot/gpt-4.1",
        "--system-prompt",
        "Use add once, then report its result or denial.",
    )


@pytest.mark.parametrize("answer", ["true", "false", '"false"', "1", "null", '{"approved":true}'])
def test_approval_workflow_survives_separate_cli_processes(application, answer):
    command, session, effects = application
    assert create(command)["state"] == "idle"
    assert effects() == []
    waiting = command("send", "approval", "Add 2 and 3", "--input-id", "addition-1", expected=3)
    assert waiting["state"] == "waiting"
    question = waiting["questions"][0]
    assert question["required"]
    assert question["value"] == {
        "prompt": "Allow this tool call?",
        "tool": "add",
        "arguments": {"left": 2, "right": 3},
    }
    assert [entry["kind"] for entry in effects()] == ["model"]
    assert not any(isinstance(event, ToolAssignmentEvent) for event in session().history)

    before = session().history
    assert command("status", "approval", factory="missing:factory")["questions"] == [question]
    assert command("resume", "approval", expected=3)["questions"] == [question]
    assert session().history == before and len(effects()) == 1
    command(
        "answer",
        "approval",
        question["question_id"],
        answer,
        factory="duraagent.harness.extensions.arithmetic:arithmetic",
        expected=1,
    )
    assert session().history == before and len(effects()) == 1

    completed = command("answer", "approval", question["question_id"], answer)
    assert completed["state"] == "idle" and completed["questions"] == []
    calls = effects()
    approved = answer == "true"
    assert [entry["kind"] for entry in calls] == (
        ["model", "tool", "model"] if approved else ["model", "model"]
    )
    assert calls[0]["pid"] != calls[-1]["pid"]
    tool_results = [event for event in session().history if isinstance(event, ToolResultEvent)]
    assert len(tool_results) == 1
    assert tool_results[0].outcome == ("succeeded" if approved else "failed")
    if approved:
        assert tool_results[0].result == 5
        assert completed["latest_model_result"]["content"] == "5"
    else:
        reason = (
            "Tool execution was not approved"
            if answer == "false"
            else "Approval requires a JSON boolean: true or false"
        )
        assert tool_results[0].result == reason
        assert completed["latest_model_result"]["content"] == f"Denied: {reason}"
    assert sum(isinstance(event, ToolAssignmentEvent) for event in session().history) == int(
        approved
    )
    accepted_answer = next(event for event in session().history if isinstance(event, AnswerEvent))
    assert accepted_answer.name == "approved" and accepted_answer.data_version == 1
    assert accepted_answer.origin_id == "tool-approval"

    before = session().history
    assert command("resume", "approval") == command("status", "approval")
    assert len(command("history", "approval")) == len(before)
    command("answer", "approval", question["question_id"], "true", expected=1)
    assert session().history == before and effects() == calls


def test_approval_is_scoped_to_each_tool_call_not_the_whole_session(application):
    command, session, effects = application
    create(command)
    first = command("send", "approval", "First addition", "--input-id", "first", expected=3)
    first_question = first["questions"][0]["question_id"]
    command("answer", "approval", first_question, "true")
    second = command("send", "approval", "Second addition", "--input-id", "second", expected=3)
    second_question = second["questions"][0]["question_id"]
    assert second_question != first_question
    assert [item["kind"] for item in effects()] == ["model", "tool", "model", "model"]
    command("answer", "approval", second_question, "true")
    history = session().history
    assert sum(isinstance(event, QuestionEvent) for event in history) == 2
    requests = [event for event in history if isinstance(event, ToolCallRequestEvent)]
    assert len(requests) == 2 and requests[0].call_id != requests[1].call_id
    assert requests[0].proposal_id == requests[1].proposal_id == "addition"
    assert [item["kind"] for item in effects()].count("tool") == 2
