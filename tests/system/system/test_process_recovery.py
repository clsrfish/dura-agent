"""Cross-process crash recovery and lease isolation."""

import json
import selectors
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests._support.paths import ROOT
from tests._support.spec import spec

NOW = datetime(2030, 1, 1, tzinfo=UTC)
TIMEOUT = 20


@pytest.fixture
def worker(tmp_path):
    (tmp_path / "clock").write_text(NOW.isoformat())
    processes = []

    def start(pause_at=""):
        process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(Path(__file__).with_name("_process_worker.py")),
                str(tmp_path),
                pause_at,
            ],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        processes.append(process)
        return process

    yield start
    for process in processes:
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=TIMEOUT)


def wait_ready(process, boundary):
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdout, selectors.EVENT_READ)
        assert selector.select(TIMEOUT), f"Worker did not reach {boundary}"
    line = process.stdout.readline()
    assert line == f"READY {boundary}\n", line or process.stderr.read()
    assert process.poll() is None


def finish(process, *, resume=False):
    stdout, stderr = process.communicate("resume\n" if resume else None, timeout=TIMEOUT)
    assert process.returncode == 0, stderr
    return json.loads(stdout.strip())


def records(root, name):
    path = root / name
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def assert_completed(state, root):
    assert not state["active"] and not state["model_pending"]
    assert len(state["events"]) == len(set(state["events"]))
    assert state["tool_results"] == [{"outcome": "succeeded", "result": 7}]
    effects = records(root, "effects.jsonl")
    assert len(effects) == 1 and effects[0]["value"] == "a"
    assert effects[0]["call_id"]
    invocations = records(root, "model.jsonl")
    assert len(invocations) == len(set(invocations)) == 2


@spec(
    given="a worker process killed at a durable execution boundary",
    when="the lease expires and a new worker process runs",
    then="the Session finishes from durable evidence with the tool effect applied exactly once",
)
@pytest.mark.parametrize(
    "boundary",
    [
        "input-admitted",
        "model-staged",
        "effect-applied",
        "ledger-completed",
        "model-final-committed",
        "tool-final-committed",
    ],
)
def test_killed_process_recovers_only_from_durable_evidence(worker, tmp_path, boundary):
    original = worker(boundary)
    wait_ready(original, boundary)
    original.kill()
    original.communicate(timeout=TIMEOUT)
    assert original.returncode != 0
    (tmp_path / "clock").write_text((NOW + timedelta(seconds=61)).isoformat())

    restored = finish(worker())
    assert_completed(restored, tmp_path)
    assert finish(worker()) == restored
    assert_completed(restored, tmp_path)


@spec(
    given="a live worker holding the active lease at a staged model boundary",
    when="a second worker process attempts to advance the Session before the owner resumes",
    then=(
        "the second process does not advance or execute effects while the original owner finishes "
        "cleanly"
    ),
)
def test_second_process_cannot_advance_a_session_with_a_live_owner(worker, tmp_path):
    owner = worker("model-staged")
    wait_ready(owner, "model-staged")
    competing = finish(worker())
    assert competing["active"] and not competing["waiting"] and not competing["tool_results"]
    assert len(records(tmp_path, "model.jsonl")) == 1
    assert records(tmp_path, "effects.jsonl") == []
    completed = finish(owner, resume=True)
    assert_completed(completed, tmp_path)
