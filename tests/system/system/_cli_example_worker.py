"""Run the real approval example and CLI with an offline, audited model boundary."""

import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import httpx

from duraagent.harness.domain import ModelToolCall, ToolResultEvent
from duraagent.harness.extensions.builtin import register
from duraagent.harness.extensions.github_copilot._provider import GitHubCopilotProvider
from duraagent.harness.runtime import ModelResponse
from examples import arithmetic as arithmetic_extension
from tests._support.service_harness import main


def approval(registry):
    return replace(register(registry), config={"require_approval": ["add"]})


def run() -> int:
    journal = Path(sys.argv[1])

    def record(kind, **values):
        with journal.open("a") as output:
            output.write(json.dumps({"kind": kind, "pid": os.getpid(), **values}) + "\n")

    async def complete(self, model_input, *, session_id, call_id):
        record("model", call_id=call_id)
        last = model_input.events[-1]
        if isinstance(last, ToolResultEvent):
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content=str(last.result)
                if last.outcome == "succeeded"
                else f"Denied: {last.result}",
            )
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            content="",
            tool_calls=(
                ModelToolCall(
                    tool_call_id="addition", name="add", arguments={"left": 2, "right": 3}
                ),
            ),
        )

    original_add = arithmetic_extension.add

    async def add(arguments, *, session_id, call_id):
        record("tool", left=arguments.left, right=arguments.right)
        return await original_add(arguments, session_id=session_id, call_id=call_id)

    def no_network(*args, **kwargs):
        raise AssertionError("Approval example acceptance must not access the network")

    with (
        patch.object(GitHubCopilotProvider, "complete", complete),
        patch.object(arithmetic_extension, "add", add),
        patch.object(httpx.Client, "send", no_network),
        patch.object(httpx.AsyncClient, "send", no_network),
    ):
        return main(sys.argv[2:])


if __name__ == "__main__":
    raise SystemExit(run())
