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
from duraagent.harness.extensions.github_copilot import GitHubCopilotProvider
from duraagent.harness.runtime import ModelResponse
from tests._support import local_tools
from tests._support.service_harness import main


def approval(registry):
    return tuple(
        replace(spec, config={"require_approval": ["add"]}) if spec.id == "builtin" else spec
        for spec in register(registry)
    )


def run() -> int:
    journal = Path(sys.argv[1])

    def record(kind, **values):
        with journal.open("a") as output:
            output.write(json.dumps({"kind": kind, "pid": os.getpid(), **values}) + "\n")

    async def complete(self, model_context, *, session_id, call_id):
        record("model", call_id=call_id)
        last = model_context.events[-1]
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

    original_add = local_tools.add

    async def add(arguments, context):
        record("tool", left=arguments.left, right=arguments.right)
        return await original_add(arguments, context)

    def no_network(*args, **kwargs):
        raise AssertionError("Approval example acceptance must not access the network")

    with (
        patch.object(GitHubCopilotProvider, "complete", complete),
        patch.object(local_tools, "add", add),
        patch.object(httpx.Client, "send", no_network),
        patch.object(httpx.AsyncClient, "send", no_network),
    ):
        return main(sys.argv[2:])


if __name__ == "__main__":
    raise SystemExit(run())
