"""Run the real approval example and CLI with an offline, audited model boundary."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
from _service_harness import main

from duraagent.harness.application import ModelResponse
from duraagent.harness.domain import ToolProposal, ToolResult
from duraagent.service.infrastructure.llm.providers.copilot import CopilotProvider
from examples import copilot


def run() -> int:
    journal = Path(sys.argv[1])

    def record(kind, **values):
        with journal.open("a") as output:
            output.write(json.dumps({"kind": kind, "pid": os.getpid(), **values}) + "\n")

    async def complete(self, context):
        record("model", call_id=context.request.call_id)
        last = context.model_input.facts[-1]
        if isinstance(last, ToolResult):
            return ModelResponse(
                session_id=context.session_id,
                call_id=context.request.call_id,
                content=str(last.result)
                if last.outcome == "succeeded"
                else f"Denied: {last.result}",
            )
        return ModelResponse(
            session_id=context.session_id,
            call_id=context.request.call_id,
            content="",
            tool_calls=(
                ToolProposal(proposal_id="addition", name="add", arguments={"left": 2, "right": 3}),
            ),
        )

    original_add = copilot.add

    async def add(arguments):
        record("tool", left=arguments.left, right=arguments.right)
        return await original_add(arguments)

    def no_network(*args, **kwargs):
        raise AssertionError("Approval example acceptance must not access the network")

    with (
        patch.object(CopilotProvider, "complete", complete),
        patch.object(copilot, "add", add),
        patch.object(httpx.Client, "send", no_network),
        patch.object(httpx.AsyncClient, "send", no_network),
    ):
        return main(sys.argv[2:])


if __name__ == "__main__":
    raise SystemExit(run())
