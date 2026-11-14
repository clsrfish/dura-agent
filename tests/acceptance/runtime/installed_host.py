"""Test-only composition copied outside the checkout and run with installed wheels."""

import argparse
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from aiohttp import web

from duraagent.harness.domain import ModelToolCall, ToolResultEvent
from duraagent.harness.extensions.api import BoundTool, Extension, ToolDefinition
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.runtime import ModelDescriptor, ModelResponse, create_runtime
from duraagent.services.bootstrap import create_app
from duraagent.services.testing import create_store


class DeliveryProvider:
    async def models(self):
        return (
            ModelDescriptor(
                provider_id="installed-test",
                provider_type="deterministic",
                vendor="test",
                model_id="delivery",
            ),
        )

    async def complete(self, model_input, *, session_id, call_id):
        completed = sum(isinstance(event, ToolResultEvent) for event in model_input.events)
        tools = ("record_effect", "guarded_effect")
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            content="Installed work completed." if completed >= len(tools) else "",
            tool_calls=(
                (ModelToolCall(tool_call_id=tools[completed], name=tools[completed], arguments={}),)
                if completed < len(tools)
                else ()
            ),
        )


@dataclass(frozen=True)
class NoArguments:
    pass


async def application(location, effects):
    async def record(arguments, *, session_id, call_id):
        # Record every actual invocation, not only unique IDs, to expose repeated effects.
        with effects.open("a") as output:
            output.write(json.dumps({"session_id": session_id, "call_id": call_id}) + "\n")
            output.flush()
            os.fsync(output.fileno())
        return "effect recorded"

    extension = Extension(
        id="delivery-effects",
        version="1",
        tools=tuple(
            BoundTool(
                definition=ToolDefinition(name=name),
                arguments_type=NoArguments,
                handler=record,
            )
            for name in ("record_effect", "guarded_effect")
        ),
    )
    store = create_store(location=location, now=lambda: datetime.now(UTC))
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=DeliveryProvider(),
        extensions=(extension, builtin(require_approval=("guarded_effect",))),
    )
    await runtime.initialize()
    return create_app({"main": runtime}, token=os.environ["DURA_AGENT_TOKEN"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--effects", required=True, type=Path)
    parser.add_argument("--port", required=True, type=int)
    args = parser.parse_args()
    web.run_app(
        application(args.store, args.effects),
        host="127.0.0.1",
        port=args.port,
        access_log=None,
        handler_cancellation=False,
        shutdown_timeout=30,
    )
