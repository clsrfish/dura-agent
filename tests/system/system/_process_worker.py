"""Real-process recovery driver; barriers only wrap public execution ports."""

import asyncio
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import cast

from duraagent.harness.domain import (
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelSettings,
    ModelToolCall,
    SessionChoices,
    ToolResultEvent,
)
from duraagent.harness.extensions.api import BoundProvider, BoundTool, Extension, ToolDefinition
from duraagent.harness.runtime import (
    ModelDescriptor,
    ModelResponse,
    RuntimeStore,
    ToolExecutions,
    create_runtime,
)
from duraagent.services.testing import create_store


@dataclass(frozen=True)
class Arguments:
    value: str


async def main():
    root = Path(sys.argv[1])
    pause_at = sys.argv[2]
    paused = False

    def barrier(boundary):
        nonlocal paused
        if boundary != pause_at or paused:
            return
        paused = True
        print(f"READY {boundary}", flush=True)
        if sys.stdin.readline().strip() != "resume":
            raise RuntimeError("Recovery barrier was closed without release")

    def record(name, value):
        with (root / name).open("a") as stream:
            stream.write(json.dumps(value) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    class Provider:
        async def models(self):
            return (
                ModelDescriptor(
                    provider_id="process",
                    provider_type="deterministic",
                    vendor="test",
                    model_id="recovery",
                ),
            )

        async def complete(self, model_context, *, session_id, call_id):
            record("model.jsonl", call_id)
            done = any(isinstance(event, ToolResultEvent) for event in model_context.events)
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content="done" if done else "",
                tool_calls=()
                if done
                else (
                    ModelToolCall(tool_call_id="write-1", name="write", arguments={"value": "a"}),
                ),
            )

    async def write(arguments, context):
        journal = root / "effects.jsonl"
        previous = (
            [json.loads(line) for line in journal.read_text().splitlines()]
            if journal.exists()
            else []
        )
        if not any(item["call_id"] == context.call_id for item in previous):
            record("effects.jsonl", {"call_id": context.call_id, "value": arguments.value})
            barrier("effect-applied")
        return 7

    store = create_store(
        location=root / "storage",
        now=lambda: datetime.fromisoformat((root / "clock").read_text()),
    )

    class Boundaries:
        def __getattr__(self, name):
            return getattr(store, name)

        async def stage_result(self, **kwargs):
            result = await store.stage_result(**kwargs)
            if isinstance(result.response, ModelResponse):
                barrier("model-staged")
            return result

        async def complete_tool_call(self, **kwargs):
            result = await store.complete_tool_call(**kwargs)
            barrier("ledger-completed")
            return result

        async def append(self, **kwargs):
            await store.append(**kwargs)
            if kwargs.get("consume_result") is not None:
                for event in kwargs["events"]:
                    if isinstance(event, ModelResultEvent):
                        barrier("model-final-committed")
                    elif isinstance(event, ToolResultEvent):
                        barrier("tool-final-committed")

    ports = Boundaries()
    runtime = create_runtime(
        store=cast(RuntimeStore, ports),
        tool_executions=cast(ToolExecutions, ports),
        default_session_config=SessionChoices(model=ModelSettings(name="process/test/recovery")),
        extensions=(
            Extension(
                id="tools",
                version="1",
                providers=(
                    BoundProvider(
                        provider_id="process",
                        provider_type="deterministic",
                        provider=Provider(),
                    ),
                ),
                tools=(
                    BoundTool(
                        definition=ToolDefinition(
                            name="write",
                            description="Write one durable effect",
                            input_schema={
                                "type": "object",
                                "properties": {"value": {"type": "string"}},
                                "required": ["value"],
                                "additionalProperties": False,
                            },
                        ),
                        arguments_type=Arguments,
                        handler=write,
                    ),
                ),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", event_id="input", content="Write")
    barrier("input-admitted")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    print(
        json.dumps(
            {
                "events": [event.event_id for event in session.history],
                "active": session.active_call is not None,
                "waiting": session.active_call is not None and session.active_call.waiting,
                "model_pending": isinstance(session.next_request(), ModelCallRequestEvent),
                "tool_results": [
                    {
                        "outcome": event.outcome,
                        "result": event.result,
                    }
                    for event in session.history
                    if isinstance(event, ToolResultEvent)
                ],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
