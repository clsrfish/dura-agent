"""Integration tests for durable Session usage, context occupancy, and tool timing metrics."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import timedelta

from duraagent.clients.cli.transport import HttpConnection
from duraagent.harness.domain import ContextCompactedEvent, ModelResponseMetadata, ModelToolCall
from duraagent.harness.domain.value_objects import ToolDefinition
from duraagent.harness.extensions.api import BoundTool, Extension, Json, ToolContext
from duraagent.harness.runtime import Continue, ModelDescriptor, ModelResponse
from duraagent.harness.testing import MockModelProvider
from duraagent.services.protocol import SessionResource
from tests._support.spec import spec

TOKEN = "test-only-service-token-not-a-credential"

MODEL = ModelDescriptor(
    provider_id="mock",
    provider_type="mock",
    vendor="mock",
    model_id="usage-model",
    display_name="Usage Model",
    max_context_window_tokens=128_000,
)


@dataclass(frozen=True)
class EchoArgs:
    text: str


async def _wait_until_idle(
    client: HttpConnection, session_id: str, timeout: float = 10.0
) -> SessionResource:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        snapshot = await client.status(session_id=session_id)
        if not snapshot["pending_inputs"] and all(
            call["status"] == "completed" for call in snapshot["calls"]
        ):
            return snapshot
        await asyncio.sleep(0.05)
    raise AssertionError(f"Session {session_id} did not become idle within {timeout}s")


@spec(
    given="model turns, tool timing, and compaction",
    when="restarted",
    then="usage persists",
)
async def test_session_usage_metrics_aggregate_tokens_tool_durations_and_survive_restart(
    make_runtime, make_store, serve, storage_clock
):
    shared_store = make_store("session-usage-restart")

    async def slow_echo(arguments: EchoArgs, context: ToolContext) -> Json:
        storage_clock.current += timedelta(milliseconds=125)
        return {"echoed": arguments.text}

    class _CompactOnce:
        id = "usage-compaction"
        version = "1"
        phases = ("before",)

        @property
        def binding(self):
            return {}

        async def intercept(self, session, call_id, point, *, report=None):
            if any(isinstance(event, ContextCompactedEvent) for event in session.history):
                return Continue()
            if len(session.history) < 6:
                return Continue()
            return Continue(
                events=(
                    ContextCompactedEvent(
                        session_id=session.session_id,
                        call_id=call_id,
                        origin_id=point.origin_id,
                        origin_version=point.origin_version,
                        through_event_id=session.history[0].event_id,
                        summary="compacted",
                    ),
                )
            )

    tool_ext = Extension(
        id="usage-tools",
        version="1",
        model_call=(_CompactOnce(),),
        tools=(
            BoundTool(
                definition=ToolDefinition(
                    name="slow_echo",
                    description="Echo text after a short delay",
                    input_schema={
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                        "required": ["text"],
                    },
                ),
                arguments_type=EchoArgs,
                handler=slow_echo,
            ),
        ),
    )

    provider = MockModelProvider(
        models=(MODEL,),
        responses=[
            ModelResponse(
                session_id="placeholder",
                call_id="placeholder",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-1",
                        name="slow_echo",
                        arguments={"text": "hello"},
                    ),
                ),
                metadata=ModelResponseMetadata(input_tokens=1200, output_tokens=150),
            ),
            ModelResponse(
                session_id="placeholder",
                call_id="placeholder",
                content="Done echoing.",
                metadata=ModelResponseMetadata(input_tokens=1600, output_tokens=200),
            ),
            ModelResponse(
                session_id="placeholder",
                call_id="placeholder",
                content="Acknowledged compaction.",
                metadata=ModelResponseMetadata(input_tokens=800, output_tokens=50),
            ),
        ],
    )

    runtime, _ = await make_runtime(provider, extensions=(tool_ext,), store=shared_store)
    url = await serve(runtime)
    client = HttpConnection(url, token=TOKEN)
    await client.create(session_id="usage-1", model=MODEL.name)
    await client.send(session_id="usage-1", content="Run slow_echo")
    snapshot = await _wait_until_idle(client, "usage-1")

    # Trigger a follow-up turn where the before-interceptor emits ContextCompactedEvent
    await client.send(session_id="usage-1", content="Follow up after compaction")
    snapshot = await _wait_until_idle(client, "usage-1")

    assert "usage" in snapshot
    usage = snapshot["usage"]
    assert usage["input_tokens"] == 3600
    assert usage["output_tokens"] == 400
    assert usage["total_tokens"] == 4000
    assert usage["latest_input_tokens"] == 800
    assert usage["context_window_tokens"] == 128_000
    assert usage["model_call_count"] == 3
    assert usage["tool_call_count"] == 1
    assert usage["compaction_count"] == 1
    assert len(usage["tool_durations_ms"]) == 1
    duration_ms = next(iter(usage["tool_durations_ms"].values()))
    assert duration_ms == 125

    # Restart a fresh Runtime against the exact same SQLite store and confirm durability
    restarted_provider = MockModelProvider(models=(MODEL,), responses=[])
    restarted_runtime, _ = await make_runtime(
        restarted_provider,
        extensions=(tool_ext,),
        store=shared_store,
    )
    url2 = await serve(restarted_runtime)
    client2 = HttpConnection(url2, token=TOKEN)
    persisted = await client2.status(session_id="usage-1")
    assert "usage" in persisted
    assert persisted["usage"] == usage
