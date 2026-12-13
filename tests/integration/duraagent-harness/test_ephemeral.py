"""Integration tests for Harness Runtime ephemeral streaming and durability boundary."""

from __future__ import annotations

from dataclasses import dataclass

from duraagent.harness.domain import ModelResultEvent, ModelToolCall
from duraagent.harness.extensions.api import (
    BoundProvider,
    BoundTool,
    Extension,
    Json,
    ToolContext,
    ToolDefinition,
)
from duraagent.harness.runtime import (
    EphemeralUpdate,
    ModelContext,
    ModelDescriptor,
    ModelResponse,
    emit_ephemeral,
    has_ephemeral_subscribers,
)
from tests._support.spec import spec


@dataclass(frozen=True)
class EchoArgs:
    v: int


@spec(
    given="providers and tools emitting ephemeral updates",
    when="a turn executes",
    then="stream updates to observers without persisting them to Session history",
)
async def test_ephemeral_updates_flow_from_provider_and_tool_without_persisting_history(
    make_runtime,
):

    class StreamingProvider:
        def __init__(self) -> None:
            self.calls = 0

        def extension(self) -> Extension:
            return Extension(
                id="provider:mock",
                version="1.0",
                providers=(
                    BoundProvider(
                        provider_id="mock",
                        provider_type="mock",
                        provider=self,
                    ),
                ),
            )

        async def models(self) -> tuple[ModelDescriptor, ...]:
            return (
                ModelDescriptor(
                    provider_id="mock",
                    provider_type="mock",
                    vendor="vendor",
                    model_id="model",
                ),
            )

        async def complete(
            self, model_context: ModelContext, *, session_id: str, call_id: str
        ) -> ModelResponse:
            self.calls += 1
            assert has_ephemeral_subscribers(session_id) is True
            if self.calls == 1:
                emit_ephemeral(
                    EphemeralUpdate(
                        session_id=session_id,
                        call_id=call_id,
                        kind="model_delta",
                        text="calling tool...",
                    )
                )
                return ModelResponse(
                    session_id=session_id,
                    call_id=call_id,
                    content="",
                    tool_calls=(
                        ModelToolCall(tool_call_id="tc1", name="echo", arguments={"v": 1}),
                    ),
                    stop_reason="tool_calls",
                )
            for chunk in ("Hel", "lo ", "world"):
                emit_ephemeral(
                    EphemeralUpdate(
                        session_id=session_id,
                        call_id=call_id,
                        kind="model_delta",
                        text=chunk,
                    )
                )
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content="Hello world",
                stop_reason="stop",
            )

    async def echo_tool(arguments: EchoArgs, context: ToolContext) -> Json:
        context.emit_progress("halfway", data={"percent": 50})
        context.emit_progress("almost done", data={"percent": 90})
        return {"echoed": arguments.v}

    tool_ext = Extension(
        id="test.ephemeral-tools",
        version="1.0",
        tools=(
            BoundTool(
                definition=ToolDefinition(
                    name="echo",
                    description="Echo with progress",
                    input_schema={
                        "type": "object",
                        "properties": {"v": {"type": "integer"}},
                        "required": ["v"],
                    },
                ),
                arguments_type=EchoArgs,
                handler=echo_tool,
            ),
        ),
    )

    runtime, store = await make_runtime(StreamingProvider(), extensions=(tool_ext,))
    await runtime.create_session(session_id="s1")

    received: list[EphemeralUpdate] = []
    unsub_ok = runtime.subscribe_ephemeral("s1", received.append)

    def failing_subscriber(_update: EphemeralUpdate) -> None:
        raise RuntimeError("broken subscriber must not abort execution")

    unsub_bad = runtime.subscribe_ephemeral("s1", failing_subscriber)

    try:
        assert runtime.has_ephemeral_subscribers("s1") is True
        await runtime.submit_message(session_id="s1", content="hi")
        await runtime.run(session_id="s1")
    finally:
        unsub_ok()
        unsub_bad()

    assert runtime.has_ephemeral_subscribers("s1") is False

    model_deltas = [u.text for u in received if u.kind == "model_delta"]
    tool_updates = [(u.text, u.data) for u in received if u.kind == "tool_progress"]
    assert model_deltas == ["calling tool...", "Hel", "lo ", "world"]
    assert tool_updates == [
        ("halfway", {"percent": 50}),
        ("almost done", {"percent": 90}),
    ]

    snapshot = await store.read_snapshot(session_id="s1")
    event_types = [type(entry.event).__name__ for entry in snapshot.history]
    assert "EphemeralUpdate" not in event_types
    model_results = [
        entry.event for entry in snapshot.history if isinstance(entry.event, ModelResultEvent)
    ]
    assert len(model_results) == 2
    assert model_results[-1].content == "Hello world"
