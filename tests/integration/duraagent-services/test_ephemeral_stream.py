"""Integration tests for Service WebSocket ephemeral streaming and reconnect catch-up."""

from __future__ import annotations

import asyncio
import io
from dataclasses import dataclass

from aiohttp import ClientSession
from aiohttp.test_utils import TestServer

from duraagent.clients.cli import StreamRenderer
from duraagent.clients.cli.transport import HttpConnection
from duraagent.harness.domain import ModelToolCall, SessionChoices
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
    create_runtime,
    emit_ephemeral,
)
from duraagent.harness.testing import MOCK_MODEL
from duraagent.services.bootstrap import create_app
from duraagent.services.protocol import EphemeralUpdateItem, HistoryItem
from tests._support.spec import spec

TOKEN = "test-only-service-token-not-a-credential"


def _record(item: HistoryItem) -> dict[str, Json]:
    record = item["event"]["record"]
    assert isinstance(record, dict)
    return record


def _record_fields(item: HistoryItem) -> dict[str, Json]:
    fields = _record(item)["fields"]
    assert isinstance(fields, dict)
    return fields


@dataclass(frozen=True)
class WorkArgs:
    n: int


@spec(
    given="ephemeral model and tool updates",
    when="streaming over WS",
    then="history omits them",
)
async def test_service_ws_streams_ephemeral_without_persisting_and_reconnect_catches_up(
    make_store,
):
    gate = asyncio.Event()
    turn = 0

    class StreamingProvider:
        async def models(self) -> tuple[ModelDescriptor, ...]:
            return (
                ModelDescriptor(
                    provider_id="mock",
                    provider_type="mock",
                    vendor="mock",
                    model_id="default",
                ),
            )

        async def complete(
            self, model_context: ModelContext, *, session_id: str, call_id: str
        ) -> ModelResponse:
            nonlocal turn
            turn += 1
            if turn == 1:
                await gate.wait()
                for part in ("Step ", "1"):
                    emit_ephemeral(
                        EphemeralUpdate(
                            session_id=session_id,
                            call_id=call_id,
                            kind="model_delta",
                            text=part,
                        )
                    )
                    await asyncio.sleep(0.01)
                return ModelResponse(
                    session_id=session_id,
                    call_id=call_id,
                    content="Step 1",
                    tool_calls=(
                        ModelToolCall(tool_call_id="tc1", name="work", arguments={"n": 2}),
                    ),
                    stop_reason="tool_calls",
                )
            for part in ("All ", "done!"):
                emit_ephemeral(
                    EphemeralUpdate(
                        session_id=session_id,
                        call_id=call_id,
                        kind="model_delta",
                        text=part,
                    )
                )
                await asyncio.sleep(0.01)
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content="All done!",
                stop_reason="stop",
            )

    async def work_tool(arguments: WorkArgs, context: ToolContext) -> Json:
        context.emit_progress("running step", data={"n": arguments.n})
        await asyncio.sleep(0.01)
        return {"ok": True}

    extension = Extension(
        id="test.svc.ephemeral",
        version="1.0",
        providers=(
            BoundProvider(
                provider_id="mock",
                provider_type="mock",
                provider=StreamingProvider(),
            ),
        ),
        tools=(
            BoundTool(
                definition=ToolDefinition(
                    name="work",
                    description="Work with progress",
                    input_schema={
                        "type": "object",
                        "properties": {"n": {"type": "integer"}},
                        "required": ["n"],
                    },
                ),
                arguments_type=WorkArgs,
                handler=work_tool,
            ),
        ),
    )

    store = make_store("ephemeral-svc")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(extension,),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    app = create_app(runtime, token=TOKEN)

    async with TestServer(app) as server:
        base_url = str(server.make_url("/"))
        conn = HttpConnection(base_url, token=TOKEN)
        await conn.create(session_id="s1", model=MOCK_MODEL.name)

        ephemerals: list[EphemeralUpdateItem] = []
        durable_events = []
        rendered_out = io.StringIO()
        renderer = StreamRenderer(out=rendered_out, json_output=False)

        def on_ephemeral(item: EphemeralUpdateItem) -> None:
            ephemerals.append(item)
            renderer.handle_ephemeral(item)

        async with conn.events(session_id="s1", on_ephemeral=on_ephemeral) as stream:
            await conn.send(session_id="s1", content="run work")
            gate.set()
            async for item in stream:
                durable_events.append(item)
                renderer.handle_event(item)
                record = _record(item)
                fields = _record_fields(item)
                if record["type"] == "ModelResultEvent" and fields.get("content") == "All done!":
                    break

        # CLI StreamRenderer unwraps real Service codec envelopes without duplicating text
        rendered_text = rendered_out.getvalue()
        assert rendered_text.count("Step 1") == 1
        assert rendered_text.count("All ") == 1
        assert rendered_text.count("done!") == 1
        assert "[tool_progress " in rendered_text
        assert "[tool_result " in rendered_text
        assert '{"ok": true}' in rendered_text

        # Ephemeral chunks flowed over WS
        assert [e["text"] for e in ephemerals if e["kind"] == "model_delta"] == [
            "Step ",
            "1",
            "All ",
            "done!",
        ]
        assert [(e["text"], e["data"]) for e in ephemerals if e["kind"] == "tool_progress"] == [
            ("running step", {"n": 2})
        ]

        # Ephemeral chunks were NEVER persisted in SQLite / REST history
        history = await conn.history(session_id="s1")
        assert all(item["index"] == i for i, item in enumerate(history))
        record_types = [_record(item)["type"] for item in history]
        assert "EphemeralUpdate" not in record_types
        assert "running step" not in str(history)
        assert _record(history[-1])["type"] == "ModelResultEvent"
        assert _record_fields(history[-1])["content"] == "All done!"

        # Reconnect starts at durable tail without replaying stale ephemeral chunks
        reconnected_ephemerals: list[EphemeralUpdateItem] = []
        async with (
            ClientSession() as http,
            http.ws_connect(f"{base_url}v1/sessions/s1/events") as ws,
        ):
            await ws.send_json({"type": "authenticate", "token": TOKEN})
            initial = await ws.receive_json(timeout=5)
            assert initial == {"type": "checkpoint", "cursor": len(history) - 1}
            # No stale ephemeral frames arrive after reconnect
            try:
                extra = await ws.receive_json(timeout=0.15)
                reconnected_ephemerals.append(extra)
            except TimeoutError:
                pass
        assert reconnected_ephemerals == []


@spec(
    given="a slow WS client during an ephemeral burst",
    when="executing",
    then="the run finishes",
)
async def test_disconnected_or_slow_ws_client_never_blocks_harness_execution(make_store):

    class BurstProvider:
        async def models(self) -> tuple[ModelDescriptor, ...]:
            return (
                ModelDescriptor(
                    provider_id="mock",
                    provider_type="mock",
                    vendor="mock",
                    model_id="default",
                ),
            )

        async def complete(
            self, model_context: ModelContext, *, session_id: str, call_id: str
        ) -> ModelResponse:
            for i in range(400):
                emit_ephemeral(
                    EphemeralUpdate(
                        session_id=session_id,
                        call_id=call_id,
                        kind="model_delta",
                        text=f"tok-{i} ",
                    )
                )
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content="burst complete",
                stop_reason="stop",
            )

    store = make_store("ephemeral-burst")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            Extension(
                id="test.svc.burst",
                version="1.0",
                providers=(
                    BoundProvider(
                        provider_id="mock",
                        provider_type="mock",
                        provider=BurstProvider(),
                    ),
                ),
            ),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    app = create_app(runtime, token=TOKEN)

    async with TestServer(app) as server:
        base_url = str(server.make_url("/"))
        conn = HttpConnection(base_url, token=TOKEN)
        await conn.create(session_id="s-burst", model=MOCK_MODEL.name)

        # Open a slow WS client that authenticates and then stops reading
        async with (
            ClientSession() as http,
            http.ws_connect(f"{base_url}v1/sessions/s-burst/events") as ws,
        ):
            await ws.send_json({"type": "authenticate", "token": TOKEN})
            initial = await ws.receive_json(timeout=5)
            assert initial["type"] == "checkpoint"

            # Trigger burst execution while WS client isn't reading
            await conn.send(session_id="s-burst", content="go")
            deadline = asyncio.get_running_loop().time() + 5.0
            history = []
            while asyncio.get_running_loop().time() < deadline:
                history = await conn.history(session_id="s-burst")
                if history and _record(history[-1])["type"] == "ModelResultEvent":
                    break
                await asyncio.sleep(0.02)

            assert _record(history[-1])["type"] == "ModelResultEvent"
            assert _record_fields(history[-1])["content"] == "burst complete"
            assert not runtime.has_ephemeral_subscribers("other-session")

        # After closing WS, subscriber is cleaned up
        await asyncio.sleep(0.05)
        assert runtime.has_ephemeral_subscribers("s-burst") is False


@spec(
    given="an ephemeral emitted mid-poll",
    when="WS streams",
    then="the frame is not dropped",
)
async def test_ws_does_not_drop_ephemeral_dequeued_during_history_poll(
    make_store,
    monkeypatch,
):
    store = make_store("ephemeral-poll-race")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()

    emitted_during_poll = False
    original_read_history = store.read_history

    async def racy_read_history(*, session_id: str):
        nonlocal emitted_during_poll
        # Once the WS has subscribed, every subsequent read_history() runs while
        # ephemeral_task is already pending on ephemeral_queue. Emit mid-read_history
        # and yield so ephemeral_task completes before read_history returns.
        if (
            session_id == "s-race"
            and not emitted_during_poll
            and runtime.has_ephemeral_subscribers("s-race")
        ):
            emitted_during_poll = True
            runtime._ephemeral_hub.emit(
                EphemeralUpdate(
                    session_id="s-race",
                    call_id="m-race",
                    kind="model_delta",
                    text="mid-poll-token",
                )
            )
            await asyncio.sleep(0)
        return await original_read_history(session_id=session_id)

    monkeypatch.setattr(store, "read_history", racy_read_history)
    app = create_app(runtime, token=TOKEN)

    async with TestServer(app) as server:
        base_url = str(server.make_url("/"))
        conn = HttpConnection(base_url, token=TOKEN)
        await conn.create(session_id="s-race", model=MOCK_MODEL.name)

        async with (
            ClientSession() as http,
            http.ws_connect(f"{base_url}v1/sessions/s-race/events") as ws,
        ):
            await ws.send_json({"type": "authenticate", "token": TOKEN})
            initial = await ws.receive_json(timeout=5)
            assert initial["type"] == "checkpoint"

            frame = await ws.receive_json(timeout=5)
            assert frame["type"] == "ephemeral"
            assert frame["item"]["call_id"] == "m-race"
            assert frame["item"]["text"] == "mid-poll-token"


@spec(
    given="a burst of 80 ephemeral updates while WS waits",
    when="drained",
    then="FIFO order holds",
)
async def test_ws_preserves_strict_fifo_order_for_ephemeral_burst_while_waiting(
    make_store,
):
    store = make_store("ephemeral-fifo-burst")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    app = create_app(runtime, token=TOKEN)

    async with TestServer(app) as server:
        base_url = str(server.make_url("/"))
        conn = HttpConnection(base_url, token=TOKEN)
        await conn.create(session_id="s-fifo", model=MOCK_MODEL.name)

        async with (
            ClientSession() as http,
            http.ws_connect(f"{base_url}v1/sessions/s-fifo/events") as ws,
        ):
            await ws.send_json({"type": "authenticate", "token": TOKEN})
            initial = await ws.receive_json(timeout=5)
            assert initial["type"] == "checkpoint"

            # Wait briefly so the server WS loop is parked on asyncio.wait, then burst 80 items
            # (crossing the 64-item drain batch boundary) and verify strict FIFO order.
            await asyncio.sleep(0.05)
            expected = [f"tok-{i}" for i in range(80)]
            for token in expected:
                runtime._ephemeral_hub.emit(
                    EphemeralUpdate(
                        session_id="s-fifo",
                        call_id="m-fifo",
                        kind="model_delta",
                        text=token,
                    )
                )

            received: list[str] = []
            while len(received) < len(expected):
                frame = await ws.receive_json(timeout=5)
                assert frame["type"] == "ephemeral"
                received.append(frame["item"]["text"])
            assert received == expected
