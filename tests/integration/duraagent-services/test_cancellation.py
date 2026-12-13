"""Integration tests for durable SQLite cancellation replay and Service HTTP/WS cancel."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from aiohttp.test_utils import TestServer

from duraagent.clients.cli.transport import HttpConnection
from duraagent.harness.domain import ModelResultEvent, SessionChoices, TurnCancelledEvent
from duraagent.harness.runtime import ModelResponse, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.bootstrap import create_app
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from tests._support.spec import spec

TOKEN = "test-only-cancel-token-1234567890abcdef"


class GatedProvider(MockModelProvider):
    def __init__(self, followup_text: str = "Fresh turn after cancel") -> None:
        super().__init__([])
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.calls = 0
        self._followup_text = followup_text

    async def complete(self, model_context, *, session_id: str, call_id: str) -> ModelResponse:
        self.calls += 1
        if self.calls == 1:
            self.started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                self.cancelled.set()
                raise
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            content=self._followup_text,
        )


@spec(
    given="a cancelled turn persisted in SQLite",
    when="the Runtime restarts and a new turn runs",
    then="replay as idle and resume cleanly",
)
async def test_sqlite_replay_recovery_after_cancellation_and_subsequent_turn(tmp_path):
    db_path = tmp_path
    provider1 = GatedProvider()
    store1 = SqliteStore(location=db_path, now=lambda: datetime.now(UTC))
    await store1.initialize()
    runtime1 = create_runtime(
        store=store1,
        tool_executions=store1,
        extensions=(provider1.extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime1.start()
    try:
        await runtime1.create_session(session_id="durable-cancel")
        await runtime1.submit_message(session_id="durable-cancel", content="Interrupt me")
        await asyncio.wait_for(provider1.started.wait(), timeout=5.0)
        result = await runtime1.cancel_session(
            session_id="durable-cancel", reason="Stopped before restart"
        )
        assert result.cancelled is True
        assert result.execution_state == "idle"
    finally:
        await runtime1.close()

    # Reopen on the same SQLite database with a brand-new Runtime instance.
    provider2 = GatedProvider(followup_text="Replayed cleanly")
    provider2.calls = 1  # Next call returns followup_text immediately.
    store2 = SqliteStore(location=db_path, now=lambda: datetime.now(UTC))
    await store2.initialize()
    runtime2 = create_runtime(
        store=store2,
        tool_executions=store2,
        extensions=(provider2.extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime2.start()
    try:
        summary = await runtime2.summarize_session(session_id="durable-cancel")
        assert summary.execution_state == "idle"
        assert summary.waiting_call_count == 0
        assert summary.pending_input_count == 0

        replayed = await runtime2.inspect(session_id="durable-cancel")
        assert replayed.quiescent is True
        cancel_events = [e for e in replayed.history if isinstance(e, TurnCancelledEvent)]
        assert len(cancel_events) == 1
        assert cancel_events[0].reason == "Stopped before restart"

        await runtime2.submit_message(session_id="durable-cancel", content="After restart")
        await runtime2.wait_idle(session_id="durable-cancel")
        after = await runtime2.inspect(session_id="durable-cancel")
        succeeded = [
            e for e in after.history if isinstance(e, ModelResultEvent) and e.outcome == "succeeded"
        ]
        assert len(succeeded) == 1
        assert succeeded[0].content == "Replayed cleanly"
    finally:
        await runtime2.close()


@spec(
    given="a running turn with WebSocket subscribers",
    when="POST /v1/sessions/{id}/cancel is called",
    then="interrupt execution, notify subscribers, and stay idempotent",
)
async def test_http_cancel_interrupts_running_turn_and_notifies_websockets(make_runtime):
    provider = GatedProvider(followup_text="HTTP followup")
    runtime, _ = await make_runtime(provider)
    await runtime.create_session(session_id="http-cancel")

    async with TestServer(create_app(runtime, token=TOKEN)) as server:
        conn = HttpConnection(str(server.make_url("")), token=TOKEN)
        observed_events: list[dict] = []
        observed_states: list[str] = []
        saw_cancel_event = asyncio.Event()
        saw_idle_state = asyncio.Event()

        async def watch_session():
            async with conn.events(session_id="http-cancel") as stream:
                async for item in stream:
                    record = item["event"].get("record")
                    if isinstance(record, dict):
                        observed_events.append(record)
                        if record.get("type") == "TurnCancelledEvent":
                            saw_cancel_event.set()
                            return

        async def watch_runtime():
            async with conn.runtime_events() as stream:
                async for obs in stream:
                    if obs["session_id"] == "http-cancel":
                        state = obs["summary"]["execution_state"]
                        observed_states.append(state)
                        if "running" in observed_states and state == "idle":
                            saw_idle_state.set()
                            return

        session_task = asyncio.create_task(watch_session())
        runtime_task = asyncio.create_task(watch_runtime())
        await asyncio.sleep(0.05)

        await conn.send(session_id="http-cancel", content="Block me")
        await asyncio.wait_for(provider.started.wait(), timeout=5.0)

        cancelled = await conn.cancel(session_id="http-cancel", reason="API stop")
        assert cancelled["session_id"] == "http-cancel"
        assert cancelled["cancelled"] is True
        assert cancelled["execution_state"] == "idle"
        assert cancelled["event_id"] is not None

        await asyncio.wait_for(saw_cancel_event.wait(), timeout=5.0)
        await asyncio.wait_for(saw_idle_state.wait(), timeout=5.0)
        await session_task
        await runtime_task

        # Repeat cancel is an idempotent no-op.
        repeat = await conn.cancel(session_id="http-cancel")
        assert repeat == {
            "session_id": "http-cancel",
            "cancelled": False,
            "execution_state": "idle",
            "event_id": None,
        }
