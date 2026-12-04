"""Integration tests for mid-run steering via Agent Inbox over SQLite + Service HTTP/WS."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from aiohttp.test_utils import TestServer

from duraagent.clients.cli.transport import HttpConnection
from duraagent.harness.domain import ModelResultEvent, SessionChoices, UserInputEvent
from duraagent.harness.runtime import ModelResponse, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.bootstrap import create_app
from duraagent.services.infrastructure.storage.sqlite import SqliteStore

TOKEN = "test-only-steering-token-1234567890abcdef"


class GatedSteeringProvider(MockModelProvider):
    def __init__(self) -> None:
        super().__init__([])
        self.first_started = asyncio.Event()
        self.release_first = asyncio.Event()
        self.recorded_inputs: list[tuple[object, ...]] = []
        self.calls = 0

    async def complete(self, model_input, *, session_id: str, call_id: str) -> ModelResponse:
        self.calls += 1
        self.recorded_inputs.append(model_input.events)
        if self.calls == 1:
            self.first_started.set()
            await self.release_first.wait()
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content="First response complete",
            )
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            content="Second steered response",
        )


async def test_service_http_and_ws_mid_run_steering_queue_and_live_consumption(tmp_path):
    """POST /v1/sessions/{id}/messages returns immediately while running with disposition='queued',
    and /v1/events emits live pending_input_count transitions when queued and consumed."""
    provider = GatedSteeringProvider()
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    await store.initialize()
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(provider.extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    app = create_app(runtime, token=TOKEN)
    async with TestServer(app) as server:
        conn = HttpConnection(str(server.make_url("")), token=TOKEN)
        await runtime.create_session(session_id="ws-steer")

        # Subscribe to /v1/events before sending messages so we observe all state transitions.
        observed_counts: list[int] = []
        saw_done = asyncio.Event()

        async def watch_runtime_events() -> None:
            async with conn.runtime_events() as stream:
                async for obs in stream:
                    if obs["session_id"] == "ws-steer":
                        summary = obs["summary"]
                        observed_counts.append(summary["pending_input_count"])
                        if (
                            1 in observed_counts
                            and summary["execution_state"] == "idle"
                            and summary["pending_input_count"] == 0
                        ):
                            saw_done.set()
                            return

        watcher = asyncio.create_task(watch_runtime_events())
        await asyncio.sleep(0.05)

        # Start gated turn 1.
        await conn.send(session_id="ws-steer", content="Start turn 1", input_id="m1")
        await asyncio.wait_for(provider.first_started.wait(), timeout=5.0)

        # Submit follow-up while turn 1 is still executing: must return immediately.
        receipt = await asyncio.wait_for(
            conn.send(session_id="ws-steer", content="Steer now", input_id="m2"),
            timeout=2.0,
        )
        assert receipt == {"session_id": "ws-steer", "created": True, "event_id": "m2"}

        # Snapshot must show m2 as queued.
        status_running = await conn.status(session_id="ws-steer")
        assert status_running["pending_inputs"] == [
            {"event_id": "m2", "type": "UserInputEvent", "disposition": "queued"}
        ]

        # Release turn 1 and wait for watcher to observe idle with 0 pending inputs.
        provider.release_first.set()
        await asyncio.wait_for(saw_done.wait(), timeout=5.0)
        await watcher

        # Verify /v1/events observed queued (1) -> consumed (0).
        assert 1 in observed_counts
        assert observed_counts[-1] == 0

        # Verify both turns completed in order with clean ModelInput ordering.
        assert provider.calls == 2
        second_events = provider.recorded_inputs[1]
        assert [type(e) for e in second_events] == [
            UserInputEvent,
            ModelResultEvent,
            UserInputEvent,
        ]
        status_idle = await conn.status(session_id="ws-steer")
        assert status_idle["pending_inputs"] == []


async def test_durable_sqlite_queued_followup_replays_after_restart(tmp_path):
    """A queued follow-up persisted in SQLite survives a Runtime restart and is delivered
    exactly once without duplication."""
    db_path = tmp_path
    store1 = SqliteStore(location=db_path, now=lambda: datetime.now(UTC))
    await store1.initialize()
    provider1 = GatedSteeringProvider()
    runtime1 = create_runtime(
        store=store1,
        tool_executions=store1,
        extensions=(provider1.extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime1.create_session(session_id="durable-steer")
    # Hold the run lease externally to simulate an active worker before crash/restart,
    # then enqueue a follow-up into SQLite Agent Inbox.
    assert await store1.acquire_run(
        session_id="durable-steer", owner="crashed-worker", lease_seconds=60
    )
    admission = await runtime1.submit_message(
        session_id="durable-steer", content="Survives restart", event_id="m-durable"
    )
    assert admission.created is True
    await store1.release_run(session_id="durable-steer", owner="crashed-worker")
    await runtime1.close()

    # Start a brand-new Runtime instance against the same SQLite store.
    store2 = SqliteStore(location=db_path, now=lambda: datetime.now(UTC))
    await store2.initialize()
    provider2 = GatedSteeringProvider()
    provider2.release_first.set()
    runtime2 = create_runtime(
        store=store2,
        tool_executions=store2,
        extensions=(provider2.extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime2.start()
    try:
        await asyncio.wait_for(provider2.first_started.wait(), timeout=5.0)
        await runtime2.wait_idle(session_id="durable-steer")
        assert provider2.calls == 1
        session, pending = await runtime2.inspect_state(session_id="durable-steer")
        assert pending == ()
        user_events = [e for e in session.history if isinstance(e, UserInputEvent)]
        assert [e.content for e in user_events] == ["Survives restart"]
        model_results = [e for e in session.history if isinstance(e, ModelResultEvent)]
        assert len(model_results) == 1
    finally:
        await runtime2.close()
