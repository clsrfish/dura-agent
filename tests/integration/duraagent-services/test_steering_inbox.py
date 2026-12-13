"""Integration tests for mid-run steering via Agent Inbox over SQLite + Service HTTP/WS."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from aiohttp import ClientSession
from aiohttp.test_utils import TestServer

from duraagent.clients.cli.transport import HttpConnection
from duraagent.harness.domain import ModelResultEvent, SessionChoices, UserInputEvent
from duraagent.harness.runtime import ModelResponse, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.bootstrap import create_app
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from tests._support.spec import spec

TOKEN = "test-only-steering-token-1234567890abcdef"


class GatedSteeringProvider(MockModelProvider):
    def __init__(self) -> None:
        super().__init__([])
        self.first_started = asyncio.Event()
        self.release_first = asyncio.Event()
        self.recorded_inputs: list[tuple[object, ...]] = []
        self.calls = 0

    async def complete(self, model_context, *, session_id: str, call_id: str) -> ModelResponse:
        self.calls += 1
        self.recorded_inputs.append(model_context.events)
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


@spec(
    given="a running Service Session with WebSocket subscribers",
    when="POST /v1/sessions/{id}/messages arrives mid-run",
    then="return disposition='queued' immediately and emit live pending_input_count transitions",
)
async def test_service_http_and_ws_mid_run_steering_queue_and_live_consumption(tmp_path):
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

        # Verify both turns completed in order with clean ModelContext ordering.
        assert provider.calls == 2
        second_events = provider.recorded_inputs[1]
        assert [type(e) for e in second_events] == [
            UserInputEvent,
            ModelResultEvent,
            UserInputEvent,
        ]
        status_idle = await conn.status(session_id="ws-steer")
        assert status_idle["pending_inputs"] == []


@spec(
    given="a queued follow-up persisted in SQLite",
    when="the Runtime restarts",
    then="replay and deliver it exactly once without duplication",
)
async def test_durable_sqlite_queued_followup_replays_after_restart(tmp_path):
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


@spec(
    given="pending and consumed Inbox entries",
    when="PATCH and DELETE /v1/sessions/{id}/inbox/{event_id} are called",
    then=(
        "mutate unconsumed entries and return 409 Conflict once consumed or 404 Not Found when "
        "absent"
    ),
)
async def test_service_http_patch_and_delete_pending_inbox_entries(tmp_path):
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
    headers = {"Authorization": f"Bearer {TOKEN}"}
    async with TestServer(app) as server, ClientSession() as http:
        base = str(server.make_url(""))
        conn = HttpConnection(base, token=TOKEN)
        await runtime.create_session(session_id="http-inbox")

        await conn.send(session_id="http-inbox", content="First turn", input_id="m1")
        await asyncio.wait_for(provider.first_started.wait(), timeout=5.0)

        await conn.send(session_id="http-inbox", content="Draft steer", input_id="m2")
        await conn.send(session_id="http-inbox", content="Drop steer", input_id="m3")

        async with http.patch(
            f"{base}/v1/sessions/http-inbox/inbox/m2",
            headers=headers,
            json={"content": "Edited steer"},
        ) as resp:
            assert resp.status == 200
            body = await resp.json()
            assert body == {
                "session_id": "http-inbox",
                "event_id": "m2",
                "content": "Edited steer",
            }

        async with http.delete(
            f"{base}/v1/sessions/http-inbox/inbox/m3",
            headers=headers,
        ) as resp:
            assert resp.status == 200
            body = await resp.json()
            assert body == {"session_id": "http-inbox", "event_id": "m3", "deleted": True}

        async with http.delete(
            f"{base}/v1/sessions/http-inbox/inbox/m3",
            headers=headers,
        ) as resp:
            assert resp.status == 404
            err = await resp.json()
            assert err["error"]["code"] == "pending_input_not_found"

        # History positions remain contiguous after deletion.
        history = await conn.history(session_id="http-inbox")
        assert [item["index"] for item in history] == list(range(len(history)))

        provider.release_first.set()
        await runtime.wait_idle(session_id="http-inbox")

        assert provider.calls == 2
        second_events = provider.recorded_inputs[1]
        assert [e.content for e in second_events if isinstance(e, UserInputEvent)] == [
            "First turn",
            "Edited steer",
        ]

        # After consumption, PATCH and DELETE both return 409 input_already_consumed.
        async with http.patch(
            f"{base}/v1/sessions/http-inbox/inbox/m2",
            headers=headers,
            json={"content": "Too late"},
        ) as resp:
            assert resp.status == 409
            err = await resp.json()
            assert err["error"]["code"] == "input_already_consumed"

        async with http.delete(
            f"{base}/v1/sessions/http-inbox/inbox/m2",
            headers=headers,
        ) as resp:
            assert resp.status == 409
            err = await resp.json()
            assert err["error"]["code"] == "input_already_consumed"
