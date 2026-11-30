"""Browser tests for live ephemeral progress rendering, reconciliation, and reconnect catch-up."""

from __future__ import annotations

import asyncio
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestServer
from playwright.async_api import expect

from duraagent.clients.web import create_app
from tests._support.browser import TOKEN, connect
from tests._support.browser import browser_page as browser_page


def _session_resource(session_id: str, version: int) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "version": version,
        "config": {
            "system_prompt": "",
            "model": {
                "name": "mock/mock/default",
                "reasoning_effort": None,
                "context_window_tokens": None,
            },
            "max_operations_per_run": 8,
            "tools": None,
            "extension_config": {},
        },
        "metadata": {},
        "pending_inputs": [],
        "calls": [],
    }


def _history_event(index: int, event_type: str, fields: dict[str, Any]) -> dict[str, Any]:
    return {
        "index": index,
        "recorded_at": "2026-01-01T00:00:00+00:00",
        "event": {
            "version": 1,
            "record": {
                "type": event_type,
                "fields": {"event_id": f"e-{index}", "session_id": "s1", **fields},
            },
        },
    }


async def test_web_renders_ephemeral_deltas_clears_on_commit_and_recovers_on_reconnect(
    browser_page,
):
    history: list[dict[str, Any]] = [
        _history_event(0, "SessionCreatedEvent", {}),
    ]
    ws_connections = 0
    release_commit = asyncio.Event()
    release_disconnect = asyncio.Event()

    async def get_runtimes(_request):
        return web.json_response({"runtimes": ["main"]})

    async def get_models(_request):
        return web.json_response([])

    async def get_sessions(_request):
        return web.json_response([{"session_id": "s1"}])

    async def get_session(_request):
        return web.json_response(_session_resource("s1", len(history)))

    async def get_history(_request):
        return web.json_response(history)

    async def get_events(request):
        nonlocal ws_connections
        ws_connections += 1
        conn_num = ws_connections
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        auth = await ws.receive_json(timeout=5)
        assert auth == {"type": "authenticate", "token": TOKEN}
        await ws.send_json({"type": "checkpoint", "cursor": len(history) - 1})

        if conn_num == 1:
            # Give browser a moment to complete initial catch-up
            await asyncio.sleep(0.15)
            await ws.send_json(
                {
                    "type": "ephemeral",
                    "item": {
                        "session_id": "s1",
                        "call_id": "m-1",
                        "kind": "model_delta",
                        "text": "Hel",
                        "data": None,
                        "timestamp": "2026-01-01T00:00:01+00:00",
                    },
                }
            )
            await ws.send_json(
                {
                    "type": "ephemeral",
                    "item": {
                        "session_id": "s1",
                        "call_id": "m-1",
                        "kind": "model_delta",
                        "text": "lo live",
                        "data": None,
                        "timestamp": "2026-01-01T00:00:02+00:00",
                    },
                }
            )
            await ws.send_json(
                {
                    "type": "ephemeral",
                    "item": {
                        "session_id": "s1",
                        "call_id": "t-1",
                        "kind": "tool_progress",
                        "text": "50% done",
                        "data": {"step": 1},
                        "timestamp": "2026-01-01T00:00:02+00:00",
                    },
                }
            )

            await release_commit.wait()
            # Commit durable ModelResultEvent and ToolResultEvent
            ev1 = _history_event(1, "ModelResultEvent", {"call_id": "m-1", "content": "Hello live"})
            ev2 = _history_event(
                2,
                "ToolResultEvent",
                {"call_id": "t-1", "outcome": "succeeded", "result": {"ok": 1}},
            )
            history.extend([ev1, ev2])
            await ws.send_json({"type": "event", "item": ev1})
            await ws.send_json({"type": "event", "item": ev2})
            await ws.send_json({"type": "checkpoint", "cursor": 2})

            # Now send an in-flight ephemeral delta for a second call, then drop the socket
            await ws.send_json(
                {
                    "type": "ephemeral",
                    "item": {
                        "session_id": "s1",
                        "call_id": "m-2",
                        "kind": "model_delta",
                        "text": "partial before drop",
                        "data": None,
                        "timestamp": "2026-01-01T00:00:03+00:00",
                    },
                }
            )
            await release_disconnect.wait()
            # Offline durable event commits while disconnected
            history.append(
                _history_event(
                    3, "ModelResultEvent", {"call_id": "m-2", "content": "final after reconnect"}
                )
            )
            await ws.close(code=1011)
            return ws

        # Second connection (reconnect): stay open after initial checkpoint
        async for _msg in ws:
            pass
        return ws

    upstream = web.Application()
    upstream.router.add_get("/v1/runtimes", get_runtimes)
    upstream.router.add_get("/v1/runtimes/main/models", get_models)
    upstream.router.add_get("/v1/runtimes/main/sessions", get_sessions)
    upstream.router.add_get("/v1/runtimes/main/sessions/s1", get_session)
    upstream.router.add_get("/v1/runtimes/main/sessions/s1/history", get_history)
    upstream.router.add_get("/v1/runtimes/main/sessions/s1/events", get_events)

    async with (
        TestServer(upstream) as service,
        TestServer(create_app(str(service.make_url("/")))) as host,
    ):
        page = browser_page
        await connect(page, str(host.make_url("/")))
        await page.get_by_label("Runtime", exact=True).select_option(label="main")
        await page.get_by_label("Saved Session", exact=True).select_option(label="s1")

        # Live ephemeral panel shows model delta and tool progress while history count stays 1
        await expect(page.locator("#ephemeral-panel")).to_be_visible()
        await expect(page.locator("#ephemeral")).to_contain_text("Hello live")
        await expect(page.locator("#ephemeral")).to_contain_text("50% done")
        await expect(page.locator("#count")).to_have_text("(1)")

        # Commit durable results -> ephemeral entries for m-1 and t-1 clear; history updates to 3
        release_commit.set()
        await expect(page.locator("#count")).to_have_text("(3)")
        await expect(page.locator("#ephemeral")).to_contain_text("partial before drop")
        await expect(page.locator("#ephemeral")).not_to_contain_text("Hello live")
        await expect(page.locator("#ephemeral")).not_to_contain_text("50% done")

        # Disconnect while m-2 is in-flight -> reconnect catches up history and clears ephemeral
        release_disconnect.set()
        await expect(page.locator("#count")).to_have_text("(4)", timeout=10000)
        await expect(page.locator("#ephemeral-panel")).to_be_hidden()
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
