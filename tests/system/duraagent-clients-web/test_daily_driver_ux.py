"""Daily-driver Web UI UX: reasoning blocks, tool previews, attachments, and notifications."""

from __future__ import annotations

import asyncio
import base64
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestServer
from playwright.async_api import expect

from tests._support.browser import (
    TOKEN,
    connect,
    cors_middleware,
    running_web,
    select_session,
)
from tests._support.browser import (
    browser_page as browser_page,
)
from tests._support.spec import spec


def _make_mock_app() -> tuple[web.Application, set[web.WebSocketResponse]]:
    """Create a mock aiohttp app that closes open WebSockets immediately on shutdown."""
    app = web.Application(middlewares=[cors_middleware()])
    sockets: set[web.WebSocketResponse] = set()

    async def _close_ws(_app: web.Application) -> None:
        for ws in list(sockets):
            await ws.close()

    app.on_shutdown.append(_close_ws)
    return app, sockets


def _strict_csp(service_url: str) -> str:
    ws_url = service_url.replace("http://", "ws://", 1).replace("https://", "wss://", 1)
    return (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self'; "
        "img-src 'none'; "
        "object-src 'none'; "
        "base-uri 'none'; "
        "frame-ancestors 'none'; "
        "form-action 'self'; "
        f"connect-src 'self' {service_url} {ws_url}"
    )


# Valid 1x1 PNG bytes for attachment testing.
_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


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


def _history_event(
    index: int,
    event_type: str,
    fields: dict[str, Any],
    *,
    session_id: str = "s1",
) -> dict[str, Any]:
    return {
        "index": index,
        "recorded_at": "2026-01-01T00:00:00+00:00",
        "event": {
            "version": 1,
            "record": {
                "type": event_type,
                "fields": {"event_id": f"e-{index}", "session_id": session_id, **fields},
            },
        },
    }


async def _assert_csp_and_no_overflow(page) -> None:
    """Assert strict CSP DOM invariants ([style] === 0, <style> === 0) and zero overflow."""
    assert await page.locator("[style]").count() == 0
    assert await page.locator("style").count() == 0
    metrics = await page.evaluate(
        "() => ({ doc: document.documentElement.scrollWidth, win: window.innerWidth })"
    )
    assert metrics["doc"] <= metrics["win"], f"Horizontal overflow: {metrics}"


@spec(
    given="a model turn streaming reasoning blocks",
    when="expanding a reasoning block while streaming and waiting for commit",
    then="reasoning starts collapsed and preserves its expanded state across streaming and commit",
)
async def test_reasoning_blocks_default_collapsed_and_preserve_toggle_across_streaming_and_commit(
    browser_page,
):
    history: list[dict[str, Any]] = [
        _history_event(0, "SessionCreatedEvent", {}),
        _history_event(1, "UserInputEvent", {"content": "Explain the fix"}),
    ]
    release_second_chunk = asyncio.Event()
    release_commit = asyncio.Event()

    async def get_models(_request):
        return web.json_response([])

    async def get_sessions(_request):
        return web.json_response([{"session_id": "s1"}])

    async def get_session(_request):
        return web.json_response(_session_resource("s1", len(history)))

    async def get_history(_request):
        return web.json_response(history)

    app, sockets = _make_mock_app()

    async def get_events(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        sockets.add(ws)
        try:
            auth = await ws.receive_json(timeout=5)
            assert auth == {"type": "authenticate", "token": TOKEN}
            await ws.send_json({"type": "checkpoint", "cursor": len(history) - 1})

            await asyncio.sleep(0.15)
            await ws.send_json(
                {
                    "type": "ephemeral",
                    "item": {
                        "session_id": "s1",
                        "call_id": "m-think",
                        "kind": "model_delta",
                        "text": "Step 1: check invariants.",
                        "data": {"channel": "reasoning"},
                        "timestamp": "2026-01-01T00:00:01+00:00",
                    },
                }
            )
            await release_second_chunk.wait()
            await ws.send_json(
                {
                    "type": "ephemeral",
                    "item": {
                        "session_id": "s1",
                        "call_id": "m-think",
                        "kind": "model_delta",
                        "text": "\nStep 2: apply patch.",
                        "data": {"channel": "reasoning"},
                        "timestamp": "2026-01-01T00:00:02+00:00",
                    },
                }
            )
            await ws.send_json(
                {
                    "type": "ephemeral",
                    "item": {
                        "session_id": "s1",
                        "call_id": "m-think",
                        "kind": "model_delta",
                        "text": "Here is the final answer.",
                        "data": None,
                        "timestamp": "2026-01-01T00:00:03+00:00",
                    },
                }
            )

            await release_commit.wait()
            committed = _history_event(
                2,
                "ModelResultEvent",
                {
                    "call_id": "m-think",
                    "outcome": "succeeded",
                    "content": (
                        "<think>Step 1: check invariants.\nStep 2: apply patch.</think>\n"
                        "Here is the final answer."
                    ),
                    "tool_calls": [],
                },
            )
            history.append(committed)
            await ws.send_json({"type": "event", "item": committed})
            await ws.send_json({"type": "checkpoint", "cursor": 2})

            async for _ in ws:
                pass
        finally:
            sockets.discard(ws)
        return ws

    app.router.add_get("/v1/models", get_models)
    app.router.add_get("/v1/sessions", get_sessions)
    app.router.add_get("/v1/sessions/{session_id}", get_session)
    app.router.add_get("/v1/sessions/{session_id}/history", get_history)
    app.router.add_get("/v1/sessions/{session_id}/events", get_events)

    async with TestServer(app) as service, running_web() as web_url:
        service_url = f"http://{service.host}:{service.port}"
        await browser_page.set_viewport_size({"width": 1280, "height": 800})
        await connect(browser_page, web_url, service_url, TOKEN)
        await select_session(browser_page, "s1")

        # Reasoning block appears collapsed by default during streaming.
        toggle = browser_page.locator('[data-reasoning-toggle="m-think"]')
        await expect(toggle).to_be_visible(timeout=5000)
        await expect(toggle).to_have_attribute("aria-expanded", "false")
        await expect(browser_page.locator('[data-reasoning-content="m-think"]')).to_have_count(0)

        # User expands it during live streaming.
        await toggle.click()
        await expect(toggle).to_have_attribute("aria-expanded", "true")
        content = browser_page.locator('[data-reasoning-content="m-think"]')
        await expect(content).to_contain_text("Step 1: check invariants.")

        # Streaming continues -> reasoning block stays expanded and updates live.
        release_second_chunk.set()
        await expect(content).to_contain_text("Step 2: apply patch.", timeout=5000)
        await expect(browser_page.locator("#ephemeral .ephemeral-text")).to_contain_text(
            "Here is the final answer."
        )
        await expect(toggle).to_have_attribute("aria-expanded", "true")

        # Commit transitions to persisted history -> toggle state stays expanded.
        release_commit.set()
        await expect(browser_page.locator("#ephemeral-panel")).to_be_hidden(timeout=5000)
        persisted_toggle = browser_page.locator('#conversation [data-reasoning-toggle="m-think"]')
        await expect(persisted_toggle).to_be_visible()
        await expect(persisted_toggle).to_have_attribute("aria-expanded", "true")
        await expect(
            browser_page.locator('#conversation [data-reasoning-content="m-think"]')
        ).to_contain_text("Step 2: apply patch.")
        await expect(browser_page.locator("#conversation")).to_contain_text(
            "Here is the final answer."
        )
        await _assert_csp_and_no_overflow(browser_page)


@spec(
    given="edit_file diff and run_shell tool outputs containing HTML payloads",
    when="rendering tool previews on desktop and mobile viewports",
    then="previews render cleanly, escape HTML against XSS, and never overflow horizontally",
)
async def test_tool_diff_and_shell_rendering_is_xss_safe_and_responsive(browser_page):
    xss_old = 'const old = "<img src=x onerror=window.__xss=1>";\nreturn old;'
    xss_new = 'const safe = "<script>window.__xss=2</script>";\nreturn safe;'

    history: list[dict[str, Any]] = [
        _history_event(0, "SessionCreatedEvent", {}),
        _history_event(
            1,
            "ToolCallRequestEvent",
            {
                "call_id": "tc-edit",
                "name": "edit_file",
                "arguments": {
                    "object": {
                        "path": "src/example.ts",
                        "old_str": xss_old,
                        "new_str": xss_new,
                    }
                },
            },
        ),
        _history_event(
            2,
            "ToolResultEvent",
            {
                "call_id": "tc-edit",
                "outcome": "succeeded",
                "result": {"object": {"path": "src/example.ts", "replacements": 1}},
            },
        ),
        _history_event(
            3,
            "ToolCallRequestEvent",
            {
                "call_id": "tc-shell",
                "name": "run_shell",
                "arguments": {
                    "object": {
                        "command": "echo '<script>window.__xss=3</script>' && pytest -q",
                        "cwd": "/workspace",
                    }
                },
            },
        ),
        _history_event(
            4,
            "ToolResultEvent",
            {
                "call_id": "tc-shell",
                "outcome": "succeeded",
                "result": {
                    "object": {
                        "command": "echo '<script>window.__xss=3</script>' && pytest -q",
                        "cwd": "/workspace",
                        "exit_code": 0,
                        "timed_out": False,
                        "stdout": "4 passed in 0.12s\n<img src=x onerror=window.__xss=4>",
                        "stderr": "",
                        "truncated": False,
                    }
                },
            },
        ),
    ]

    async def get_models(_request):
        return web.json_response([])

    async def get_sessions(_request):
        return web.json_response([{"session_id": "s1"}])

    async def get_session(_request):
        return web.json_response(_session_resource("s1", len(history)))

    async def get_history(_request):
        return web.json_response(history)

    app, sockets = _make_mock_app()

    async def get_events(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        sockets.add(ws)
        try:
            await ws.receive_json(timeout=5)
            await ws.send_json({"type": "checkpoint", "cursor": len(history) - 1})
            async for _ in ws:
                pass
        finally:
            sockets.discard(ws)
        return ws

    app.router.add_get("/v1/models", get_models)
    app.router.add_get("/v1/sessions", get_sessions)
    app.router.add_get("/v1/sessions/{session_id}", get_session)
    app.router.add_get("/v1/sessions/{session_id}/history", get_history)
    app.router.add_get("/v1/sessions/{session_id}/events", get_events)

    async with TestServer(app) as service, running_web() as web_url:
        service_url = f"http://{service.host}:{service.port}"
        await browser_page.set_viewport_size({"width": 1280, "height": 800})
        await connect(browser_page, web_url, service_url, TOKEN)
        await select_session(browser_page, "s1")

        # Expand edit_file row and verify structured diff + inert XSS text.
        edit_row = browser_page.locator('[data-tool-call-id="tc-edit"]')
        await expect(edit_row).to_have_attribute("data-tool-preview", "edit_diff")
        await edit_row.locator("button").first.click()
        await expect(edit_row.locator('[data-tool-diff="true"]')).to_be_visible()
        await expect(edit_row.locator('[data-diff-line="removed"]').first).to_contain_text(
            "<img src=x onerror=window.__xss=1>"
        )
        await expect(edit_row.locator('[data-diff-line="added"]').first).to_contain_text(
            "<script>window.__xss=2</script>"
        )

        # Expand run_shell row and verify formatted terminal output.
        shell_row = browser_page.locator('[data-tool-call-id="tc-shell"]')
        await expect(shell_row).to_have_attribute("data-tool-preview", "shell")
        await shell_row.locator("button").first.click()
        await expect(shell_row.locator('[data-tool-shell="true"]')).to_be_visible()
        await expect(shell_row).to_contain_text("exit 0")
        await expect(shell_row).to_contain_text("4 passed in 0.12s")

        # Zero XSS execution and zero injected <script> / <img> elements.
        assert await browser_page.evaluate("() => window.__xss") is None
        assert await browser_page.locator("#conversation script, #conversation img").count() == 0

        # Strict CSP & zero horizontal overflow on desktop and mobile.
        await _assert_csp_and_no_overflow(browser_page)
        await browser_page.set_viewport_size({"width": 390, "height": 844})
        await browser_page.wait_for_timeout(150)
        await _assert_csp_and_no_overflow(browser_page)


@spec(
    given="text and image files attached in the composer",
    when="sending the message under strict CSP",
    then="content_blocks propagate to the Service and render safely without CSP violations",
)
async def test_composer_attachments_propagate_content_blocks_and_render_under_strict_csp(
    browser_page,
):
    history: list[dict[str, Any]] = [
        _history_event(0, "SessionCreatedEvent", {}),
    ]
    received_messages: list[dict[str, Any]] = []
    csp_violations: list[str] = []

    browser_page.on(
        "console",
        lambda msg: (
            csp_violations.append(msg.text) if "Content Security Policy" in msg.text else None
        ),
    )

    async def get_models(_request):
        return web.json_response([])

    async def get_sessions(_request):
        return web.json_response([{"session_id": "s1"}])

    async def get_session(_request):
        return web.json_response(_session_resource("s1", len(history)))

    async def get_history(_request):
        return web.json_response(history)

    async def post_message(request):
        body = await request.json()
        received_messages.append(body)
        encoded_blocks = [
            {"type": "ContentBlock", "fields": block} for block in body.get("content_blocks", [])
        ]
        event = _history_event(
            len(history),
            "UserInputEvent",
            {
                "event_id": body.get("input_id", "u-1"),
                "content": body.get("content", ""),
                "content_blocks": {"tuple": encoded_blocks},
            },
        )
        history.append(event)
        return web.json_response(
            {"session_id": "s1", "event_id": body.get("input_id", "u-1"), "created": True}
        )

    app, sockets = _make_mock_app()

    async def get_events(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        sockets.add(ws)
        try:
            await ws.receive_json(timeout=5)
            await ws.send_json({"type": "checkpoint", "cursor": len(history) - 1})
            async for _ in ws:
                pass
        finally:
            sockets.discard(ws)
        return ws

    app.router.add_get("/v1/models", get_models)
    app.router.add_get("/v1/sessions", get_sessions)
    app.router.add_get("/v1/sessions/{session_id}", get_session)
    app.router.add_get("/v1/sessions/{session_id}/history", get_history)
    app.router.add_post("/v1/sessions/{session_id}/messages", post_message)
    app.router.add_get("/v1/sessions/{session_id}/events", get_events)

    async with TestServer(app) as service:
        service_url = f"http://{service.host}:{service.port}"
        async with running_web(csp=_strict_csp(service_url)) as web_url:
            await browser_page.set_viewport_size({"width": 1280, "height": 800})
            await connect(browser_page, web_url, service_url, TOKEN)
            await select_session(browser_page, "s1")

            # Attach a local text file and a PNG image.
            await browser_page.locator("#attachment-input").set_input_files(
                [
                    {
                        "name": "notes.txt",
                        "mimeType": "text/plain",
                        "buffer": b"Important debug log line",
                    },
                    {
                        "name": "diagram.png",
                        "mimeType": "image/png",
                        "buffer": _PNG_1X1,
                    },
                ]
            )

            await expect(
                browser_page.locator('[data-composer-attachment="notes.txt"]')
            ).to_be_visible()
            await expect(
                browser_page.locator('[data-composer-attachment="diagram.png"]')
            ).to_be_visible()

            await browser_page.fill("#message", "Please inspect these attachments")
            await browser_page.click("#send")

            # Verify Service received structured content_blocks.
            await expect(
                browser_page.locator('[data-message-attachment="notes.txt"]')
            ).to_be_visible(timeout=5000)
            await expect(
                browser_page.locator('[data-message-attachment="diagram.png"]')
            ).to_be_visible()

            assert len(received_messages) == 1
            blocks = received_messages[0]["content_blocks"]
            assert [b["type"] for b in blocks] == ["file", "image"]
            assert blocks[0]["name"] == "notes.txt"
            assert blocks[0]["text"] == "Important debug log line"
            assert blocks[1]["name"] == "diagram.png"
            assert blocks[1]["media_type"] == "image/png"
            assert blocks[1]["data"]

            # Expand text attachment preview and verify content renders safely.
            await browser_page.get_by_role("button", name="Preview notes.txt").click()
            await expect(browser_page.locator("#conversation")).to_contain_text(
                "Important debug log line"
            )

            # Strict CSP: zero <img> tags, zero [style], zero CSP console violations.
            assert await browser_page.locator("img").count() == 0
            assert csp_violations == []
            await _assert_csp_and_no_overflow(browser_page)


@spec(
    given="the Web UI notification preference",
    when="loading the page, opting in, and a session enters Needs Attention while unfocused",
    then=(
        "notifications never prompt on load, avoid localStorage, fire only when unfocused, and "
        "navigate on click"
    ),
)
async def test_opt_in_notifications_respect_permission_and_fire_only_when_unfocused(
    browser_page,
):
    await browser_page.add_init_script(
        """
        (() => {
          window.__notifCalls = [];
          window.__permissionRequests = 0;
          window.__nextPermission = "granted";
          window.__hidden = false;
          Object.defineProperty(document, "hidden", {
            configurable: true,
            get: () => window.__hidden,
          });
          document.hasFocus = () => !window.__hidden;

          class MockNotification {
            static permission = "default";
            static async requestPermission() {
              window.__permissionRequests += 1;
              MockNotification.permission = window.__nextPermission;
              return MockNotification.permission;
            }
            constructor(title, options) {
              this.title = title;
              this.options = options;
              this.onclick = null;
              this.closed = false;
              window.__notifCalls.push(this);
            }
            close() {
              this.closed = true;
            }
          }
          window.Notification = MockNotification;
        })();
        """
    )

    trigger_attention = asyncio.Event()
    sessions_state = [
        {"session_id": "s1", "execution_state": "idle", "needs_attention": False},
        {"session_id": "s2", "execution_state": "running", "needs_attention": False},
    ]

    async def get_models(_request):
        return web.json_response([])

    async def get_sessions(_request):
        return web.json_response(sessions_state)

    async def get_session(request):
        sid = request.match_info["session_id"]
        return web.json_response(_session_resource(sid, 1))

    async def get_history(request):
        sid = request.match_info["session_id"]
        return web.json_response([_history_event(0, "SessionCreatedEvent", {}, session_id=sid)])

    app, sockets = _make_mock_app()

    async def get_runtime_events(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        sockets.add(ws)
        try:
            auth = await ws.receive_json(timeout=5)
            assert auth == {"type": "authenticate", "token": TOKEN}
            await ws.send_json({"type": "ready"})

            await trigger_attention.wait()
            sessions_state[1] = {
                "session_id": "s2",
                "execution_state": "waiting",
                "needs_attention": True,
                "waiting_call_count": 1,
            }
            await ws.send_json(
                {
                    "type": "observation",
                    "item": {
                        "kind": "session_state_changed",
                        "session_id": "s2",
                        "summary": sessions_state[1],
                        "timestamp": "2026-01-01T00:00:05+00:00",
                    },
                }
            )
            async for _ in ws:
                pass
        finally:
            sockets.discard(ws)
        return ws

    async def get_session_events(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        sockets.add(ws)
        try:
            await ws.receive_json(timeout=5)
            await ws.send_json({"type": "checkpoint", "cursor": 0})
            async for _ in ws:
                pass
        finally:
            sockets.discard(ws)
        return ws

    app.router.add_get("/v1/models", get_models)
    app.router.add_get("/v1/sessions", get_sessions)
    app.router.add_get("/v1/events", get_runtime_events)
    app.router.add_get("/v1/sessions/{session_id}", get_session)
    app.router.add_get("/v1/sessions/{session_id}/history", get_history)
    app.router.add_get("/v1/sessions/{session_id}/events", get_session_events)

    async with TestServer(app) as service, running_web() as web_url:
        service_url = f"http://{service.host}:{service.port}"
        await browser_page.set_viewport_size({"width": 1280, "height": 800})
        await connect(browser_page, web_url, service_url, TOKEN)
        await select_session(browser_page, "s1")

        # No permission prompt on page load and zero persistent browser storage.
        assert await browser_page.evaluate("() => window.__permissionRequests") == 0
        assert await browser_page.evaluate("() => localStorage.length + sessionStorage.length") == 0

        # Open Attention popover and enable opt-in browser notifications.
        await browser_page.click("#attention-button")
        toggle = browser_page.locator("#notifications-toggle")
        await expect(toggle).to_have_attribute("aria-pressed", "false")
        await toggle.click()
        await expect(toggle).to_have_attribute("aria-pressed", "true")
        assert await browser_page.evaluate("() => window.__permissionRequests") == 1
        assert await browser_page.evaluate("() => localStorage.length + sessionStorage.length") == 0

        # Simulate unfocused tab and session s2 entering Needs Attention.
        await browser_page.evaluate("() => { window.__hidden = true; }")
        trigger_attention.set()

        await browser_page.wait_for_function("() => window.__notifCalls.length === 1", timeout=5000)
        notif_info = await browser_page.evaluate(
            "() => ({ title: window.__notifCalls[0].title,"
            " body: window.__notifCalls[0].options.body })"
        )
        assert "Needs Attention" in notif_info["title"]
        assert "s2" in notif_info["body"]

        # Clicking the notification jumps to s2.
        await browser_page.evaluate("() => window.__notifCalls[0].onclick()")
        await expect(browser_page.locator("#selected")).to_have_attribute("data-session-id", "s2")
        await _assert_csp_and_no_overflow(browser_page)
