"""Cross-origin Service connection, CORS rejection, and strict CSP E2E contract tests."""

from dataclasses import dataclass
from urllib.parse import urlparse

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from playwright.async_api import expect

from duraagent.harness.domain import ModelToolCall
from duraagent.harness.extensions.api import BoundTool, Extension, Json, ToolContext, ToolDefinition
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.runtime import ModelDescriptor, ModelResponse
from duraagent.harness.testing import MockModelProvider
from duraagent.services.bootstrap import create_app as service_app
from tests._support.browser import (
    TOKEN,
    connect,
    disconnect,
    running_web,
    select_model,
    wait_for_event,
)
from tests._support.browser import browser_page as browser_page
from tests._support.paths import ROOT
from tests._support.spec import spec

pytestmark = pytest.mark.contract

WEB_SRC = ROOT / "packages" / "duraagent-clients-web" / "src"
MODEL = ModelDescriptor(
    provider_id="local", provider_type="mock", vendor="vendor", model_id="cors-1"
)


@dataclass(frozen=True)
class PingArgs:
    note: str


async def _assert_in_memory_only_token(page, *, token: str = TOKEN) -> None:
    storage = await page.evaluate(
        """() => ({
            localStorage: localStorage.length,
            sessionStorage: sessionStorage.length,
            cookie: document.cookie,
            href: window.location.href,
            bodyText: document.body.innerText,
        })"""
    )
    assert storage["localStorage"] == 0
    assert storage["sessionStorage"] == 0
    assert storage["cookie"] == ""
    assert token not in storage["href"]
    assert token not in storage["bodyText"]
    assert await page.context.cookies() == []


def _ws_origin(http_origin: str) -> str:
    parsed = urlparse(http_origin)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    return f"{scheme}://{parsed.netloc}"


@spec(
    given="Web UI and Service hosted on distinct origins with CORS allowlisting",
    when="connecting through the Connect UI and exchanging messages",
    then="cross-origin HTTP reads/writes and both WebSocket streams operate end-to-end",
)
async def test_direct_cross_origin_http_and_websockets_via_connect_ui(make_runtime, browser_page):
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Cross-origin reply received.",
            )
        ],
        models=(MODEL,),
        provider_id=MODEL.provider_id,
        provider_type=MODEL.provider_type,
    )
    runtime, _ = await make_runtime(provider)
    await runtime.create_session(
        session_id="initial-session",
        metadata={"title": "Initial", "mode": "foreground"},
    )

    page = browser_page
    server_http: list[tuple[str, str, int, dict[str, str], dict[str, str]]] = []
    websockets: list[str] = []

    @web.middleware
    async def recorder(request: web.Request, handler):
        response = await handler(request)
        if not request.path.endswith("/events"):
            server_http.append(
                (
                    request.method,
                    request.path_qs,
                    response.status,
                    {k.lower(): v for k, v in request.headers.items()},
                    {k.lower(): v for k, v in response.headers.items()},
                )
            )
        return response

    async with running_web() as browser_origin:
        app = service_app(runtime, token=TOKEN, allowed_origins=(browser_origin,))
        app.middlewares.insert(0, recorder)
        async with TestServer(app) as server:
            service_url = str(server.make_url("/")).rstrip("/")
            assert browser_origin != service_url
            ws_base = _ws_origin(service_url)

            page.on("websocket", lambda ws: websockets.append(ws.url))

            # Invalid Service URLs fail client-side without sending any network request.
            await page.goto(browser_origin)
            for bad_url in (
                f"http://user:pass@127.0.0.1:{urlparse(service_url).port}",
                f"{service_url}/v1",
                f"{service_url}?token=1",
            ):
                await page.get_by_label("Service URL", exact=True).fill(bad_url)
                await page.get_by_label("Service token", exact=True).fill(TOKEN)
                await page.get_by_role("button", name="Connect", exact=True).click()
                await expect(page.get_by_role("status")).to_have_attribute("data-state", "error")
                await expect(page.get_by_role("status")).to_contain_text("Invalid Service URL")
                await expect(page.locator("#token")).to_have_value("")
            assert server_http == []
            await _assert_in_memory_only_token(page)

            # Connect to the real cross-origin Service via the Connect UI.
            await page.get_by_label("Service URL", exact=True).fill(service_url)
            await page.get_by_label("Service token", exact=True).fill(TOKEN)
            await page.get_by_role("button", name="Connect", exact=True).click()
            await expect(page.get_by_role("status")).to_have_attribute("data-state", "ready")
            await expect(page.locator("#token")).to_have_count(0)

            # Connected -> Runtime WS (/v1/events) is live when inspecting a session's Agent View.
            await page.locator('[data-session-item="initial-session"]').click()
            await page.locator("#view-agents").click()
            await expect(page.locator("#runtime-stream-badge")).to_have_attribute(
                "data-state", "live"
            )
            await expect(page.locator('[data-agent-node="initial-session"]')).to_be_visible()

            # Create a new Session and send its first message via HTTP POST.
            await page.locator("#quick-new-session").click()
            await select_model(page, f"{MODEL.provider_id} / {MODEL.vendor} / {MODEL.model_id}")
            await page.locator("#message").fill("Hello across origins")
            await page.get_by_role("button", name="Send message", exact=True).click()
            await expect(page.locator("#input-panel")).to_have_attribute(
                "data-mode", "conversation"
            )
            await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
            created_session_id = (
                await page.locator("#selected").get_attribute("data-session-id") or ""
            ).strip()
            await wait_for_event(runtime, created_session_id, "ModelResultEvent")
            await expect(page.locator("#conversation")).to_contain_text(
                "Cross-origin reply received."
            )
            await page.get_by_role("button", name="Agent View", exact=True).click()
            await expect(page.locator(f'[data-agent-node="{created_session_id}"]')).to_be_visible()

            # Verify cross-origin CORS headers and absence of credentials/token leaks.
            methods = {method for method, _, _, _, _ in server_http}
            assert {"OPTIONS", "GET", "POST"} <= methods
            for method, path_qs, status, req_headers, resp_headers in server_http:
                assert status < 400
                assert TOKEN not in path_qs
                assert req_headers.get("origin") == browser_origin
                assert "cookie" not in req_headers
                if method == "OPTIONS":
                    assert "authorization" not in req_headers
                else:
                    assert req_headers.get("authorization") == f"Bearer {TOKEN}"
                assert resp_headers.get("access-control-allow-origin") == browser_origin
                assert "origin" in resp_headers.get("vary", "").lower()
                assert "access-control-allow-credentials" not in resp_headers

            assert f"{ws_base}/v1/events" in websockets
            assert f"{ws_base}/v1/sessions/{created_session_id}/events" in websockets
            assert all(TOKEN not in ws_url for ws_url in websockets)
            await _assert_in_memory_only_token(page)


@spec(
    given="a browser origin not on the Service CORS allowlist",
    when="attempting HTTP and WebSocket connections from the browser",
    then="the Service rejects requests without leaking the Bearer token or faking empty success",
)
@pytest.mark.parametrize(
    "allowed_origins",
    [(), ("http://127.0.0.1:1",)],
    ids=["default-deny", "mismatched-origin"],
)
async def test_non_allowlisted_browser_origin_rejected_without_token_leak_or_empty_success(
    make_runtime, browser_page, allowed_origins
):
    runtime, _ = await make_runtime(MockModelProvider([]))
    await runtime.create_session(
        session_id="saved",
        metadata={"title": "Should Stay Hidden", "mode": "foreground"},
    )

    observed_server_requests: list[tuple[str, str, int, str | None, str | None, str | None]] = []

    @web.middleware
    async def recorder(request: web.Request, handler):
        response = await handler(request)
        observed_server_requests.append(
            (
                request.method,
                request.path,
                response.status,
                request.headers.get("Origin"),
                request.headers.get("Authorization"),
                response.headers.get("Access-Control-Allow-Origin"),
            )
        )
        return response

    app = service_app(runtime, token=TOKEN, allowed_origins=allowed_origins)
    app.middlewares.insert(0, recorder)

    page = browser_page
    async with running_web() as browser_origin, TestServer(app) as server:
        service_url = str(server.make_url("/")).rstrip("/")
        assert browser_origin != service_url
        assert browser_origin not in allowed_origins

        await connect(page, browser_origin, service_url)

        # UI reports explicit failure rather than empty success.
        status = page.get_by_role("status")
        await expect(status).to_have_attribute("data-state", "unavailable")
        status_text = await status.inner_text()
        assert "Connected" not in status_text
        assert "No saved Sessions" not in status_text
        await expect(page.locator("[data-session-item]")).to_have_count(0)
        await expect(page.locator("#token")).to_have_count(0)

        # Server rejected the cross-origin preflight with 401 and never received the Bearer token.
        preflights = [
            entry
            for entry in observed_server_requests
            if entry[0] == "OPTIONS" and entry[1] in {"/v1/models", "/v1/sessions"}
        ]
        assert preflights
        for _, _, code, origin, auth, acao in preflights:
            assert code == 401
            assert origin == browser_origin
            assert auth is None
            assert acao is None
        assert all(auth is None for _, _, _, _, auth, _ in observed_server_requests)

        # Direct WebSocket handshakes from the non-allowlisted browser origin also fail with 401.
        ws_base = _ws_origin(service_url)
        for ws_path in (
            "/v1/events",
            "/v1/sessions/saved/events",
        ):
            outcome = await page.evaluate(
                """(url) => new Promise((resolve) => {
                    const ws = new WebSocket(url);
                    ws.onopen = () => { ws.close(); resolve("opened"); };
                    ws.onerror = () => resolve("error");
                })""",
                f"{ws_base}{ws_path}",
            )
            assert outcome == "error"

        ws_handshakes = [
            entry
            for entry in observed_server_requests
            if entry[0] == "GET" and entry[1].endswith("/events")
        ]
        assert {entry[1] for entry in ws_handshakes} == {"/v1/events", "/v1/sessions/saved/events"}
        assert all(
            code == 401 and origin == browser_origin and auth is None and acao is None
            for _, _, code, origin, auth, acao in ws_handshakes
        )

        # Token is never persisted or rendered, and Disconnect restores the Connect form cleanly.
        await _assert_in_memory_only_token(page)
        await disconnect(page)
        await expect(status).to_have_attribute("data-state", "disconnected")
        await expect(page.locator("#connect")).to_be_enabled()
        await expect(page.locator("#token")).to_be_enabled()


@spec(
    given="the Web UI served under a strict Content-Security-Policy without unsafe-inline",
    when="connecting, browsing, and interacting with sessions",
    then=(
        "the UI renders cleanly with zero inline styles, zero CSP violations, and in-memory-only "
        "tokens"
    ),
)
async def test_strict_csp_compliance_zero_inline_styles_and_in_memory_token(
    make_runtime, serve, browser_page
):
    # Source invariant: SPA never uses dangerouslySetInnerHTML.
    for path in sorted(WEB_SRC.rglob("*")):
        if path.is_file() and path.suffix in {".ts", ".tsx"}:
            assert "dangerouslySetInnerHTML" not in path.read_text(encoding="utf-8"), str(path)

    async def ping_handler(arguments: PingArgs, context: ToolContext) -> Json:
        return {"pong": arguments.note}

    extensions = (
        Extension(
            id="ping",
            version="1",
            tools=(
                BoundTool(
                    definition=ToolDefinition(name="ping_tool"),
                    arguments_type=PingArgs,
                    handler=ping_handler,
                ),
            ),
        ),
        builtin(require_approval=("ping_tool",)),
    )
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content=(
                    "## CSP Check\n\n"
                    "```python\n"
                    "value = 42\n"
                    "```\n\n"
                    "| Key | Value |\n| --- | --- |\n| csp | strict |"
                ),
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="call-csp-1",
                        name="ping_tool",
                        arguments={"note": "strict"},
                    ),
                ),
            ),
        ]
    )
    runtime, _ = await make_runtime(provider, extensions=extensions)
    await runtime.create_session(
        session_id="csp-session",
        metadata={"title": "CSP Verification", "mode": "foreground"},
    )
    await runtime.submit_message(session_id="csp-session", content="Run ping")
    await runtime.run(session_id="csp-session")

    page = browser_page
    csp_console_errors: list[str] = []
    page.on(
        "console",
        lambda msg: (
            csp_console_errors.append(msg.text)
            if msg.type == "error" and "Content Security Policy" in msg.text
            else None
        ),
    )
    await page.add_init_script(
        """(() => {
            window.__cspViolations = [];
            document.addEventListener("securitypolicyviolation", (event) => {
                window.__cspViolations.push({
                    directive: event.violatedDirective,
                    effectiveDirective: event.effectiveDirective,
                    blockedURI: event.blockedURI,
                });
            });
        })();"""
    )

    connect_targets: list[str] = []

    def strict_csp() -> str:
        targets = " ".join(connect_targets)
        return (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self'; "
            "img-src 'none'; "
            "object-src 'none'; "
            "base-uri 'none'; "
            "frame-ancestors 'none'; "
            "form-action 'self'; "
            f"connect-src 'self' {targets}"
        )

    async with running_web(csp=strict_csp) as browser_origin:
        service_url = await serve(runtime, allowed_origins=(browser_origin,))
        connect_targets.extend([service_url, _ws_origin(service_url)])

        await connect(page, browser_origin, service_url)
        await expect(page.get_by_role("status")).to_have_attribute("data-state", "ready")
        await page.locator('[data-session-item="csp-session"]').first.click()
        await expect(page.locator("#selected")).to_have_text("CSP Verification")

        # Conversation view: Markdown, syntax highlighting, tool row, and approval card render.
        conv = page.locator("#conversation")
        await expect(conv.get_by_role("heading", name="CSP Check")).to_be_visible()
        await expect(conv.locator("code .hljs-number").first).to_be_visible()
        await expect(page.locator(".inquiry").first).to_be_visible()
        assert await page.locator("[style]").count() == 0
        assert await page.locator("style").count() == 0

        # Protocol Inspector drawer and Agent View also have zero inline styles.
        await page.get_by_role("button", name="Toggle protocol inspector", exact=True).click()
        await page.get_by_role("tab", name="Snapshot", exact=True).click()
        await expect(page.locator("#snapshot")).to_contain_text("csp-session")
        assert await page.locator("[style]").count() == 0
        await page.keyboard.press("Escape")

        await page.locator("#view-agents").click()
        await expect(page.locator('[data-agent-node="csp-session"]')).to_be_visible()
        assert await page.locator("[style]").count() == 0
        assert await page.locator("style").count() == 0

        # Zero CSP violations recorded across the entire flow.
        assert await page.evaluate("() => window.__cspViolations") == []
        assert csp_console_errors == []
        await _assert_in_memory_only_token(page)

        # Reload drops in-memory token cleanly with zero persisted storage and zero CSP violations.
        await page.reload()
        await expect(page.get_by_role("status")).to_have_attribute("data-state", "disconnected")
        assert await page.evaluate("() => window.__cspViolations") == []
        assert csp_console_errors == []
        await _assert_in_memory_only_token(page)
