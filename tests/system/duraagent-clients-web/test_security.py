"""Web UI XSS sanitization, in-memory-only Bearer tokens, and cross-Service state isolation."""

from dataclasses import dataclass

import pytest
from aiohttp.test_utils import TestServer
from playwright.async_api import expect

from duraagent.harness.domain import ModelToolCall
from duraagent.harness.extensions.api import BoundTool, Extension, Json, ToolContext, ToolDefinition
from duraagent.harness.runtime import ModelDescriptor, ModelResponse
from duraagent.harness.testing import MockModelProvider
from duraagent.services.bootstrap import create_app as service_app
from tests._support.browser import (
    TOKEN,
    choose_runtime,
    connect,
    disconnect,
    running_web,
    select_session,
)
from tests._support.browser import browser_page as browser_page
from tests._support.spec import spec

pytestmark = pytest.mark.contract

MODEL = ModelDescriptor(
    provider_id="local", provider_type="mock", vendor="vendor", model_id="sec-1"
)

XSS_TITLE = '<img src=x onerror="window.xssTitle=1"><script>window.xssTitle=2</script>Ops'
XSS_TOOL_ARG = '<script>window.xssTool=1</script><img src=x onerror="window.xssTool=2">'
XSS_TOOL_RESULT = '<img src=x onerror="window.xssTool=3">javascript:window.xssTool=4'


@dataclass(frozen=True)
class UntrustedArgs:
    payload: str


async def _assert_no_persisted_secrets(page) -> None:
    storage_state = await page.evaluate(
        """() => ({
            localStorage: localStorage.length,
            sessionStorage: sessionStorage.length,
            cookie: document.cookie,
            href: window.location.href,
        })"""
    )
    assert storage_state["localStorage"] == 0
    assert storage_state["sessionStorage"] == 0
    assert storage_state["cookie"] == ""
    assert TOKEN not in storage_state["href"]
    assert await page.context.cookies() == []


@spec(
    given="XSS payloads embedded in Markdown, tool arguments/results, and session titles",
    when="rendering Conversation View and Agent View",
    then="all payloads are neutralized and no injected script executes",
)
async def test_xss_payloads_in_markdown_tool_calls_and_agent_view_never_execute(
    make_runtime, serve, browser_page
):

    async def untrusted_tool(arguments: UntrustedArgs, context: ToolContext) -> Json:
        return {"echo": arguments.payload, "raw_html": XSS_TOOL_RESULT}

    extensions = (
        Extension(
            id="untrusted",
            version="1",
            tools=(
                BoundTool(
                    definition=ToolDefinition(name="untrusted_tool"),
                    arguments_type=UntrustedArgs,
                    handler=untrusted_tool,
                ),
            ),
        ),
    )
    markdown_reply = "\n".join(
        [
            "Result summary:",
            '<script>window.xssMd=1</script><img src=x onerror="window.xssMd=2">',
            "[Run JS](javascript:window.xssMd=3)",
        ]
    )
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Calling untrusted tool.",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="call-xss-1",
                        name="untrusted_tool",
                        arguments={"payload": XSS_TOOL_ARG},
                    ),
                ),
            ),
            ModelResponse(
                session_id="template",
                call_id="template",
                content=markdown_reply,
            ),
        ]
    )
    runtime, _ = await make_runtime(provider, extensions=extensions)
    await runtime.create_session(
        session_id="xss-session",
        metadata={"title": XSS_TITLE, "mode": "foreground"},
    )
    await runtime.submit_message(session_id="xss-session", content="Trigger tool")
    await runtime.run(session_id="xss-session")
    state = await runtime.restore(session_id="xss-session")
    tool_call_id = next(
        event.call_id
        for event in state.history
        if type(event).__name__ == "ToolCallRequestEvent" and event.name == "untrusted_tool"
    )

    page = browser_page
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await page.locator('[data-session-item="xss-session"]').click()
        await expect(page.locator("#selected")).to_have_text(XSS_TITLE)

        # Markdown content is sanitized.
        conv = page.locator("#conversation")
        await expect(conv).to_contain_text("Result summary:")
        assert await conv.locator("script, img").count() == 0
        assert await conv.locator('a[href^="javascript:"]').count() == 0

        # Expand tool call details and verify arguments/results render as inert text.
        tool_row = page.locator(f'[data-tool-call-id="{tool_call_id}"]')
        await expect(tool_row).to_be_visible()
        await tool_row.locator("button").first.click()
        await expect(tool_row.locator("pre").nth(0)).to_contain_text("<script>window.xssTool=1")
        await expect(tool_row.locator("pre").nth(1)).to_contain_text("javascript:window.xssTool=4")
        assert await tool_row.locator("script, img").count() == 0

        # Open Protocol Inspector and verify raw JSON snapshot stays inert.
        await page.get_by_role("button", name="Toggle protocol inspector", exact=True).click()
        await page.get_by_role("tab", name="Snapshot", exact=True).click()
        await expect(page.locator("#snapshot")).to_contain_text("window.xssTitle=1")
        await page.keyboard.press("Escape")

        # Switch to Agent View and verify untrusted session title renders as plain text.
        await page.locator("#view-agents").click()
        node = page.locator('[data-agent-node="xss-session"]')
        await expect(node).to_be_visible()
        await expect(node).to_contain_text("<script>window.xssTitle=2</script>Ops")
        assert await node.locator("script, img").count() == 0

        # No injected script executed anywhere.
        xss_flags = await page.evaluate(
            "() => [window.xssTitle ?? null, window.xssTool ?? null, window.xssMd ?? null]"
        )
        assert xss_flags == [None, None, None]
        assert await page.locator("[style]").count() == 0


@spec(
    given="an authenticated Web UI session using HTTP writes, Session WS, and Runtime WS",
    when="inspecting browser storage and reloading the page",
    then="the Bearer token is never written to localStorage, sessionStorage, cookies, or URLs",
)
async def test_bearer_token_stays_in_memory_only_across_http_websockets_and_reload(
    make_runtime, serve, browser_page
):
    provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content="Ack")]
    )
    runtime, _ = await make_runtime(provider)
    await runtime.create_session(
        session_id="token-session",
        metadata={"title": "Token Check", "mode": "foreground"},
    )

    page = browser_page
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        # Connect form unmounts immediately after Connect, leaving no token input in DOM.
        await expect(page.locator("#token")).to_have_count(0)
        await _assert_no_persisted_secrets(page)

        # Open session and its Agent View to ensure Runtime WS (/v1/events) is authenticated.
        await page.locator('[data-session-item="token-session"]').click()
        await page.locator("#view-agents").click()
        await expect(page.locator("#runtime-stream-badge")).to_have_attribute("data-state", "live")
        await _assert_no_persisted_secrets(page)

        # Open session (Session WS /v1/sessions/{session}/events) and send.
        await page.locator('[data-agent-node="token-session"] button').first.click()
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        await page.locator("#message").fill("Check token handling")
        await page.get_by_role("button", name="Send message", exact=True).click()
        await expect(page.locator("#conversation")).to_contain_text("Ack")
        await _assert_no_persisted_secrets(page)

        # Ensure token never leaks into rendered DOM text.
        body_text = await page.locator("body").inner_text()
        assert TOKEN not in body_text

        # Reload clears in-memory token and returns to disconnected state with zero storage.
        await page.reload()
        await expect(page.locator("#status")).to_have_attribute("data-state", "disconnected")
        await expect(page.locator("#connect")).to_be_enabled()
        await expect(page.locator("#disconnect")).to_have_count(0)
        await expect(page.locator("#token")).to_have_value("")
        await _assert_no_persisted_secrets(page)


@spec(
    given="an uncertain write and active Bearer token on one Service URL",
    when="switching the connection to a different Service URL",
    then="drafts, pending retries, and Bearer tokens are isolated from the new Service",
)
async def test_switching_service_url_isolates_drafts_retries_and_bearer_tokens(
    make_runtime, make_store, browser_page
):
    token_a = "service-a-bearer-token-value-32chars-minimum"
    token_b = "service-b-bearer-token-value-32chars-minimum"
    runtime_a, _ = await make_runtime(
        MockModelProvider(
            [ModelResponse(session_id="template", call_id="template", content="A")],
            models=(MODEL,),
            provider_id=MODEL.provider_id,
            provider_type=MODEL.provider_type,
        ),
        store=make_store("service-a"),
    )
    runtime_b, _ = await make_runtime(
        MockModelProvider(
            [ModelResponse(session_id="template", call_id="template", content="B")],
            models=(MODEL,),
            provider_id=MODEL.provider_id,
            provider_type=MODEL.provider_type,
        ),
        store=make_store("service-b"),
    )
    await runtime_a.create_session(session_id="shared", metadata={"mode": "foreground"})
    await runtime_b.create_session(session_id="shared", metadata={"mode": "foreground"})

    page = browser_page
    aborted_once = False
    requests_to_a: list[tuple[str, str | None]] = []

    async with (
        running_web() as address,
        TestServer(service_app(runtime_a, token=token_a, allowed_origins=(address,))) as server_a,
        TestServer(service_app(runtime_b, token=token_b, allowed_origins=(address,))) as server_b,
    ):
        url_a = str(server_a.make_url("/")).rstrip("/")
        url_b = str(server_b.make_url("/")).rstrip("/")

        async def intercept_a(route):
            nonlocal aborted_once
            req = route.request
            if req.method == "POST" and "/messages" in req.url and not aborted_once:
                aborted_once = True
                await route.abort("connectionreset")
                return
            requests_to_a.append((req.url, req.headers.get("authorization")))
            await route.continue_()

        await page.route(f"{url_a}/**", intercept_a)

        # Connect to Service A and create an uncertain input + creation draft.
        await connect(page, address, url_a, token=token_a)
        await expect(page.locator("#status")).to_have_attribute("data-state", "ready")
        await select_session(page, "shared")
        await expect(page.locator("#selected")).to_have_text("shared")
        await page.get_by_label("User message", exact=True).fill("Draft for Service A")
        await page.locator("#send").click()
        await expect(page.locator("#input-status")).to_contain_text("Result unknown")
        await expect(
            page.get_by_role("button", name="Retry original input", exact=True)
        ).to_be_visible()
        await page.locator("#quick-new-session").click()
        await page.get_by_label("User message", exact=True).fill("draft-on-a")

        # Disconnect from Service A and clear recorded requests before switching to Service B.
        await disconnect(page)
        await expect(page.locator("#status")).to_have_attribute("data-state", "disconnected")
        requests_to_a.clear()

        # Connect to Service B with Token B and select the same Session name.
        await page.get_by_label("Service URL", exact=True).fill(url_b)
        await page.get_by_label("Service token", exact=True).fill(token_b)
        await page.get_by_role("button", name="Connect", exact=True).click()
        await expect(page.locator("#status")).to_have_attribute("data-state", "ready")
        await select_session(page, "shared")
        await expect(page.locator("#selected")).to_have_text("shared")

        # Service A's draft, retry UI, and creation draft must not appear on Service B.
        await expect(page.locator("#input-status")).to_be_empty()
        await expect(page.get_by_label("User message", exact=True)).to_have_value("")
        await expect(
            page.get_by_role("button", name="Retry original input", exact=True)
        ).to_have_count(0)
        await page.locator("#quick-new-session").click()
        await expect(page.get_by_label("User message", exact=True)).to_have_value("")
        await select_session(page, "shared")

        # Sending a message on Service B must never send Token B or any request to Service A.
        await page.get_by_label("User message", exact=True).fill("Hello Service B")
        await page.locator("#send").click()
        await expect(page.locator("#conversation")).to_contain_text("B")
        assert all(auth != f"Bearer {token_b}" for _, auth in requests_to_a)
        assert requests_to_a == []
