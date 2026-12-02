"""XSS sanitization and in-memory-only Bearer token security contract tests."""

from dataclasses import dataclass

import pytest
from playwright.async_api import expect

from duraagent.harness.domain import ModelToolCall
from duraagent.harness.extensions.api import BoundTool, Extension, ToolDefinition
from duraagent.harness.runtime import ModelDescriptor, ModelResponse
from duraagent.harness.testing import MockModelProvider
from tests._support.browser import TOKEN, choose_runtime, running_web
from tests._support.browser import browser_page as browser_page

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


@pytest.mark.requirement("WEB-001", "WEB-002", "WEB-007")
async def test_xss_payloads_in_markdown_tool_calls_and_agent_view_never_execute(
    make_runtime, serve, browser_page
):
    """Given XSS payloads in Markdown, tool args/results, and session titles, no script executes."""

    async def untrusted_tool(args: UntrustedArgs, _context):
        return {"echo": args.payload, "raw_html": XSS_TOOL_RESULT}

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

    url = await serve({"main": runtime})
    page = browser_page
    async with running_web(url) as address:
        await choose_runtime(page, address)
        await page.locator('[data-session-item="xss-session"]').click()
        await expect(page.locator("#selected")).to_have_text("xss-session")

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


@pytest.mark.requirement("WEB-002", "WEB-006")
async def test_bearer_token_stays_in_memory_only_across_http_websockets_and_reload(
    make_runtime, serve, browser_page
):
    """Given HTTP writes, Session WS, Runtime WS, and reload, Bearer token is never persisted."""
    provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content="Ack")]
    )
    runtime, _ = await make_runtime(provider)
    await runtime.create_session(
        session_id="token-session",
        metadata={"title": "Token Check", "mode": "foreground"},
    )

    url = await serve({"main": runtime})
    page = browser_page
    async with running_web(url) as address:
        await choose_runtime(page, address)
        # Input field clears immediately after Connect.
        await expect(page.locator("#token")).to_have_value("")
        await _assert_no_persisted_secrets(page)

        # Open Agent View to ensure Runtime WS (/api/runtime-events) is authenticated and live.
        await page.locator("#view-agents").click()
        await expect(page.locator("#runtime-stream-badge")).to_have_attribute("data-state", "live")
        await _assert_no_persisted_secrets(page)

        # Open session (Session WS /api/events), perform HTTP send and mode PATCH.
        await page.locator('[data-agent-node="token-session"] button').first.click()
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        await page.locator("#message").fill("Check token handling")
        await page.get_by_role("button", name="Send message", exact=True).click()
        await expect(page.locator("#conversation")).to_contain_text("Ack")

        await page.locator("#session-mode-toggle").click()
        await expect(page.locator("#session-mode-badge")).to_have_text("background")
        await _assert_no_persisted_secrets(page)

        # Ensure token never leaks into rendered DOM text.
        body_text = await page.locator("body").inner_text()
        assert TOKEN not in body_text

        # Reload clears in-memory token and returns to disconnected state with zero storage.
        await page.reload()
        await expect(page.locator("#status")).to_have_attribute("data-state", "disconnected")
        await expect(page.locator("#connect")).to_be_enabled()
        await expect(page.locator("#disconnect")).to_be_disabled()
        await expect(page.locator("#token")).to_have_value("")
        await _assert_no_persisted_secrets(page)
