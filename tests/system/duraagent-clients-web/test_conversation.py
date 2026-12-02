"""Conversation view acceptance: safe Markdown, IME composer, quick sessions, tools & approvals."""

import re
from dataclasses import dataclass

import pytest
from playwright.async_api import expect

from duraagent.harness.domain import ModelToolCall
from duraagent.harness.extensions.api import BoundTool, Extension, ToolDefinition
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.runtime import ModelDescriptor, ModelResponse
from duraagent.harness.testing import MockModelProvider
from tests._support.browser import browser_page as browser_page
from tests._support.browser import (
    choose_runtime,
    running_web,
    screenshot,
    wait_for_event,
)

pytestmark = pytest.mark.contract

MODEL = ModelDescriptor(
    provider_id="local", provider_type="mock", vendor="vendor", model_id="conv-1"
)
UUID_V4_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")


@dataclass(frozen=True)
class EchoArgs:
    text: str


async def _select(page, address, service_url, identity="saved", runtime="main"):
    await choose_runtime(page, address, service_url, runtime)
    await page.get_by_label("Saved Session", exact=True).select_option(label=identity)
    await expect(page.locator("#selected")).to_have_text(identity)


@pytest.mark.requirement("WEB-001", "WEB-002")
async def test_markdown_rendering_syntax_highlight_copy_and_xss_safety(
    make_runtime, serve, browser_page
):
    """Given Markdown with code, tables, links, and XSS payloads, render safely."""
    md = "\n".join(
        [
            "# Deployment Summary",
            "",
            "- Safe link: [Docs](https://example.com/docs)",
            "- Blocked js: [EvilJS](javascript:window.xssRan=1)",
            "- Blocked data: [EvilData](data:text/html,<script>window.xssRan=2</script>)",
            "- Blocked img: ![alt](https://example.com/pixel.png)",
            "",
            "<script>window.xssRan=3</script><img src=x onerror=window.xssRan=4>",
            "",
            "| Service | Status |",
            "| --- | --- |",
            "| web | ready |",
            "",
            "```python",
            "def greet(name: str) -> str:",
            "    return f'hello {name}'",
            "```",
        ]
    )
    provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content=md)]
    )
    runtime, _ = await make_runtime(provider)
    await runtime.create_session(session_id="saved")
    await runtime.submit_message(session_id="saved", content="Show summary")
    await runtime.run(session_id="saved")
    page = browser_page
    async with running_web() as address:
        url = await serve({"main": runtime}, allowed_origins=(address,))
        await _select(page, address, url)
        conv = page.locator("#conversation")
        await expect(conv.get_by_role("heading", name="Deployment Summary")).to_be_visible()
        await expect(conv.locator("table")).to_contain_text("ready")

        safe_link = conv.get_by_role("link", name="Docs")
        await expect(safe_link).to_have_attribute("href", "https://example.com/docs")
        await expect(safe_link).to_have_attribute("target", "_blank")
        await expect(safe_link).to_have_attribute("rel", "noopener noreferrer")

        # Unsafe schemes must never become clickable links.
        assert await conv.locator('a[href^="javascript:"], a[href^="data:"]').count() == 0
        await expect(conv).to_contain_text("EvilJS")
        await expect(conv).to_contain_text("EvilData")

        # Raw HTML and images must not render as live DOM elements or execute scripts.
        assert await conv.locator("script, img").count() == 0
        assert await page.evaluate("window.xssRan") is None

        # Syntax highlighting and copy button on fenced code block.
        await expect(conv.locator("code .hljs-keyword").first).to_be_visible()
        copy_button = conv.get_by_role("button", name="Copy code")
        await expect(copy_button).to_be_visible()
        await copy_button.click()
        await screenshot(page, "web-conversation-markdown.png")


@pytest.mark.requirement("WEB-004", "WEB-005")
async def test_composer_enter_shift_enter_and_ime_composition_safety(
    make_runtime, serve, browser_page
):
    """Given the docked composer, Shift+Enter adds newline, IME Enter does not send, Enter sends."""
    provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content="Got multiline!")]
    )
    runtime, _ = await make_runtime(provider)
    await runtime.create_session(session_id="saved")
    page = browser_page
    async with running_web() as address:
        url = await serve({"main": runtime}, allowed_origins=(address,))
        await _select(page, address, url)
        box = page.locator("#message")
        await box.focus()
        await box.type("line one")
        await page.keyboard.press("Shift+Enter")
        await box.type("line two")
        await expect(box).to_have_value("line one\nline two")

        # Simulate IME composition Enter (isComposing / keyCode 229) — must NOT submit.
        await box.evaluate(
            """(el) => {
              const evt = new KeyboardEvent('keydown', {
                key: 'Enter',
                keyCode: 229,
                isComposing: true,
                bubbles: true,
                cancelable: true,
              });
              el.dispatchEvent(evt);
            }"""
        )
        await expect(box).to_have_value("line one\nline two")
        assert provider.requests == []

        # Plain Enter submits the message.
        await page.keyboard.press("Enter")
        await wait_for_event(runtime, "saved", "ModelResultEvent")
        await expect(page.locator("#conversation")).to_contain_text("line one")
        await expect(page.locator("#conversation")).to_contain_text("Got multiline!")
        assert len(provider.requests) == 1


@pytest.mark.requirement("WEB-004")
async def test_one_click_new_session_and_custom_title_options(make_runtime, serve, browser_page):
    """Given advertised models, one-click New Session creates a UUID v4 and options saves title."""
    provider = MockModelProvider(
        [], models=(MODEL,), provider_id=MODEL.provider_id, provider_type=MODEL.provider_type
    )
    runtime, _ = await make_runtime(provider)
    page = browser_page
    async with running_web() as address:
        url = await serve({"main": runtime}, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await page.locator("#quick-new-session").click()
        await expect(page.locator("#create-status")).to_have_text("Session created.")
        await expect(page.locator("#selected")).to_have_text(UUID_V4_RE)

        # Custom options popover saves metadata.title and auto-closes on success.
        await page.get_by_role("button", name="New Session options", exact=True).click()
        await expect(page.locator("#create-panel")).to_be_visible()
        await page.get_by_label("New Session ID", exact=True).fill("titled-session")
        await page.get_by_label("Model", exact=True).select_option(label=MODEL.name)
        await page.get_by_label("Title (optional)", exact=True).fill("Release Planning")
        await page.get_by_role("button", name="Create Session", exact=True).click()
        await expect(page.locator("#selected")).to_have_text("titled-session")
        await expect(page.locator("#create-panel")).to_be_hidden()
        await expect(page.get_by_role("complementary", name="Resource selection")).to_contain_text(
            "Release Planning"
        )
        saved = await runtime.restore(session_id="titled-session")
        assert saved.metadata.get("title") == "Release Planning"


@pytest.mark.requirement("WEB-007", "WEB-008")
async def test_collapsible_tool_timeline_and_inline_approval_card(
    make_runtime, serve, browser_page
):
    """Given a tool requiring approval, show collapsible tool row and inline Approve button."""
    executed = []

    async def echo_handler(args: EchoArgs, _context):
        executed.append(args.text)
        return {"echoed": args.text}

    extensions = (
        Extension(
            id="echo",
            version="1",
            tools=(
                BoundTool(
                    definition=ToolDefinition(name="echo_tool"),
                    arguments_type=EchoArgs,
                    handler=echo_handler,
                ),
            ),
        ),
        builtin(require_approval=("echo_tool",)),
    )
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Let me run that tool.",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="call-echo-1",
                        name="echo_tool",
                        arguments={"text": "hello approval"},
                    ),
                ),
            ),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Tool completed successfully.",
            ),
        ]
    )
    runtime, _ = await make_runtime(provider, extensions=extensions)
    await runtime.create_session(session_id="saved")
    await runtime.submit_message(session_id="saved", content="Run echo")
    await runtime.run(session_id="saved")
    assert executed == []
    state = await runtime.restore(session_id="saved")
    echo_call_id = next(
        call.request.call_id
        for call in state.calls.values()
        if getattr(call.request, "name", "") == "echo_tool"
    )

    page = browser_page
    async with running_web() as address:
        url = await serve({"main": runtime}, allowed_origins=(address,))
        await _select(page, address, url)
        # Compact tool row appears in conversation stream and expands on click.
        tool_row = page.locator(f'[data-tool-call-id="{echo_call_id}"]')
        await expect(tool_row).to_be_visible()
        await expect(tool_row).to_contain_text("echo_tool")
        await expect(tool_row).to_contain_text("hello approval")
        await expect(tool_row.locator("pre")).to_have_count(0)
        await tool_row.locator("button").first.click()
        await expect(tool_row.locator("pre").first).to_contain_text('"text": "hello approval"')

        # Inline approval card renders with one-click Approve / Deny.
        approval_card = page.locator(".inquiry").first
        await expect(approval_card).to_be_visible()
        await expect(approval_card).to_contain_text("Approval required")
        await expect(approval_card).to_contain_text(echo_call_id)
        await approval_card.get_by_role("button", name="Approve", exact=True).click()

        # After approval, the tool runs and the conversation completes.
        await wait_for_event(runtime, "saved", "ToolResultEvent", 2)
        await expect(page.locator("#conversation")).to_contain_text("Tool completed successfully.")
        await expect(tool_row).to_contain_text("succeeded")
        assert executed == ["hello approval"]
        await screenshot(page, "web-conversation-tools-approval.png")
