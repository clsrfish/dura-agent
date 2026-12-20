"""Web UI conversation view: Markdown, composer controls, tools, cancellation, and steering."""

import asyncio
import re
from dataclasses import dataclass

import pytest
from playwright.async_api import expect

from duraagent.harness.domain import ModelToolCall
from duraagent.harness.extensions.api import BoundTool, Extension, Json, ToolContext, ToolDefinition
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.runtime import ModelDescriptor, ModelResponse
from duraagent.harness.testing import MockModelProvider
from tests._support.browser import browser_page as browser_page
from tests._support.browser import (
    choose_runtime,
    running_web,
    screenshot,
    select_model,
    select_session,
    wait_for_event,
)
from tests._support.spec import spec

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
    await select_session(page, identity)
    await expect(page.locator("#selected")).to_have_text(identity)


@spec(
    given="assistant Markdown containing code blocks, tables, links, and XSS payloads",
    when="rendering the conversation view in a real browser",
    then="Markdown renders with syntax highlighting and copy controls while blocking XSS",
)
async def test_markdown_rendering_syntax_highlight_copy_and_xss_safety(
    make_runtime, serve, browser_page
):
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
        url = await serve(runtime, allowed_origins=(address,))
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


@spec(
    given="the docked conversation composer",
    when="pressing Shift+Enter, pressing Enter during IME composition, and pressing Enter normally",
    then=(
        "Shift+Enter inserts a newline, IME Enter does not submit, and plain Enter sends the "
        "message"
    ),
)
async def test_composer_enter_shift_enter_and_ime_composition_safety(
    make_runtime, serve, browser_page
):
    provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content="Got multiline!")]
    )
    runtime, _ = await make_runtime(provider)
    await runtime.create_session(session_id="saved")
    page = browser_page
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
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


@spec(
    given="the Web UI with an active runtime connection",
    when=(
        "selecting model, reasoning effort, and context window in the New Session composer and "
        "submitting the first prompt"
    ),
    then=(
        "the session is created with those choices, the composer docks to conversation mode, and "
        "New Session resets cleanly"
    ),
)
async def test_one_click_new_session_and_custom_title_options(make_runtime, serve, browser_page):
    reasoning_model = ModelDescriptor(
        provider_id=MODEL.provider_id,
        provider_type=MODEL.provider_type,
        vendor="vendor",
        model_id="reasoner-1",
        display_name="Reasoner 1",
        reasoning_efforts=("low", "medium", "high"),
        max_context_window_tokens=200_000,
        max_output_tokens=64_000,
    )
    chat_model = ModelDescriptor(
        provider_id=MODEL.provider_id,
        provider_type=MODEL.provider_type,
        vendor="azure openai",
        model_id="gpt-4o",
        display_name="GPT-4o",
        reasoning_efforts=(),
        max_context_window_tokens=128_000,
    )
    provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content="Started!")],
        models=(reasoning_model, chat_model),
        provider_id=MODEL.provider_id,
        provider_type=MODEL.provider_type,
    )
    runtime, _ = await make_runtime(provider)
    page = browser_page
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await expect(page.locator("#input-panel")).to_have_attribute("data-mode", "new-session")
        # Debug toggle is session-scoped and absent on the New Session page.
        debug_toggle = page.get_by_role("button", name="Toggle protocol inspector", exact=True)
        await expect(debug_toggle).to_have_count(0)
        await expect(page.locator("#new-session-options")).to_have_count(0)

        # Root menu shows Model / Effort / Context window with defaults (Medium, smallest context).
        await expect(page.locator("#model")).to_contain_text("Reasoner 1 · Medium")
        await page.locator("#model").click()
        await expect(page.locator('[data-model-submenu-trigger="model"]')).to_contain_text(
            "Reasoner 1"
        )
        await expect(page.locator('[data-model-submenu-trigger="effort"]')).to_contain_text(
            "Medium"
        )
        await expect(page.locator('[data-model-submenu-trigger="context"]')).to_contain_text("128K")

        # Clicking Effort shows model-supported efforts (no Auto).
        await page.locator('[data-model-submenu-trigger="effort"]').click()
        await expect(page.locator("#reasoning-preset button")).to_have_text(
            ["Low", "Medium", "High"]
        )
        await page.locator('[data-reasoning-option="high"]').click()

        # Context window shows ascending tiers; selecting 200K updates trigger.
        await page.locator('[data-model-submenu-trigger="context"]').click()
        await expect(page.locator("#context-window-preset")).to_have_attribute(
            "data-context-tokens", "200000"
        )
        await expect(page.locator("#context-window-preset button")).to_have_text(["128K", "200K"])
        await page.locator('[data-context-option="200000"]').click()
        await expect(page.locator("#model")).to_contain_text("Reasoner 1 · High · 200K")

        # Model submenu supports name filtering; non-reasoning models hide Effort.
        await page.locator('[data-model-submenu-trigger="model"]').click()
        await expect(page.locator("[data-model-provider]")).to_have_count(1)
        await expect(page.locator(f'[data-model-provider="{MODEL.provider_id}"]')).to_contain_text(
            f"{MODEL.provider_id} ({MODEL.provider_type})"
        )
        await expect(page.locator("[data-model-option]")).to_have_count(2)
        await page.locator("#model-filter").fill("gpt")
        await expect(page.locator("[data-model-option]")).to_have_count(1)
        await page.locator('[data-model-label="GPT-4o (azure openai)"]').click()
        await expect(page.locator('[data-model-submenu-trigger="effort"]')).to_have_count(0)
        await expect(page.locator('[data-model-submenu-trigger="context"]')).to_have_attribute(
            "data-context-tokens", "128000"
        )
        await expect(page.locator('[data-model-submenu-trigger="context"]')).to_contain_text("64K")

        # Switch back to reasoning model and kick off with high reasoning + 200K context.
        await select_model(page, "Reasoner 1 (vendor)", reasoning="high", context=200_000)
        composer = page.get_by_label("User message", exact=True)
        await composer.fill("Kick off with high reasoning")
        await composer.press("Enter")
        await expect(page.locator("#input-panel")).to_have_attribute("data-mode", "conversation")
        await expect(page.locator("#selected")).to_have_attribute("data-session-id", UUID_V4_RE)
        await expect(page.locator("#selected")).to_have_text("Kick off with high reasoning")
        await expect(page.locator("#conversation")).to_contain_text("Started!")
        await expect(debug_toggle).to_be_visible()
        await debug_toggle.click()
        inspector = page.get_by_role("complementary", name="Protocol inspector")
        await expect(inspector).to_be_visible()
        created_id = (
            await page.locator("#selected").get_attribute("data-session-id") or ""
        ).strip()
        started = await runtime.restore(session_id=created_id)
        assert started.config.model.reasoning_effort == "high"
        assert started.config.model.context_window_tokens == 200_000

        # Clicking New Session returns to the centered composer and closes session-scoped Debug.
        await page.locator("#quick-new-session").click()
        await expect(page.locator("#input-panel")).to_have_attribute("data-mode", "new-session")
        await expect(debug_toggle).to_have_count(0)
        await expect(inspector).to_be_hidden()


@spec(
    given="a session invoking a tool that requires user approval",
    when="viewing the conversation timeline and clicking Approve inline",
    then="the tool row is collapsible and inline approval resumes execution",
)
async def test_collapsible_tool_timeline_and_inline_approval_card(
    make_runtime, serve, browser_page
):
    executed = []

    async def echo_handler(arguments: EchoArgs, context: ToolContext) -> Json:
        executed.append(arguments.text)
        return {"echoed": arguments.text}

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
        url = await serve(runtime, allowed_origins=(address,))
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


@spec(
    given="an active session with a turn currently running",
    when="clicking the Stop button and then sending a follow-up message",
    then=(
        "the running turn cancels, renders TurnCancelledEvent under strict CSP, and accepts "
        "follow-ups"
    ),
)
async def test_stop_button_cancels_running_turn_renders_interrupt_and_allows_followup(
    make_runtime, serve, browser_page
):

    class GatedWebProvider(MockModelProvider):
        def __init__(self) -> None:
            super().__init__([])
            self.started = asyncio.Event()
            self.calls = 0

        async def complete(self, model_context, *, session_id: str, call_id: str) -> ModelResponse:
            self.calls += 1
            if self.calls == 1:
                self.started.set()
                await asyncio.Future()
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content="Recovered response after Stop.",
            )

    provider = GatedWebProvider()
    runtime, _ = await make_runtime(provider)
    await runtime.create_session(session_id="saved")

    page = browser_page
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await _select(page, address, url)

        # Send a message that blocks in the provider.
        await page.locator("#message").fill("Start long running task")
        await page.locator("#send").click()
        await asyncio.wait_for(provider.started.wait(), timeout=5.0)

        # Stop button is visible while running; zero inline [style] attributes & no overflow.
        stop_btn = page.locator("#cancel")
        await expect(stop_btn).to_be_visible()
        assert await page.locator("[style]").count() == 0
        assert await page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")

        # Click Stop and confirm durable TurnCancelledEvent renders in timeline.
        await stop_btn.click()
        cancel_banner = page.locator('[data-turn-cancelled="true"]')
        await expect(cancel_banner).to_be_visible()
        await expect(cancel_banner).to_contain_text("Turn cancelled")
        await expect(stop_btn).to_have_count(0)

        # Verify mobile viewport (390x844) has zero horizontal overflow and zero inline styles.
        await page.set_viewport_size({"width": 390, "height": 844})
        assert await page.locator("[style]").count() == 0
        assert await page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        await page.set_viewport_size({"width": 1280, "height": 800})

        # Follow-up message works cleanly after cancellation.
        await page.locator("#message").fill("Follow up after stop")
        await page.locator("#send").click()
        await expect(page.locator("#conversation")).to_contain_text(
            "Recovered response after Stop."
        )


@spec(
    given="a session with a turn currently running",
    when="sending a follow-up steering message mid-run on desktop and mobile",
    then=(
        "a live queued indicator appears, clears when consumed, and keeps strict CSP with zero "
        "overflow"
    ),
)
async def test_web_mid_run_steering_queues_and_clears_live(make_runtime, serve, browser_page):

    class GatedSteeringWebProvider(MockModelProvider):
        def __init__(self) -> None:
            super().__init__([])
            self.first_started = asyncio.Event()
            self.release_first = asyncio.Event()
            self.calls = 0

        async def complete(self, model_context, *, session_id: str, call_id: str) -> ModelResponse:
            self.calls += 1
            if self.calls == 1:
                self.first_started.set()
                await self.release_first.wait()
                return ModelResponse(
                    session_id=session_id,
                    call_id=call_id,
                    content="First turn finished.",
                )
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content="Steered follow-up finished.",
            )

    provider = GatedSteeringWebProvider()
    runtime, _ = await make_runtime(provider)
    await runtime.create_session(session_id="saved")

    page = browser_page
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await _select(page, address, url)

        # Start gated turn 1.
        await page.locator("#message").fill("Start first turn")
        await page.locator("#send").click()
        await asyncio.wait_for(provider.first_started.wait(), timeout=5.0)

        # Composer stays unlocked while running and accepts a follow-up message.
        await expect(page.locator("#cancel")).to_be_visible()
        await expect(page.locator("#message")).to_be_enabled()
        await page.locator("#message").fill("Please steer next step")
        await page.locator("#send").click()

        # Live queued badge appears on the message and in the composer bar.
        queued_badge = page.locator('[data-inbox-disposition="queued"]')
        await expect(queued_badge).to_be_visible()
        await expect(queued_badge).to_contain_text("Queued for next step")
        await expect(page.locator('[data-queued-count="1"]')).to_be_visible()

        # Strict CSP (zero inline styles) & zero overflow on desktop (1280x800) / mobile (390x844).
        assert await page.locator("[style]").count() == 0
        assert await page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        await page.set_viewport_size({"width": 390, "height": 844})
        assert await page.locator("[style]").count() == 0
        assert await page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        await page.set_viewport_size({"width": 1280, "height": 800})

        # Release turn 1: queued indicator clears live over WS and both responses render in order.
        provider.release_first.set()
        await expect(page.locator("#conversation")).to_contain_text("First turn finished.")
        await expect(page.locator("#conversation")).to_contain_text("Steered follow-up finished.")
        await expect(queued_badge).to_have_count(0)
        await expect(page.locator("[data-queued-count]")).to_have_count(0)
