"""Web UI E2E tests for event-sourced Session Forking, lineage badge, CSP, and responsive layout."""

from __future__ import annotations

import pytest
from playwright.async_api import expect

from duraagent.harness.runtime import ModelResponse
from duraagent.harness.testing import MockModelProvider
from tests._support.browser import browser_page as browser_page
from tests._support.browser import (
    choose_runtime,
    running_web,
    select_session,
    wait_for_event,
)
from tests._support.spec import spec

pytestmark = pytest.mark.contract


@spec(
    given="a multi-turn foreground session",
    when="forking from an earlier historical turn and continuing both branches",
    then=(
        "the fork displays a lineage badge, diverges cleanly, and respects strict CSP and zero "
        "overflow"
    ),
)
async def test_web_session_fork_from_turn_lineage_divergence_csp_and_overflow(
    make_runtime, serve, browser_page
):
    provider = MockModelProvider(
        [
            ModelResponse(session_id="t", call_id="t", content="First answer"),
            ModelResponse(session_id="t", call_id="t", content="Second answer"),
            ModelResponse(session_id="t", call_id="t", content="Divergent branch answer"),
        ]
    )
    runtime, store = await make_runtime(provider)
    page = browser_page
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await runtime.create_session(
            session_id="origin-session",
            metadata={"title": "Origin Session"},
        )
        await runtime.submit_message(session_id="origin-session", content="First question")
        await runtime.wait_idle(session_id="origin-session")
        history_after_turn_1 = await store.read_history(session_id="origin-session")
        turn_1_seq = history_after_turn_1[-1].index

        await runtime.submit_message(session_id="origin-session", content="Second question")
        await runtime.wait_idle(session_id="origin-session")

        await choose_runtime(page, address, url)
        await select_session(page, "origin-session")

        # Both turns are visible in the origin session
        await expect(page.locator(".assistant-message")).to_have_count(2)

        # 1. Click "Fork from here" on the first assistant turn
        fork_btn = page.locator(f'[data-fork-from-sequence="{turn_1_seq}"]')
        await expect(fork_btn).to_be_visible()
        await fork_btn.click()

        # Automatically switches to the forked session with lineage badge
        lineage = page.locator('[data-fork-lineage="origin-session"]')
        await expect(lineage).to_be_visible()
        await expect(lineage).to_have_attribute("data-fork-sequence-meta", str(turn_1_seq))
        await expect(lineage).to_contain_text(f"Forked from origin-session @ #{turn_1_seq}")

        forked_id = (await page.locator("#selected").get_attribute("data-session-id") or "").strip()
        assert forked_id and forked_id != "origin-session"

        # Forked session contains only Turn 1 (NOT Turn 2)
        await expect(page.locator(".assistant-message")).to_have_count(1)
        await expect(page.locator(".assistant-message").first).to_contain_text("First answer")

        # 2. Send a divergent follow-up in the forked session
        composer = page.get_by_label("User message", exact=True)
        await composer.fill("Alternative second question")
        await composer.press("Enter")
        await wait_for_event(runtime, forked_id, "ModelResultEvent", count=2)
        await expect(page.locator(".assistant-message")).to_have_count(2)
        await expect(page.locator(".assistant-message").nth(1)).to_contain_text(
            "Divergent branch answer"
        )

        # 3. Click lineage badge to jump back to origin session and verify it is untouched
        await lineage.click()
        await expect(page.locator("#selected")).to_have_attribute(
            "data-session-id", "origin-session"
        )
        await expect(page.locator(".assistant-message")).to_have_count(2)
        await expect(page.locator(".assistant-message").nth(1)).to_contain_text("Second answer")

        # 4. Header "Fork" button forks from the latest checkpoint
        await expect(page.locator("#fork-session")).to_be_visible()
        await page.locator("#fork-session").click()
        await expect(page.locator('[data-fork-lineage="origin-session"]')).to_be_visible()
        await expect(page.locator(".assistant-message")).to_have_count(2)

        # 5. Strict CSP (zero inline [style] attributes) and zero horizontal overflow
        assert await page.locator("[style]").count() == 0
        for width, height in ((1280, 800), (390, 844)):
            await page.set_viewport_size({"width": width, "height": height})
            overflow = await page.evaluate(
                "() => document.documentElement.scrollWidth - document.documentElement.clientWidth"
            )
            assert overflow == 0, f"Horizontal overflow {overflow}px at {width}x{height}"
