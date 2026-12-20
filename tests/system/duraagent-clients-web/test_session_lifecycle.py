"""Web UI session lifecycle: auto-title, inline rename, archive and restore, and sidebar search."""

from __future__ import annotations

import pytest
from playwright.async_api import expect

from duraagent.harness.runtime import ModelDescriptor, ModelResponse
from duraagent.harness.testing import MockModelProvider
from tests._support.browser import browser_page as browser_page
from tests._support.browser import (
    choose_runtime,
    refresh,
    running_web,
    select_model,
    select_session,
    wait_for_event,
)
from tests._support.spec import spec

pytestmark = pytest.mark.contract

MODEL = ModelDescriptor(
    provider_id="local",
    provider_type="mock",
    vendor="vendor",
    model_id="life-1",
    display_name="Life 1",
)


@spec(
    given="sessions created and managed in the Web UI",
    when="observing auto-title, inline rename, archive/restore, and sidebar search",
    then="all lifecycle actions persist accurately under strict CSP with zero overflow",
)
async def test_web_session_lifecycle_auto_title_rename_archive_search_and_csp(
    make_runtime, serve, browser_page
):
    provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content="Acknowledged.")],
        models=(MODEL,),
        provider_id=MODEL.provider_id,
        provider_type=MODEL.provider_type,
    )
    runtime, _ = await make_runtime(provider)
    await runtime.create_session(session_id="alpha-run", metadata={"title": "Alpha Deployment"})
    await runtime.create_session(session_id="beta-run", metadata={"title": "Beta Audit"})
    page = browser_page

    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)

        # 1. Auto-title after first user prompt on a brand new session
        await select_model(page, "Life 1 (vendor)")
        composer = page.get_by_label("User message", exact=True)
        await composer.fill("Investigate production latency spike")
        await composer.press("Enter")
        await expect(page.locator("#input-panel")).to_have_attribute("data-mode", "conversation")
        await expect(page.locator("#selected")).to_have_text("Investigate production latency spike")
        created_id = (
            await page.locator("#selected").get_attribute("data-session-id") or ""
        ).strip()
        assert created_id
        await wait_for_event(runtime, created_id, "ModelResultEvent")

        # 2. Inline rename in sidebar updates sidebar + header and persists across refresh
        await page.locator(f'[data-rename-session="{created_id}"]').click()
        rename_input = page.locator(f'[data-rename-input="{created_id}"]')
        await expect(rename_input).to_be_visible()
        await rename_input.fill("Latency Root Cause")
        await page.locator(f'[data-rename-save="{created_id}"]').click()
        await expect(page.locator("#selected")).to_have_text("Latency Root Cause")
        await expect(page.locator(f'[data-session-item="{created_id}"]')).to_contain_text(
            "Latency Root Cause"
        )

        await refresh(page)
        await expect(page.locator("#selected")).to_have_text("Latency Root Cause")

        # 3. Sidebar search filters by title and session ID
        search = page.locator("#session-search")
        await search.fill("Beta")
        await expect(page.locator('[data-session-item="beta-run"]')).to_be_visible()
        await expect(page.locator('[data-session-item="alpha-run"]')).to_have_count(0)
        await expect(page.locator(f'[data-session-item="{created_id}"]')).to_have_count(0)

        await search.fill("alpha-run")
        await expect(page.locator('[data-session-item="alpha-run"]')).to_be_visible()
        await expect(page.locator('[data-session-item="beta-run"]')).to_have_count(0)

        await search.fill("")
        await expect(page.locator('[data-session-item="alpha-run"]')).to_be_visible()
        await expect(page.locator('[data-session-item="beta-run"]')).to_be_visible()

        # 4. Archiving removes session from default sidebar; toggle reveals & restores it
        await page.locator('[data-archive-session="alpha-run"]').click()
        await expect(page.locator('[data-session-item="alpha-run"]')).to_have_count(0)

        toggle = page.locator("#toggle-archived")
        await toggle.click()
        await expect(toggle).to_have_attribute("aria-pressed", "true")
        await expect(page.locator('[data-session-item="alpha-run"]')).to_be_visible()
        await expect(page.locator('[data-archived-badge="alpha-run"]')).to_be_visible()

        # Selecting an archived session shows Restore in the header too
        await select_session(page, "alpha-run")
        await expect(page.locator("#restore-active-session")).to_be_visible()
        await page.locator("#restore-active-session").click()
        await expect(page.locator("#restore-active-session")).to_have_count(0)

        await toggle.click()
        await expect(toggle).to_have_attribute("aria-pressed", "false")
        await expect(page.locator('[data-session-item="alpha-run"]')).to_be_visible()

        # 5. Strict CSP (zero inline [style] attributes) and zero horizontal overflow
        assert await page.locator("[style]").count() == 0
        for width, height in ((1280, 800), (390, 844)):
            await page.set_viewport_size({"width": width, "height": height})
            overflow = await page.evaluate(
                "() => document.documentElement.scrollWidth - document.documentElement.clientWidth"
            )
            assert overflow <= 0, f"Horizontal overflow {overflow}px at {width}x{height}"
