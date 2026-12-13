"""Desktop (1280x800) and mobile (390x844) responsive layout contract tests."""

import pytest
from playwright.async_api import expect

from duraagent.harness.runtime import ModelDescriptor, ModelResponse
from duraagent.harness.testing import MockModelProvider
from tests._support.browser import browser_page as browser_page
from tests._support.browser import (
    choose_runtime,
    connect,
    running_web,
    screenshot,
    wait_for_event,
)
from tests._support.spec import spec

pytestmark = pytest.mark.contract

MODEL = ModelDescriptor(
    provider_id="local", provider_type="mock", vendor="vendor", model_id="resp-1"
)


async def _assert_zero_horizontal_overflow(page, label: str) -> None:
    metrics = await page.evaluate(
        "() => ({ "
        "scrollWidth: document.documentElement.scrollWidth, "
        "innerWidth: window.innerWidth "
        "})"
    )
    assert metrics["scrollWidth"] <= metrics["innerWidth"], (
        f"Horizontal overflow at {label}: "
        f"scrollWidth={metrics['scrollWidth']} > innerWidth={metrics['innerWidth']}"
    )


@spec(
    given="a 1280x800 desktop viewport",
    when="collapsing the sidebar and toggling workspace and inspector drawers",
    then="all views remain usable with zero horizontal overflow",
)
async def test_desktop_collapsible_sidebar_workspace_and_inspector_drawer(
    make_runtime, serve, browser_page
):
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content=(
                    "Desktop workspace reply with `inline_code` and a "
                    "long-token-without-spaces-0123456789abcdef."
                ),
            )
        ]
    )
    runtime, _ = await make_runtime(provider)
    await runtime.create_session(
        session_id="desktop-session",
        metadata={"title": "Desktop Session", "mode": "foreground"},
    )
    await runtime.submit_message(session_id="desktop-session", content="Hello desktop")
    await runtime.run(session_id="desktop-session")

    page = browser_page
    await page.set_viewport_size({"width": 1280, "height": 800})

    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        sidebar = page.get_by_role("complementary", name="Resource selection")
        toggle_sidebar = page.get_by_role("button", name="Toggle sidebar", exact=True)

        # Sidebar is visible by default on desktop.
        await expect(sidebar).to_be_visible()
        await expect(toggle_sidebar).to_have_attribute("aria-expanded", "true")

        # Select session from sidebar.
        await sidebar.locator('[data-session-item="desktop-session"]').click()
        await expect(page.locator("#selected")).to_have_text("Desktop Session")
        await expect(page.locator("#conversation")).to_contain_text("Desktop workspace reply")
        await _assert_zero_horizontal_overflow(page, "desktop-default")

        # Collapse and re-expand sidebar.
        await toggle_sidebar.click()
        await expect(toggle_sidebar).to_have_attribute("aria-expanded", "false")
        await expect(sidebar).to_be_hidden()
        await _assert_zero_horizontal_overflow(page, "desktop-sidebar-collapsed")

        await toggle_sidebar.click()
        await expect(toggle_sidebar).to_have_attribute("aria-expanded", "true")
        await expect(sidebar).to_be_visible()

        # Open and close slide-over Protocol Inspector drawer.
        inspector = page.get_by_role("complementary", name="Protocol inspector")
        await expect(inspector).to_be_hidden()
        await page.get_by_role("button", name="Toggle protocol inspector", exact=True).click()
        await expect(inspector).to_be_visible()
        await page.get_by_role("tab", name="Snapshot", exact=True).click()
        await expect(page.locator("#snapshot")).to_contain_text('"session_id": "desktop-session"')
        await _assert_zero_horizontal_overflow(page, "desktop-inspector-open")

        await page.get_by_role("button", name="Close inspector", exact=True).click()
        await expect(inspector).to_be_hidden()

        # Zero inline styles (CSP compliance).
        assert await page.locator("[style]").count() == 0
        await screenshot(page, "web-responsive-desktop.png")


@spec(
    given="a 390x844 mobile viewport",
    when="navigating via the drawer, composer, inspector, and Agent View",
    then="all controls remain accessible with zero horizontal overflow",
)
async def test_mobile_drawer_navigation_pinned_composer_and_zero_overflow(
    make_runtime, serve, browser_page
):
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Mobile reply confirmed.",
            )
        ]
    )
    runtime, _ = await make_runtime(provider)
    await runtime.create_session(
        session_id="mobile-session-alpha",
        metadata={"title": "Mobile Session Alpha", "mode": "foreground"},
    )
    await runtime.create_session(
        session_id="mobile-session-beta",
        metadata={"title": "Mobile Session Beta", "mode": "background"},
    )

    page = browser_page
    await page.set_viewport_size({"width": 390, "height": 844})

    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await connect(page, address, url)
        await expect(page.get_by_role("status")).to_have_attribute("data-state", "ready")

        toggle_sidebar = page.get_by_role("button", name="Toggle sidebar", exact=True)
        # Mobile drawer starts closed.
        await expect(toggle_sidebar).to_have_attribute("aria-expanded", "false")
        await _assert_zero_horizontal_overflow(page, "mobile-initial")

        # Open slide-over navigation drawer, select a session, and verify auto-close.
        await toggle_sidebar.click()
        await expect(toggle_sidebar).to_have_attribute("aria-expanded", "true")
        await _assert_zero_horizontal_overflow(page, "mobile-drawer-open")

        await page.locator('[data-session-item="mobile-session-alpha"]').click()
        await expect(page.locator("#selected")).to_have_text("Mobile Session Alpha")
        await expect(toggle_sidebar).to_have_attribute("aria-expanded", "false")
        await _assert_zero_horizontal_overflow(page, "mobile-session-selected")

        # Re-open drawer and close explicitly via Close sidebar button.
        await toggle_sidebar.click()
        await expect(toggle_sidebar).to_have_attribute("aria-expanded", "true")
        await page.get_by_role("button", name="Close sidebar", exact=True).click()
        await expect(toggle_sidebar).to_have_attribute("aria-expanded", "false")

        # Pinned bottom composer stays inside viewport and sends a message cleanly.
        composer = page.locator("#input-panel")
        await expect(composer).to_be_visible()
        box = await composer.bounding_box()
        assert box is not None
        assert box["y"] + box["height"] <= 844.5
        assert box["x"] + box["width"] <= 390.5

        await page.locator("#message").fill("Hello from mobile")
        await page.get_by_role("button", name="Send message", exact=True).click()
        await wait_for_event(runtime, "mobile-session-alpha", "ModelResultEvent")
        await expect(page.locator("#conversation")).to_contain_text("Mobile reply confirmed.")
        await _assert_zero_horizontal_overflow(page, "mobile-after-send")

        # Slide-over Protocol Inspector on mobile.
        await page.get_by_role("button", name="Toggle protocol inspector", exact=True).click()
        inspector = page.get_by_role("complementary", name="Protocol inspector")
        await expect(inspector).to_be_visible()
        await _assert_zero_horizontal_overflow(page, "mobile-inspector-open")
        await page.keyboard.press("Escape")
        await expect(inspector).to_be_hidden()

        # Agent View and Needs Attention popover on mobile.
        await page.locator("#view-agents").click()
        await expect(page.locator("#agent-view")).to_be_visible()
        await _assert_zero_horizontal_overflow(page, "mobile-agent-view")

        await page.locator("#attention-button").click()
        await expect(page.locator("#attention-popover")).to_be_visible()
        await _assert_zero_horizontal_overflow(page, "mobile-attention-popover")
        await page.keyboard.press("Escape")
        await expect(page.locator("#attention-popover")).to_be_hidden()

        assert await page.locator("[style]").count() == 0
        await screenshot(page, "web-responsive-mobile.png")
