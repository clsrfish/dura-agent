"""Web UI E2E tests for live mid-session model/reasoning switching, CSP, and responsive layout."""

from __future__ import annotations

import pytest
from playwright.async_api import expect

from duraagent.harness.domain import ModelSettings, SessionChoices
from duraagent.harness.runtime import ModelDescriptor, ModelResponse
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

CATALOG = (
    ModelDescriptor(
        provider_id="mock",
        provider_type="mock",
        vendor="mock",
        model_id="alpha",
        display_name="Alpha Model",
        reasoning_efforts=("low", "medium"),
        max_context_window_tokens=128_000,
    ),
    ModelDescriptor(
        provider_id="mock",
        provider_type="mock",
        vendor="mock",
        model_id="beta",
        display_name="Beta Model",
        reasoning_efforts=("low", "medium", "high"),
        max_context_window_tokens=200_000,
    ),
)

MODEL_ALPHA = CATALOG[0].name
MODEL_BETA = CATALOG[1].name


@spec(
    given="an existing foreground session",
    when="changing the model and reasoning effort via the live ModelPicker",
    then="the configuration persists on the session while preserving strict CSP and zero overflow",
)
async def test_web_live_mid_session_model_and_reasoning_picker_csp_and_overflow(
    make_runtime, serve, browser_page
):
    provider = MockModelProvider(
        [
            ModelResponse(session_id="t", call_id="t", content="Turn 1 with Alpha"),
            ModelResponse(session_id="t", call_id="t", content="Turn 2 with Beta High"),
        ],
        models=CATALOG,
    )
    runtime, _ = await make_runtime(provider)
    page = browser_page
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await runtime.create_session(
            session_id="live-cfg-web",
            config=SessionChoices(
                system_prompt="You are a test assistant.",
                model=ModelSettings(name=MODEL_ALPHA, reasoning_effort="low"),
                max_operations_per_run=5,
            ),
            metadata={"title": "Live Config Session"},
        )
        await runtime.submit_message(session_id="live-cfg-web", content="First turn")
        await runtime.wait_idle(session_id="live-cfg-web")
        assert provider.requests[0].model.name == MODEL_ALPHA

        await choose_runtime(page, address, url)
        await select_session(page, "live-cfg-web")

        # ModelPicker is visible inside existing foreground session composer
        picker_trigger = page.locator("#model")
        await expect(picker_trigger).to_be_visible()
        await expect(picker_trigger).to_contain_text("Alpha Model")

        # 1. Switch model from Alpha Model -> Beta Model
        await picker_trigger.click()
        await page.locator('[data-model-submenu-trigger="model"]').click()
        await page.locator(f'[data-model-option="{MODEL_BETA}"]').click()
        await expect(picker_trigger).to_contain_text("Beta Model")

        # Inline config-updated pill appears in the timeline
        await expect(page.locator('[data-config-updated="true"]').first).to_be_visible()

        # 2. Switch reasoning effort to High
        if not await page.locator('[data-model-submenu-trigger="effort"]').is_visible():
            await picker_trigger.click()
        await page.locator('[data-model-submenu-trigger="effort"]').click()
        await page.locator('[data-reasoning-option="high"]').click()
        await expect(picker_trigger).to_contain_text("High")

        # Close menu
        await page.keyboard.press("Escape")

        # 3. Reload page and verify switched config persists from server
        await page.reload()
        await choose_runtime(page, address, url)
        await select_session(page, "live-cfg-web")
        await expect(page.locator("#model")).to_contain_text("Beta Model")
        await expect(page.locator("#model")).to_contain_text("High")

        # 4. Send Turn 2 and verify backend receives Beta Model + High reasoning
        composer = page.get_by_label("User message", exact=True)
        await composer.fill("Second turn after live switch")
        await composer.press("Enter")
        await wait_for_event(runtime, "live-cfg-web", "ModelResultEvent", count=2)
        await expect(page.locator(".assistant-message")).to_have_count(2)
        assert provider.requests[1].model.name == MODEL_BETA
        assert provider.requests[1].model.reasoning_effort == "high"

        # 5. Strict CSP (zero inline [style] attributes) and zero horizontal overflow
        assert await page.locator("[style]").count() == 0
        for width, height in ((1280, 800), (390, 844)):
            await page.set_viewport_size({"width": width, "height": height})
            overflow = await page.evaluate(
                "() => document.documentElement.scrollWidth - document.documentElement.clientWidth"
            )
            assert overflow == 0, f"Horizontal overflow {overflow}px at {width}x{height}"
