"""Multi-runtime Web UI connections, switching, cross-runtime attention, and disconnect."""

import pytest
from aiohttp.test_utils import TestServer
from playwright.async_api import expect

from duraagent.harness.domain import ModelToolCall
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.runtime import ModelDescriptor, ModelResponse
from duraagent.harness.testing import MockModelProvider
from duraagent.services.bootstrap import create_app as service_app
from tests._support.browser import (
    browser_page as browser_page,
)
from tests._support.browser import (
    connect,
    running_web,
)
from tests._support.spec import spec

pytestmark = pytest.mark.contract

MODEL_A = ModelDescriptor(
    provider_id="mock", provider_type="mock", vendor="vendor", model_id="alpha-1"
)
MODEL_B = ModelDescriptor(
    provider_id="mock", provider_type="mock", vendor="vendor", model_id="beta-1"
)
TOKEN_A = "alpha-secret-token-0123456789abcdef01"
TOKEN_B = "beta-secret-token-fedcba9876543210987"


@spec(
    given="two distinct Service runtimes",
    when=(
        "connecting to both simultaneously, switching views, checking attention, and disconnecting "
        "one"
    ),
    then="sessions, attention queues, and connection state remain isolated per runtime",
)
async def test_multi_runtime_connections_switch_attention_and_disconnect(
    make_runtime, make_store, browser_page
):
    provider_a = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="inq-alpha-1",
                        name="inquire",
                        arguments={"prompt": "Approve Alpha deployment?"},
                    ),
                ),
            ),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Alpha deployed.",
            ),
        ],
        models=(MODEL_A,),
        provider_id=MODEL_A.provider_id,
        provider_type=MODEL_A.provider_type,
    )
    provider_b = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Beta ready.",
            )
        ],
        models=(MODEL_B,),
        provider_id=MODEL_B.provider_id,
        provider_type=MODEL_B.provider_type,
    )

    runtime_a, _ = await make_runtime(provider_a, extensions=[builtin()], store=make_store("alpha"))
    runtime_b, _ = await make_runtime(provider_b, store=make_store("beta"))

    await runtime_a.create_session(
        session_id="alpha-session",
        metadata={"title": "Alpha Work", "mode": "foreground"},
    )
    await runtime_b.create_session(
        session_id="beta-session",
        metadata={"title": "Beta Work", "mode": "foreground"},
    )

    # Trigger an inquiry on Runtime A so it needs attention.
    await runtime_a.submit_message(session_id="alpha-session", content="Deploy alpha")
    await runtime_a.run(session_id="alpha-session")

    page = browser_page
    async with running_web() as browser_origin:
        app_a = service_app(runtime_a, token=TOKEN_A, allowed_origins=(browser_origin,))
        app_b = service_app(runtime_b, token=TOKEN_B, allowed_origins=(browser_origin,))
        async with TestServer(app_a) as server_a, TestServer(app_b) as server_b:
            url_a = str(server_a.make_url("/")).rstrip("/")
            url_b = str(server_b.make_url("/")).rstrip("/")

            alpha_row = page.locator("aside button", has_text="Alpha Work").first
            beta_row = page.locator("aside button", has_text="Beta Work").first

            # 1. Connect to Runtime A via initial Connect form.
            await connect(page, browser_origin, service_url=url_a, token=TOKEN_A)
            await expect(alpha_row).to_be_visible()
            await expect(beta_row).to_have_count(0)
            await expect(page.locator("#sidebar-runtime-switcher")).to_have_count(0)

            # 2. Add Runtime B from the Connection popover without disconnecting Runtime A.
            await page.locator("#connection-button").click()
            await page.locator("#add-connection-toggle").click()
            await page.locator("#add-service-url").fill(url_b)
            await page.locator("#add-connection-label").fill("Beta Runtime")
            await page.locator("#add-token").fill(TOKEN_B)
            await page.locator("#add-connection-submit").click()

            await expect(page.locator("#connection-count")).to_have_text("2")
            await expect(page.locator("#sidebar-runtime-switcher")).to_be_visible()
            await expect(beta_row).to_be_visible()
            await expect(alpha_row).to_have_count(0)

            # 3. Cross-runtime Attention queue shows Runtime A's inquiry while viewing Runtime B.
            await expect(page.locator("#attention-count")).to_have_text("1")
            await page.locator("#attention-button").click()
            await expect(page.locator("#attention-popover")).to_contain_text("Alpha Work")
            await page.locator("#attention-popover button", has_text="Alpha Work").click()

            # Clicking the attention item switches back to Runtime A and opens alpha-session.
            await expect(alpha_row).to_be_visible()
            await expect(page.locator(".inquiry")).to_be_visible()
            await expect(page.locator(".inquiry")).to_contain_text("Approve Alpha deployment?")

            # 4. Rename Runtime A inline in Connection popover and switch via Sidebar switcher.
            await page.locator("#connection-button").click()
            await page.locator("[data-rename-connection='conn-1']").click()
            rename_input = page.get_by_label("Name for", exact=False)
            await rename_input.fill("Alpha Prod")
            await page.get_by_label("Save runtime name").click()
            await expect(page.locator("#sidebar-runtime-switcher")).to_contain_text("Alpha Prod")
            await expect(page.locator("#connection-button")).to_contain_text("Alpha Prod")
            await page.locator("#connection-button").click()

            await page.locator("#sidebar-runtime-switcher button", has_text="Beta Runtime").click()
            await expect(beta_row).to_be_visible()
            await expect(alpha_row).to_have_count(0)

            # Strict CSP (zero inline [style]) and zero horizontal overflow on desktop & mobile.
            assert await page.locator("[style]").count() == 0
            for width, height in ((1280, 800), (390, 844)):
                await page.set_viewport_size({"width": width, "height": height})
                overflow = await page.evaluate(
                    "() => document.documentElement.scrollWidth > window.innerWidth"
                )
                assert overflow is False, f"Horizontal overflow detected at {width}x{height}"
            await page.set_viewport_size({"width": 1280, "height": 800})

            # 5. Disconnect active Runtime B -> falls back cleanly to Runtime A.
            await page.locator("#connection-button").click()
            await page.locator("#disconnect").click()
            await expect(page.locator("#sidebar-runtime-switcher")).to_have_count(0)
            await expect(alpha_row).to_be_visible()

            # 6. Disconnect remaining Runtime A -> returns to Connect screen, zero storage leakage.
            await page.locator("#connection-button").click()
            await page.locator("#disconnect").click()
            await expect(page.locator("#connect-form")).to_be_visible()

            storage = await page.evaluate(
                """() => ({
                    localStorage: localStorage.length,
                    sessionStorage: sessionStorage.length,
                    cookie: document.cookie,
                })"""
            )
            assert storage == {"localStorage": 0, "sessionStorage": 0, "cookie": ""}
            assert await page.context.cookies() == []
