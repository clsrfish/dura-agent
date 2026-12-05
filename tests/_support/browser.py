import asyncio
import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from aiohttp import web
from playwright.async_api import async_playwright, expect

from tests._support.paths import ROOT

TOKEN = "test-only-service-token-not-a-credential"
WEB_DIST = ROOT / "packages" / "duraagent-clients-web" / "dist"

UNSAFE = (
    '<img src=x onerror="window.historyExecuted=true"><script>window.historyExecuted=true</script>'
)


@pytest.fixture
async def browser_page():
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            channel=os.environ.get("DURA_WEB_TEST_BROWSER_CHANNEL") or None
        )
        context = await browser.new_context()
        page = await context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            yield page
            assert errors == []
        finally:
            await context.close()
            await browser.close()


async def connect(page, address, service_url, token=TOKEN):
    await page.goto(address)
    await page.get_by_label("Service URL", exact=True).fill(service_url)
    await page.get_by_label("Service token", exact=True).fill(token)
    await page.get_by_role("button", name="Connect", exact=True).click()


async def select_model(
    page,
    label: str,
    *,
    provider: str | None = None,
    reasoning: str | None = None,
    context: int | None = None,
    close: bool = True,
):
    if not await page.locator("#model-menu").is_visible():
        await page.locator("#model").click()
    if not await page.locator("#model-catalog-submenu").is_visible():
        await page.locator('[data-model-submenu-trigger="model"]').click()
    if provider is not None:
        await page.locator(f'[data-model-provider="{provider}"]').click()
    await page.locator(f'[data-model-label="{label}"]').click()
    if reasoning is not None:
        if not await page.locator("#model-menu").is_visible():
            await page.locator("#model").click()
        await page.locator('[data-model-submenu-trigger="effort"]').click()
        await page.locator(f'[data-reasoning-option="{reasoning}"]').click()
    if context is not None:
        if not await page.locator("#model-menu").is_visible():
            await page.locator("#model").click()
        await page.locator('[data-model-submenu-trigger="context"]').click()
        await page.locator(f'[data-context-option="{context}"]').click()
    if close and await page.locator("#model-menu").is_visible():
        await page.keyboard.press("Escape")
        if await page.locator("#model-menu").is_visible():
            await page.keyboard.press("Escape")


async def screenshot(page, name):
    if directory := os.environ.get("DURA_WEB_TEST_ARTIFACTS"):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        await page.screenshot(path=str(root / name), full_page=True)


def cors_headers(origin: str = "*") -> dict[str, str]:
    return {
        "Access-Control-Allow-Origin": origin,
        "Access-Control-Allow-Methods": "GET, POST, PATCH, OPTIONS",
        "Access-Control-Allow-Headers": "Authorization, Content-Type",
    }


def cors_middleware(origin: str = "*"):
    @web.middleware
    async def middleware(request: web.Request, handler):
        if request.method == "OPTIONS":
            return web.Response(status=204, headers=cors_headers(origin))
        response = await handler(request)
        response.headers.update(cors_headers(origin))
        return response

    return middleware


def create_static_app(
    dist: Path = WEB_DIST,
    *,
    csp: str | Callable[[], str] | None = None,
) -> web.Application:
    """Create a minimal test-only static server for the built Web frontend."""
    index = dist / "index.html"
    if not index.is_file():
        raise RuntimeError(
            "Web frontend build output is missing. Run `pnpm run build` in "
            "packages/duraagent-clients-web first."
        )

    @web.middleware
    async def headers(request: web.Request, handler):
        response = await handler(request)
        response.headers.setdefault("Cache-Control", "no-store")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if csp is not None:
            policy = csp() if callable(csp) else csp
            response.headers.setdefault("Content-Security-Policy", policy)
        return response

    async def serve_index(_request: web.Request) -> web.StreamResponse:
        return web.FileResponse(index)

    app = web.Application(middlewares=[headers])
    app.router.add_get("/", serve_index)
    assets = dist / "assets"
    if assets.is_dir():
        app.router.add_static("/assets", assets)
    return app


@asynccontextmanager
async def running_web(*, port: int = 0, csp: str | Callable[[], str] | None = None):
    """Serve the built frontend on loopback and yield its origin."""
    runner = web.AppRunner(create_static_app(csp=csp), handler_cancellation=False, access_log=None)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", port).start()
        yield f"http://127.0.0.1:{runner.addresses[0][1]}"
    finally:
        await runner.cleanup()


async def choose_runtime(page, address, service_url, name="main"):
    await connect(page, address, service_url)
    await expect(page.locator("#quick-new-session")).to_be_visible()


async def select_session(page, identity: str):
    toggle = page.get_by_role("button", name="Toggle sidebar", exact=True)
    if await toggle.is_visible() and await toggle.get_attribute("aria-expanded") == "false":
        await toggle.click()
    await page.wait_for_function(
        """(id) => Array.from(document.querySelectorAll('button[data-session-item]')).some(
            (btn) => btn.getAttribute('data-session-item') === id
        )""",
        arg=identity,
    )
    await page.evaluate(
        """(id) => {
            const buttons = document.querySelectorAll('button[data-session-item]');
            for (const btn of buttons) {
                if (btn.getAttribute('data-session-item') === id) {
                    btn.click();
                    return;
                }
            }
            throw new Error(`Session item not found in sidebar: ${id}`);
        }""",
        identity,
    )


async def disconnect(page):
    await page.locator("#connection-button").click()
    await page.locator("#disconnect").click()


async def refresh(page, *, count: int = 1):
    for _ in range(count):
        await page.locator("#connection-button").click()
        await page.locator("#refresh").click()


async def open_debug_tab(page, tab: str):
    """Open the docked right Debug sidebar and select Events, Snapshot, or Protocol."""
    toggle = page.get_by_role("button", name="Toggle protocol inspector", exact=True)
    if await toggle.get_attribute("aria-expanded") != "true":
        await toggle.click()
    if tab == "Events":
        await page.get_by_role("tab", name="Events").click()
    else:
        await page.get_by_role("tab", name=tab, exact=True).click()


async def wait_for_event(runtime, identity, name, count=1):
    async with asyncio.timeout(10):
        while True:
            snapshot = await runtime.restore(session_id=identity)
            events = [event for event in snapshot.history if type(event).__name__ == name]
            if len(events) >= count:
                return events
            await asyncio.sleep(0.01)
