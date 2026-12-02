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
            "Web frontend build output is missing. Run `npm run build` in "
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
    await expect(page.get_by_role("status")).to_contain_text("Connected")
    await page.get_by_label("Runtime", exact=True).select_option(label=name)


async def wait_for_event(runtime, identity, name, count=1):
    async with asyncio.timeout(10):
        while True:
            snapshot = await runtime.restore(session_id=identity)
            events = [event for event in snapshot.history if type(event).__name__ == name]
            if len(events) >= count:
                return events
            await asyncio.sleep(0.01)
