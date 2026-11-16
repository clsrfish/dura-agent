import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from aiohttp import web
from playwright.async_api import async_playwright, expect

from duraagent.clients.web import create_app

TOKEN = "test-only-service-token-not-a-credential"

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


async def connect(page, address, token=TOKEN):
    await page.goto(address)
    await page.get_by_label("Service token", exact=True).fill(token)
    await page.get_by_role("button", name="Connect", exact=True).click()


async def screenshot(page, name):
    if directory := os.environ.get("DURA_WEB_TEST_ARTIFACTS"):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        await page.screenshot(path=str(root / name), full_page=True)


@asynccontextmanager
async def running_web(upstream):
    """Use the standalone host's non-cancelling HTTP lifetime for late-response scenarios."""
    runner = web.AppRunner(create_app(upstream), handler_cancellation=False, access_log=None)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        yield f"http://127.0.0.1:{runner.addresses[0][1]}/"
    finally:
        await runner.cleanup()


async def choose_runtime(page, address, name="main"):
    await connect(page, address)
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
