"""Browser acceptance through the real loopback Web host and public Service resources."""

import asyncio
import json
import re
from unittest.mock import AsyncMock

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from playwright.async_api import expect

from duraagent.harness.domain import (
    ModelSettings,
    ModelToolCall,
    SessionChoices,
    TurnLimitReachedEvent,
)
from duraagent.harness.extensions.api import ExtensionRegistry, ExtensionSpec
from duraagent.harness.extensions.builtin import register as register_builtin
from duraagent.harness.runtime import ModelDescriptor, ModelResponse, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from tests._support.browser import (
    TOKEN,
    UNSAFE,
    choose_runtime,
    connect,
    cors_headers,
    cors_middleware,
    disconnect,
    open_debug_tab,
    refresh,
    running_web,
    screenshot,
    select_model,
    select_session,
    wait_for_event,
)
from tests._support.browser import browser_page as browser_page


def _write_pattern(operation: str) -> str:
    return {
        "create": "**/v1/sessions",
        "send": "**/v1/sessions/*/messages",
        "resume": "**/v1/sessions/*/continuations",
    }[operation]


async def _pause_at_turn_limit(store, session_id: str) -> None:
    assert await store.acquire_run(session_id=session_id, owner="test-turn-limit", lease_seconds=30)
    try:
        history = await store.read_history(session_id=session_id)
        await store.append(
            session_id=session_id,
            owner="test-turn-limit",
            lease_seconds=30,
            expected_next_index=len(history),
            events=(
                TurnLimitReachedEvent(
                    session_id=session_id, turn_id="turn-limit", limit=1, operations=1
                ),
            ),
        )
    finally:
        await store.release_run(session_id=session_id, owner="test-turn-limit")


pytestmark = pytest.mark.contract


@pytest.mark.requirement("WEB-001", "WEB-002", "WEB-003", "ARC-003")
@pytest.mark.architecture("Client", "Client connection")
@pytest.mark.diagram("clients/web/browse.sequence:read", "clients/web/browse.sequence:isolation")
async def test_real_browser_reads_saved_sessions_history_and_clears_authority(
    make_runtime, make_store, serve, browser_page
):
    """Given persisted work, when browsing and refreshing, then read facts without executing."""
    provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content="done")]
    )
    runtime, store = await make_runtime(provider)
    empty, _ = await make_runtime(MockModelProvider([]), store=make_store("empty"))
    identity = "会话/a%2Fb?#"
    await runtime.create_session(session_id=identity, metadata={"unsafe": UNSAFE})
    await runtime.submit_message(session_id=identity, content=UNSAFE)
    await runtime.run(session_id=identity)
    await runtime.create_session(session_id="a..b")
    before = await store.read_snapshot(session_id=identity)
    page = browser_page
    requests = []
    page.on("request", lambda request: requests.append(request))
    async with running_web() as address:
        empty_url = await serve(empty, allowed_origins=(address,))
        url = await serve(runtime, allowed_origins=(address,))
        await connect(page, address, empty_url)
        await expect(page.get_by_role("status")).to_contain_text("No saved Sessions")
        await expect(page.get_by_label("Service token", exact=True)).to_have_count(0)
        await disconnect(page)
        await connect(page, address, url)
        await expect(page.get_by_role("status")).to_have_attribute(
            "data-state", re.compile(r"^(ready|empty)$")
        )
        await select_session(page, identity)
        await expect(page.locator("#selected")).to_have_text(identity)
        await expect(page.locator("#snapshot")).to_contain_text(UNSAFE.replace('"', '\\"'))
        assert await page.locator("#history li").count() == len(before.history)
        positions = await page.locator("#history summary").all_text_contents()
        assert all(value.startswith(f"#{index} · ") for index, value in enumerate(positions))
        assert "SessionCreatedEvent" in positions[0]
        assert before.history[0].event.event_id in positions[0]
        assert any("ModelResultEvent" in value for value in positions)
        await open_debug_tab(page, "Events")
        await page.locator("#history summary").first.click()
        await expect(page.locator("#history pre").first).to_be_visible()
        await page.get_by_role("button", name="Close inspector", exact=True).click()
        assert await page.evaluate("window.historyExecuted") is None
        assert await page.locator("#content img, #content script").count() == 0
        await screenshot(page, "web-desktop.png")
        await page.set_viewport_size({"width": 390, "height": 844})
        assert await page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        await screenshot(page, "web-mobile.png")
        await runtime.create_session(session_id="newly-created")
        await refresh(page)
        await expect(page.locator("#selected")).to_have_text(identity)
        await expect(page.locator("[data-session-item]")).to_have_count(3)
        await select_session(page, "a..b")
        await expect(page.locator("#selected")).to_have_text("a..b")
        assert await page.evaluate("localStorage.length + sessionStorage.length") == 0
        assert await page.context.cookies() == []
        assert all(TOKEN not in request.url for request in requests)
        methods = {request.method for request in requests}
        assert "GET" in methods and methods <= {"GET", "OPTIONS"}
        assert await store.read_snapshot(session_id=identity) == before
        assert len(provider.requests) == 1
        await page.reload()
        await expect(page.get_by_role("status")).to_contain_text("Disconnected")
        await expect(page.locator("#snapshot")).to_be_empty()
        await connect(page, address, url)
        await expect(page.get_by_role("status")).to_have_attribute(
            "data-state", re.compile(r"^(ready|empty)$")
        )
        await disconnect(page)
        await expect(page.get_by_role("status")).to_contain_text("Token and displayed data cleared")
        await expect(page.get_by_label("Service token", exact=True)).to_be_enabled()
        await expect(page.locator("#quick-new-session")).to_have_count(0)


@pytest.mark.requirement("WEB-002", "WEB-003")
@pytest.mark.diagram("clients/web/browse.sequence:isolation")
async def test_browser_reports_auth_storage_failures_and_unavailable_service(
    make_runtime, serve, browser_page, monkeypatch
):
    """Given rejected reads, when browsing, then show errors rather than empty data."""
    runtime, store = await make_runtime(MockModelProvider([]))
    page = browser_page
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await connect(page, address, url, token="wrong")
        await expect(page.get_by_role("status")).to_have_attribute("data-state", "unauthorized")
        await expect(page.locator("#token")).to_be_enabled()
        await expect(page.locator("#token")).to_have_value("")
        await connect(page, address, url)
        await expect(page.get_by_role("status")).to_have_attribute(
            "data-state", re.compile(r"^(ready|empty)$")
        )
        monkeypatch.setattr(store, "read_snapshots", AsyncMock(side_effect=OSError("test failure")))
        await refresh(page)
        await expect(page.get_by_role("status")).to_have_attribute("data-state", "unavailable")
        await expect(page.get_by_role("status")).to_contain_text("Internal service failure")
        assert "test failure" not in await page.locator("body").inner_text()
        await screenshot(page, "web-error.png")
    service = TestServer(web.Application())
    await service.start_server()
    dead_url = str(service.make_url("/")).rstrip("/")
    await service.close()
    async with running_web() as address:
        await connect(page, address, dead_url)
        await expect(page.get_by_role("status")).to_have_attribute("data-state", "unavailable")


@pytest.mark.parametrize(
    "case",
    ["empty", "malformed", "bad-shape", "redirect", "unknown-event", "bad-order", "wrong-identity"],
)
@pytest.mark.requirement("WEB-001", "WEB-002", "WEB-003", "ARC-003")
@pytest.mark.diagram("clients/web/browse.sequence:read", "clients/web/browse.sequence:isolation")
async def test_browser_validates_responses_and_keeps_unrecognized_facts_visible(
    make_runtime, serve, browser_page, case
):
    """Given unusual data, when read, then reject invalid envelopes but retain unknown facts."""
    runtime, _ = await make_runtime(MockModelProvider([]))
    await runtime.create_session(session_id="saved")
    real_url = await serve(runtime)
    async with (
        ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as http,
        http.get(real_url + "/v1/sessions/saved") as response,
    ):
        snapshot = await response.json()

    async def upstream(request):
        if request.path.endswith("/events"):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.receive_json()
            await ws.send_json({"type": "checkpoint", "cursor": 0})
            async for _ in ws:
                pass
            return ws
        if request.path == "/v1/models":
            return web.json_response({"models": []})
        if request.path == "/v1/sessions":
            if case == "empty":
                return web.json_response([])
            if case == "malformed":
                return web.Response(text="{", content_type="application/json")
            if case == "bad-shape":
                return web.json_response([4])
            if case == "redirect":
                raise web.HTTPFound(real_url + "/v1/sessions")
            return web.json_response([{"session_id": "saved"}])
        if request.path.endswith("/history"):
            return web.json_response(
                [
                    {
                        "index": 1 if case == "bad-order" else 0,
                        "recorded_at": "2030-01-01T00:00:00Z",
                        "event": {
                            "version": 1,
                            "record": {
                                "type": "FutureEvent",
                                "fields": {"event_id": "future", "payload": UNSAFE},
                            },
                        },
                    }
                ]
            )
        return web.json_response(
            {**snapshot, "session_id": "other"} if case == "wrong-identity" else snapshot
        )

    app = web.Application(middlewares=[cors_middleware()])
    app.router.add_get("/{tail:.*}", upstream)
    page = browser_page
    async with TestServer(app) as service, running_web() as address:
        await connect(page, address, str(service.make_url("/")).rstrip("/"))
        if case in {"unknown-event", "bad-order", "wrong-identity"}:
            await expect(page.get_by_role("status")).to_have_attribute(
                "data-state", re.compile(r"^(ready|empty)$")
            )
            await select_session(page, "saved")
        expected = (
            "empty"
            if case == "empty"
            else "ready"
            if case == "unknown-event"
            else "unavailable"
            if case == "redirect"
            else "invalid-response"
        )
        await expect(page.get_by_role("status")).to_have_attribute("data-state", expected)
        if case == "unknown-event":
            await open_debug_tab(page, "Events")
            await expect(page.locator("#history")).to_contain_text("FutureEvent")
            await page.locator("#history summary").click()
            assert (
                json.loads(await page.locator("#history pre").inner_text())["event"]["record"][
                    "fields"
                ]["payload"]
                == UNSAFE
            )
            assert await page.evaluate("window.historyExecuted") is None
        else:
            await expect(page.locator("#resource")).to_be_hidden()


@pytest.mark.requirement("WEB-002", "WEB-003")
@pytest.mark.diagram("clients/web/browse.sequence:isolation")
async def test_browser_switch_refresh_and_disconnect_invalidate_delayed_reads(
    make_runtime, make_store, serve, browser_page, monkeypatch
):
    """Given pending reads, when selection or authority changes, then old results never reappear."""
    main, store = await make_runtime(MockModelProvider([]))
    other, _ = await make_runtime(MockModelProvider([]), store=make_store("other"))
    await main.create_session(session_id="slow")
    await main.create_session(session_id="fast")
    await other.create_session(session_id="other-only")
    page = browser_page
    entered, release, completed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    original = store.read_history

    async def delayed(*, session_id):
        try:
            if session_id == "slow":
                entered.set()
                await release.wait()
            return await original(session_id=session_id)
        finally:
            if session_id == "slow":
                completed.set()

    async def finish_old_request():
        release.set()
        await asyncio.wait_for(completed.wait(), 5)
        await page.evaluate(
            "() => new Promise(resolve => requestAnimationFrame("
            "() => requestAnimationFrame(resolve)))"
        )
        completed.clear()

    monkeypatch.setattr(store, "read_history", delayed)
    async with running_web() as address:
        url = await serve(main, allowed_origins=(address,))
        await connect(page, address, url)
        await expect(page.get_by_role("status")).to_have_attribute(
            "data-state", re.compile(r"^(ready|empty)$")
        )
        await select_session(page, "slow")
        await asyncio.wait_for(entered.wait(), 5)
        await expect(page.get_by_role("status")).to_have_attribute("data-state", "loading")
        await select_session(page, "fast")
        await expect(page.locator("#selected")).to_have_text("fast")
        await finish_old_request()
        await expect(page.locator("#selected")).to_have_text("fast")
        await refresh(page, count=3)
        await expect(page.locator("#selected")).to_have_text("fast")
        release.clear()
        entered.clear()
        await select_session(page, "slow")
        await asyncio.wait_for(entered.wait(), 5)
        await disconnect(page)
        await finish_old_request()
        await expect(page.get_by_role("status")).to_have_attribute("data-state", "disconnected")
        await expect(page.locator("#snapshot")).to_be_empty()
        await expect(page.locator("#history")).to_be_empty()


@pytest.mark.requirement("WEB-002", "WEB-003")
@pytest.mark.diagram("clients/web/browse.sequence:isolation")
async def test_runtime_directory_races_and_old_failures_cannot_clear_a_new_connection(
    make_runtime, make_store, serve, browser_page, monkeypatch
):
    """Given a delayed directory failure, when reconnecting elsewhere, then keep the new view."""
    main, store = await make_runtime(MockModelProvider([]))
    other, _ = await make_runtime(MockModelProvider([]), store=make_store("other"))
    await other.create_session(session_id="other-only")
    entered, release, completed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def delayed_directory():
        entered.set()
        try:
            await release.wait()
            raise OSError("old directory failed")
        finally:
            completed.set()

    monkeypatch.setattr(store, "read_snapshots", delayed_directory)
    page = browser_page
    async with running_web() as address:
        url_main = await serve(main, allowed_origins=(address,))
        url_other = await serve(other, allowed_origins=(address,))
        await connect(page, address, url_main)
        await asyncio.wait_for(entered.wait(), 5)
        await disconnect(page)
        await page.get_by_label("Service URL", exact=True).fill(url_other)
        await page.get_by_label("Service token", exact=True).fill(TOKEN)
        await page.get_by_role("button", name="Connect", exact=True).click()
        await expect(page.get_by_role("status")).to_have_attribute(
            "data-state", re.compile(r"^(ready|empty)$")
        )
        await select_session(page, "other-only")
        await expect(page.locator("#selected")).to_have_text("other-only")
        release.set()
        await asyncio.wait_for(completed.wait(), 5)
        await page.evaluate(
            "() => new Promise(resolve => requestAnimationFrame("
            "() => requestAnimationFrame(resolve)))"
        )
        await expect(page.locator("#selected")).to_have_text("other-only")
        await expect(page.get_by_role("status")).to_have_attribute("data-state", "ready")


MODEL = ModelDescriptor(
    provider_id="test/研究", provider_type="mock", vendor="vendor", model_id="model%1"
)


async def open_new_session(page):
    if not await page.locator('#input-panel[data-mode="new-session"]').is_visible():
        await page.locator("#quick-new-session").click()
        await expect(page.locator('#input-panel[data-mode="new-session"]')).to_be_visible()


MODEL_LABEL = f"{MODEL.provider_id} / {MODEL.vendor} / {MODEL.model_id}"


async def fill_creation(page, prompt="Start session"):
    await open_new_session(page)
    await select_model(page, MODEL_LABEL)
    await page.get_by_label("User message", exact=True).fill(prompt)


@pytest.mark.requirement("MOD-003", "EXT-001", "EXT-003", "WEB-004", "SVC-001")
@pytest.mark.diagram("clients/web/browse.sequence:write")
async def test_browser_selects_a_contributed_provider_and_executes_its_session_configuration(
    make_store,
    serve,
    browser_page,
):
    """Given two provider instances, when browser creation overrides one, then execution uses it."""
    from tests._support.provider_extensions import answer, configured, registration

    attempts = []
    runtime = await configured(make_store(), registry=registration(attempts=attempts))
    page = browser_page
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await open_new_session(page)
        await page.locator("#model").click()
        await page.locator('[data-model-submenu-trigger="model"]').click()
        await expect(page.locator("[data-model-provider]")).to_have_count(2)
        await page.locator('[data-model-provider="personal"]').click()
        await page.locator('[data-model-label="personal / vendor / model"]').click()
        assert attempts == []
        await page.get_by_label("User message", exact=True).fill("Use the selected provider")
        await page.get_by_role("button", name="Send message", exact=True).click()
        await expect(page.locator("#input-panel")).to_have_attribute("data-mode", "conversation")
        await expect(page.locator("#history")).to_contain_text("schema")
        created_id = (
            await page.locator("#selected").get_attribute("data-session-id") or ""
        ).strip()
        saved = await runtime.restore(session_id=created_id)
        assert answer(saved) == {
            "provider_id": "personal",
            "label": "schema",
            "model": "personal/vendor/model",
        }
        assert len(attempts) == 1 and attempts[0][0].provider_id == "personal"


@pytest.mark.requirement("WEB-004", "SES-001", "EXT-001", "PRO-002")
@pytest.mark.diagram("clients/web/browse.sequence:write")
async def test_browser_configuration_inherits_globals_and_exposes_minimal_controls(
    make_store,
    serve,
    browser_page,
):
    """Given host defaults, when creating, then distinguish absent and explicit values."""
    store = make_store()
    registry = ExtensionRegistry()
    register_builtin(registry)
    capable_model = ModelDescriptor(
        provider_id=MODEL.provider_id,
        provider_type=MODEL.provider_type,
        vendor=MODEL.vendor,
        model_id=MODEL.model_id,
        reasoning_efforts=("low", "medium", "high"),
        max_context_window_tokens=200_000,
    )
    provider = MockModelProvider(
        [
            ModelResponse(session_id="template", call_id="template", content="first"),
            ModelResponse(session_id="template", call_id="template", content="second"),
        ],
        models=(capable_model,),
        provider_id=MODEL.provider_id,
        provider_type=MODEL.provider_type,
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        default_session_config=SessionChoices(
            system_prompt="global prompt",
            max_operations_per_run=7,
            model=ModelSettings(reasoning_effort="high", context_window_tokens=4096),
        ),
        extension_registry=registry,
        extension_specs=(
            ExtensionSpec(
                id="builtin",
                version="1",
                config={"require_approval": ["delete"]},
            ),
        ),
        extensions=(provider.extension(),),
    )
    await runtime.initialize()
    page = browser_page
    requests = []
    page.on(
        "request",
        lambda request: (
            requests.append(request)
            if request.method == "POST" and request.url.endswith("/sessions")
            else None
        ),
    )
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await open_new_session(page)
        await expect(page.locator("#system-prompt")).to_have_count(0)
        await expect(page.locator("#session-mode")).to_have_count(0)
        await expect(page.locator("#configuration-overrides")).to_have_count(0)
        await expect(page.locator("#new-session-options")).to_have_count(0)
        await select_model(page, MODEL_LABEL)
        await page.get_by_label("User message", exact=True).fill("inherit defaults")
        await page.get_by_role("button", name="Send message", exact=True).click()
        await expect(page.locator("#input-panel")).to_have_attribute("data-mode", "conversation")
        inherited_id = (
            await page.locator("#selected").get_attribute("data-session-id") or ""
        ).strip()
        assert requests[-1].post_data_json == {
            "session_id": inherited_id,
            "model": MODEL.name,
            "reasoning_effort": "medium",
            "context_window_tokens": 128_000,
        }
        inherited = await runtime.restore(session_id=inherited_id)
        assert inherited.config.system_prompt == "global prompt"
        assert inherited.config.model.reasoning_effort == "medium"
        assert inherited.config.model.context_window_tokens == 128_000
        assert inherited.config.max_operations_per_run == 7
        assert next(
            item.config for item in inherited.binding.extensions if item.id == "builtin"
        ) == {"require_approval": ["delete"]}

        await open_new_session(page)
        await select_model(page, MODEL_LABEL, reasoning="low", context=200_000)
        await page.get_by_label("User message", exact=True).fill("override capabilities")
        await page.get_by_role("button", name="Send message", exact=True).click()
        await expect(page.locator("#input-panel")).to_have_attribute("data-mode", "conversation")
        overridden_id = (
            await page.locator("#selected").get_attribute("data-session-id") or ""
        ).strip()
        explicit = await runtime.restore(session_id=overridden_id)
        assert explicit.config.system_prompt == "global prompt"
        assert explicit.config.model.reasoning_effort == "low"
        assert explicit.config.model.context_window_tokens == 200_000


@pytest.mark.requirement("WEB-001", "WEB-004", "WEB-005")
@pytest.mark.diagram("clients/web/browse.sequence:write", "clients/web/browse.sequence:retry")
async def test_browser_creates_with_advertised_model_and_sends_without_double_admission(
    make_runtime, serve, browser_page
):
    """Given advertised models, when creating and sending, then select and display saved facts."""
    capable_model = ModelDescriptor(
        provider_id=MODEL.provider_id,
        provider_type=MODEL.provider_type,
        vendor=MODEL.vendor,
        model_id=MODEL.model_id,
        reasoning_efforts=("low", "high"),
    )
    provider = MockModelProvider(
        [
            ModelResponse(session_id="template", call_id="template", content="initial answer"),
            ModelResponse(
                session_id="template", call_id="template", content="deterministic answer"
            ),
        ],
        models=(capable_model,),
        provider_id=MODEL.provider_id,
        provider_type=MODEL.provider_type,
    )
    runtime, _ = await make_runtime(provider)
    page = browser_page
    writes = []
    entered, release = asyncio.Event(), asyncio.Event()
    hold_next_send = False

    async def hold_send(route):
        if route.request.method != "POST" or not hold_next_send:
            await route.continue_()
            return
        writes.append(route.request.post_data_json)
        response = await route.fetch()
        entered.set()
        await release.wait()
        await route.fulfill(response=response)

    await page.route("**/v1/sessions/*/messages", hold_send)
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await select_model(page, MODEL_LABEL, reasoning="high")
        await page.get_by_label("User message", exact=True).fill("Kickoff")
        await page.get_by_role("button", name="Send message", exact=True).click()
        await expect(page.locator("#input-panel")).to_have_attribute("data-mode", "conversation")
        identity = (await page.locator("#selected").get_attribute("data-session-id") or "").strip()
        await wait_for_event(runtime, identity, "ModelResultEvent")
        snapshot = await runtime.restore(session_id=identity)
        assert snapshot.config.model.name == MODEL.name
        assert snapshot.config.model.reasoning_effort == "high"
        assert snapshot.config.system_prompt == ""

        hold_next_send = True
        await page.get_by_label("User message", exact=True).fill(UNSAFE)
        try:
            await page.get_by_role("button", name="Send message", exact=True).click(click_count=2)
            await asyncio.wait_for(entered.wait(), 5)
            await expect(page.locator("#send")).to_be_disabled()
            await expect(page.locator("#resume")).to_have_count(0)
            await refresh(page)
            await expect(page.locator("#selected")).to_have_attribute("data-session-id", identity)
            assert len(writes) == 1
        finally:
            release.set()
        await expect(page.locator("#input-status")).to_contain_text("not execution completion")
        await expect(page.locator("#message")).to_have_value("")
        await expect(page.locator("#history")).to_contain_text("deterministic answer")
        assert len(await wait_for_event(runtime, identity, "UserInputEvent")) == 2
        assert len(provider.requests) == 2
        assert await page.evaluate("window.historyExecuted") is None
        assert await page.locator("#input-panel img, #input-panel script").count() == 0
        await screenshot(page, "web-input-desktop.png")
        await page.set_viewport_size({"width": 390, "height": 844})
        assert await page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        await screenshot(page, "web-input-mobile.png")


@pytest.mark.parametrize("operation", ["send", "resume"])
@pytest.mark.requirement("WEB-004", "WEB-005")
@pytest.mark.diagram("clients/web/browse.sequence:write", "clients/web/browse.sequence:retry")
async def test_browser_lost_receipt_retry_reuses_original_identity_and_payload(
    make_runtime, serve, browser_page, operation
):
    """Given lost replies after admission, when explicitly retried, then reuse one durable input."""
    provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content="done")]
    )
    runtime, store = await make_runtime(provider)
    await runtime.create_session(session_id="a..b")
    if operation == "resume":
        await _pause_at_turn_limit(store, "a..b")
    await runtime.create_session(session_id="other")
    page = browser_page
    requests = []

    async def lose_first(route):
        if route.request.method != "POST":
            await route.continue_()
            return
        requests.append((route.request.url, route.request.post_data_json))
        response = await route.fetch()
        if len(requests) == 1:
            await route.abort("connectionreset")
        else:
            await route.fulfill(response=response)

    await page.route(_write_pattern(operation), lose_first)
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await select_session(page, "a..b")
        if operation == "send":
            await page.get_by_label("User message", exact=True).fill("original message")
        await page.locator("#send" if operation == "send" else "#resume").click()
        await expect(page.locator("#input-status")).to_contain_text("Result unknown")
        original = requests[0]
        assert original[1]["input_id"]
        if operation == "send":
            await expect(page.locator("#message")).to_have_value("original message")
        await refresh(page)
        await expect(page.locator("#selected")).to_have_text("a..b")
        await expect(page.locator("#input-status")).to_contain_text("Result unknown")
        await select_session(page, "other")
        await expect(page.locator("#input-status")).to_be_empty()
        await expect(page.locator("#message")).to_have_value("")
        await select_session(page, "a..b")
        await expect(page.locator("#input-status")).to_contain_text("Result unknown")
        await disconnect(page)
        await expect(page.locator("#input-panel")).to_have_count(0)
        await page.get_by_label("Service token", exact=True).fill(TOKEN)
        await page.get_by_role("button", name="Connect", exact=True).click()
        await expect(page.get_by_role("status")).to_have_attribute(
            "data-state", re.compile(r"^(ready|empty)$")
        )
        await select_session(page, "a..b")
        await page.get_by_role("button", name="Retry original input", exact=True).click()
        await expect(page.locator("#input-status")).to_contain_text("already admitted")
        await expect(page.locator("#input-status")).to_have_attribute("data-state", "accepted")
        assert requests == [original, original]
        name = "UserInputEvent" if operation == "send" else "ResumeRequestedEvent"
        events = await wait_for_event(runtime, "a..b", name)
        assert len(events) == 1 and events[0].event_id == original[1]["input_id"]
        other = await runtime.restore(session_id="other")
        assert len(other.history) == 1
        await screenshot(page, f"web-{operation}-retry.png")


@pytest.mark.requirement("WEB-004", "WEB-005")
@pytest.mark.diagram("clients/web/browse.sequence:write", "clients/web/browse.sequence:retry")
async def test_browser_uncertain_creation_conflict_is_never_success_or_overwrite(
    make_runtime, serve, browser_page
):
    """Given a created Session with a lost response, when retried, then show session_exists."""
    capable_model = ModelDescriptor(
        provider_id=MODEL.provider_id,
        provider_type=MODEL.provider_type,
        vendor=MODEL.vendor,
        model_id=MODEL.model_id,
        reasoning_efforts=("low", "high"),
    )
    runtime, _ = await make_runtime(
        MockModelProvider(
            [],
            models=(capable_model,),
            provider_id=MODEL.provider_id,
            provider_type=MODEL.provider_type,
        )
    )
    page = browser_page
    requests = []

    async def lose_first(route):
        if route.request.method != "POST":
            await route.continue_()
            return
        requests.append(route.request.post_data_json)
        response = await route.fetch()
        if len(requests) == 1:
            await route.abort("connectionreset")
        else:
            await route.fulfill(response=response)

    await page.route("**/v1/sessions", lose_first)
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await open_new_session(page)
        await select_model(page, MODEL_LABEL, reasoning="high")
        await page.get_by_label("User message", exact=True).fill("Create uncertain")
        await page.locator("#send").click()
        await expect(page.locator("#create-status")).to_contain_text("Result unknown")
        await expect(page.locator("#model")).to_be_disabled()
        created_id = requests[0]["session_id"]
        before = await runtime.restore(session_id=created_id)
        assert before.config.model.reasoning_effort == "high"
        await page.get_by_role("button", name="Retry original creation", exact=True).click()
        await expect(page.locator("#create-status")).to_contain_text("session_exists")
        await expect(page.locator("#create-status")).to_have_attribute("data-state", "unknown")
        page.once("dialog", lambda dialog: dialog.dismiss())
        await page.locator("#edit-create").click()
        await expect(page.locator("#message")).to_be_disabled()
        await expect(page.locator("#selected")).to_have_count(0)
        await expect(page.locator("#message")).to_have_value("Create uncertain")
        after = await runtime.restore(session_id=created_id)
        assert before.history == after.history
        assert requests[0] == requests[1]
        assert requests[0]["reasoning_effort"] == "high"
        await refresh(page)
        await select_session(page, created_id)
        await expect(page.locator("#selected")).to_have_text(created_id)


@pytest.mark.parametrize("failure", ["empty", "error", "malformed"])
@pytest.mark.requirement("WEB-003", "WEB-004")
@pytest.mark.diagram("clients/web/browse.sequence:write")
async def test_model_discovery_failure_never_invents_models_or_blocks_browsing(
    make_runtime, serve, browser_page, monkeypatch, failure
):
    """Given missing or invalid models, when selecting a Runtime, then disable creation only."""
    provider = MockModelProvider([])
    runtime, _ = await make_runtime(provider)
    await runtime.create_session(session_id="saved")
    if failure == "error":
        monkeypatch.setattr(provider, "models", AsyncMock(side_effect=OSError("test failure")))
    page = browser_page
    if failure == "malformed":

        async def bad_models(route):
            if route.request.method == "OPTIONS":
                await route.continue_()
                return
            await route.fulfill(
                headers=cors_headers(), json=[{"name": "invented-without-metadata"}]
            )

        await page.route("**/v1/models", bad_models)
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await expect(page.locator("#model-status")).to_contain_text(
            "No models" if failure == "empty" else "Model discovery failed"
        )
        await expect(page.locator("#model")).to_be_disabled()
        await expect(page.locator("#send")).to_be_disabled()
        await select_session(page, "saved")
        await expect(page.locator("#selected")).to_have_text("saved")
        assert provider.requests == []


@pytest.mark.parametrize("failure", ["validation", "auth", "refresh"])
@pytest.mark.requirement("WEB-004", "WEB-005")
@pytest.mark.diagram("clients/web/browse.sequence:write", "clients/web/browse.sequence:retry")
async def test_rejection_retains_draft_and_refresh_failure_does_not_change_admission(
    make_runtime, serve, browser_page, failure
):
    """Given rejection or failed follow-up reads, when sending, then preserve admission truth."""
    provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content="done")]
    )
    runtime, _ = await make_runtime(provider)
    await runtime.create_session(session_id="saved")
    page = browser_page
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await select_session(page, "saved")
        await expect(page.locator("#selected")).to_have_text("saved")
        if failure != "refresh":

            async def reject_send(route):
                if route.request.method == "OPTIONS":
                    await route.continue_()
                    return
                await route.fulfill(
                    status=401 if failure == "auth" else 400,
                    headers=cors_headers(),
                    json={
                        "error": {
                            "code": "unauthorized" if failure == "auth" else "invalid_request",
                            "message": "Test rejection",
                        }
                    },
                )

            await page.route("**/v1/sessions/*/messages", reject_send)
        else:

            async def fail_history(route):
                if route.request.method == "OPTIONS":
                    await route.continue_()
                    return
                await route.fulfill(
                    status=500,
                    headers=cors_headers(),
                    json={"error": {"code": "internal_error", "message": "Read failed"}},
                )

            await page.route("**/v1/sessions/*/history", fail_history)
        await page.get_by_label("User message", exact=True).fill("retained draft")
        await page.locator("#send").click()
        if failure == "refresh":
            await expect(page.get_by_role("status")).to_contain_text("Read failed")
            await expect(page.locator("#input-status")).to_contain_text("Input accepted")
            await expect(page.locator("#retry-input")).to_have_count(0)
            await expect(page.locator("#message")).to_have_value("")
        else:
            await expect(page.locator("#input-status")).to_contain_text("Rejected")
            await expect(page.locator("#message")).to_have_value("retained draft")
            await open_debug_tab(page, "Protocol")
            original = json.loads(await page.locator("#input-payload").inner_text())
            await page.get_by_role("button", name="Edit as new input", exact=True).click()
            await page.get_by_label("User message", exact=True).fill("edited message")
            await page.unroute("**/v1/sessions/*/messages")
            await page.locator("#send").click()
            await expect(page.locator("#input-status")).to_contain_text("Input accepted")
            updated = json.loads(await page.locator("#input-payload").inner_text())
            assert updated["payload"]["input_id"] != original["payload"]["input_id"]
            assert updated["payload"]["content"] == "edited message"


@pytest.mark.requirement("WEB-004", "WEB-005", "RUN-006")
@pytest.mark.diagram("clients/web/browse.sequence:write", "clients/web/browse.sequence:retry")
async def test_browser_requires_explicit_resume_at_each_turn_limit(
    make_runtime, serve, external_tool, browser_page
):
    """Given a capped Session, when browsing or refreshing, then require Resume for a new turn."""
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(ModelToolCall(tool_call_id="external", name="external", arguments={}),),
            )
        ]
    )
    runtime, _ = await make_runtime(
        provider,
        extensions=(external_tool,),
        config=SessionChoices(model=MOCK_MODEL, max_operations_per_run=1),
    )
    await runtime.submit_message(session_id="saved", content="Work")
    await runtime.run(session_id="saved")
    before = await runtime.restore(session_id="saved")
    page = browser_page
    writes = []
    page.on("request", lambda request: writes.append(request) if request.method == "POST" else None)
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await select_session(page, "saved")
        await expect(page.locator("#history")).to_contain_text("TurnLimitReachedEvent")
        await refresh(page)
        await expect(page.locator("#selected")).to_have_text("saved")
        assert writes == []
        assert (await runtime.restore(session_id="saved")).history == before.history
        await page.get_by_role("button", name="Resume", exact=True).click()
        await expect(page.locator("#input-status")).to_contain_text("Input accepted")
        assert len(await wait_for_event(runtime, "saved", "TurnLimitReachedEvent", 2)) == 2
        after = await runtime.restore(session_id="saved")
        await refresh(page)
        await expect(page.locator("#selected")).to_have_text("saved")
        assert len(writes) == 1 and writes[0].url.endswith("/continuations")
        assert (await runtime.restore(session_id="saved")).history == after.history
        assert len(provider.requests) == 1


@pytest.mark.parametrize(
    ("operation", "move"),
    [
        ("create", "session"),
        ("send", "session"),
        ("resume", "session"),
        ("send", "disconnect"),
        ("create", "disconnect"),
    ],
)
@pytest.mark.parametrize("reply", ["success", "failure"])
@pytest.mark.requirement("WEB-003", "WEB-004", "WEB-005")
@pytest.mark.diagram("clients/web/browse.sequence:write", "clients/web/browse.sequence:retry")
async def test_late_write_results_cannot_change_new_target_or_connection(
    make_runtime, serve, browser_page, operation, move, reply
):
    """Given an in-flight write, when switching targets or authority, then isolate late results."""
    provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content="done")],
        models=(MODEL,),
        provider_id=MODEL.provider_id,
        provider_type=MODEL.provider_type,
    )
    runtime, store = await make_runtime(provider)
    await runtime.create_session(session_id="original")
    if operation == "resume":
        await _pause_at_turn_limit(store, "original")
    await runtime.create_session(session_id="new-target")
    page = browser_page
    entered, release, completed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    requests = []

    async def delayed(route):
        if route.request.method != "POST":
            await route.continue_()
            return
        requests.append((route.request.url, route.request.post_data_json))
        response = await route.fetch()
        entered.set()
        await release.wait()
        if reply == "success":
            await route.fulfill(response=response)
        else:
            await route.fulfill(
                status=401,
                headers=cors_headers(),
                json={"error": {"code": "unauthorized", "message": "Old authority rejected"}},
            )
        completed.set()

    await page.route(_write_pattern(operation), delayed)
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await select_session(page, "original")
        if operation == "create":
            await fill_creation(page, "created-late")
        elif operation == "send":
            await page.get_by_label("User message", exact=True).fill("original payload")
        try:
            await page.locator(f"#{'send' if operation == 'create' else operation}").click(
                click_count=2
            )
            await asyncio.wait_for(entered.wait(), 5)
            if move == "disconnect":
                await disconnect(page)
                await page.get_by_label("Service token", exact=True).fill(TOKEN)
                await page.get_by_role("button", name="Connect", exact=True).click()
                await expect(page.get_by_role("status")).to_have_attribute(
                    "data-state", re.compile(r"^(ready|empty)$")
                )
            await select_session(page, "new-target")
            await expect(page.locator("#selected")).to_have_text("new-target")
            await page.get_by_label("User message", exact=True).fill("new target draft")
            assert len(requests) == 1
        finally:
            release.set()
        await asyncio.wait_for(completed.wait(), 5)
        await page.evaluate(
            "() => new Promise(resolve => requestAnimationFrame("
            "() => requestAnimationFrame(resolve)))"
        )
        await expect(page.locator("#selected")).to_have_text("new-target")
        await expect(page.locator("#input-status")).to_be_empty()
        await expect(page.locator("#message")).to_have_value("new target draft")
        await expect(page.locator("#connect")).to_have_count(0)
        await expect(page.get_by_role("status")).to_have_attribute("data-state", "ready")
        assert len(requests) == 1
        assert "/v1/sessions" in requests[0][0]
        if operation == "send":
            assert requests[0][1]["content"] == "original payload"
        if move == "disconnect":
            if operation == "send":
                await select_session(page, "original")
            await expect(
                page.locator("#input-status" if operation == "send" else "#create-status")
            ).to_contain_text("Result unknown")


@pytest.mark.parametrize("response", ["server-error", "malformed", "wrong-identity", "timeout"])
@pytest.mark.requirement("WEB-005")
@pytest.mark.diagram("clients/web/browse.sequence:retry")
async def test_ambiguous_write_response_is_unknown_and_editing_is_an_explicit_new_input(
    make_runtime, serve, browser_page, response
):
    """Given ambiguous outcomes, when editing instead of retrying, then warn about duplication."""
    runtime, _ = await make_runtime(MockModelProvider([]))
    await runtime.create_session(session_id="saved")
    page = browser_page
    released = asyncio.Event()

    async def ambiguous(route):
        if route.request.method == "OPTIONS":
            await route.continue_()
            return
        if response == "timeout":
            await released.wait()
            await route.fulfill(headers=cors_headers(), json={})
        elif response == "server-error":
            await route.fulfill(
                status=500,
                headers=cors_headers(),
                json={"error": {"code": "internal_error", "message": "Write failed"}},
            )
        elif response == "malformed":
            await route.fulfill(content_type="application/json", headers=cors_headers(), body="{")
        else:
            await route.fulfill(
                headers=cors_headers(),
                json={"session_id": "elsewhere", "event_id": "wrong", "created": True},
            )

    await page.route("**/v1/sessions/*/messages", ambiguous)
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await select_session(page, "saved")
        await page.get_by_label("User message", exact=True).fill("retained")
        await page.locator("#send").click()
        try:
            await expect(page.locator("#input-status")).to_contain_text(
                "Result unknown", timeout=25000
            )
        finally:
            released.set()
        await expect(page.locator("#message")).to_have_value("retained")
        await expect(page.locator("#retry-input")).to_be_visible()
        await screenshot(page, f"web-unknown-{response}.png")
        page.once("dialog", lambda dialog: dialog.dismiss())
        await page.locator("#edit-input").click()
        await expect(page.locator("#input-status")).to_contain_text("Result unknown")
        page.once("dialog", lambda dialog: dialog.accept())
        await page.locator("#edit-input").click()
        await expect(page.locator("#message")).to_be_enabled()
        await expect(page.locator("#new-input-warning")).to_be_visible()
        await expect(page.locator("#message")).to_have_value("retained")


@pytest.mark.requirement("WEB-003", "WEB-004")
@pytest.mark.diagram("clients/web/browse.sequence:write", "clients/web/browse.sequence:isolation")
async def test_model_discovery_survives_session_selection_but_not_runtime_switch(
    make_runtime, make_store, serve, browser_page
):
    """Given delayed models, when changing selection, then scope the reply to its Runtime."""
    runtime, _ = await make_runtime(
        MockModelProvider(
            [], models=(MODEL,), provider_id=MODEL.provider_id, provider_type=MODEL.provider_type
        )
    )
    other, _ = await make_runtime(MockModelProvider([]), store=make_store("other"))
    await runtime.create_session(session_id="saved")
    page = browser_page
    entered, release, completed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def delayed(route):
        if route.request.method == "OPTIONS":
            await route.continue_()
            return
        response = await route.fetch()
        entered.set()
        await release.wait()
        await route.fulfill(response=response)
        completed.set()

    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        other_url = await serve(other, allowed_origins=(address,))
        await page.route(f"{url}/v1/models", delayed)
        await choose_runtime(page, address, url)
        try:
            await asyncio.wait_for(entered.wait(), 5)
            await select_session(page, "saved")
            await expect(page.locator("#selected")).to_have_text("saved")
        finally:
            release.set()
        await asyncio.wait_for(completed.wait(), 5)
        await open_new_session(page)
        await expect(page.locator("#model")).to_be_enabled()
        await select_model(page, MODEL_LABEL)
        entered.clear()
        release.clear()
        completed.clear()
        await refresh(page)
        try:
            await asyncio.wait_for(entered.wait(), 5)
            await disconnect(page)
            await page.get_by_label("Service URL", exact=True).fill(other_url)
            await page.get_by_label("Service token", exact=True).fill(TOKEN)
            await page.get_by_role("button", name="Connect", exact=True).click()
            await open_new_session(page)
            await expect(page.locator("#model-status")).to_contain_text("No models")
        finally:
            release.set()
        await asyncio.wait_for(completed.wait(), 5)
        await expect(page.locator("#model-status")).to_contain_text("No models")
        await expect(page.locator("#model")).to_be_disabled()
        await expect(page.locator("#send")).to_be_disabled()


@pytest.mark.requirement("WEB-004", "WEB-005")
@pytest.mark.diagram("clients/web/browse.sequence:write", "clients/web/browse.sequence:retry")
async def test_creation_uses_service_value_validation_and_preserves_rejected_fields(
    make_runtime, serve, browser_page
):
    """Given invalid creation values, when submitting, then reject without losing the form."""
    runtime, _ = await make_runtime(
        MockModelProvider(
            [
                ModelResponse(session_id="template", call_id="template", content="ok 1"),
                ModelResponse(session_id="template", call_id="template", content="ok 2"),
            ],
            models=(MODEL,),
            provider_id=MODEL.provider_id,
            provider_type=MODEL.provider_type,
        )
    )
    page = browser_page
    writes = []
    reject_once = True

    async def reject_first_create(route):
        nonlocal reject_once
        if route.request.method != "POST":
            await route.continue_()
            return
        writes.append(route.request)
        if reject_once:
            reject_once = False
            await route.fulfill(
                status=400,
                headers=cors_headers(),
                json={"error": {"code": "invalid_request", "message": "Invalid model parameter"}},
            )
            return
        await route.continue_()

    await page.route("**/v1/sessions", reject_first_create)
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await fill_creation(page, "Keep my prompt")
        await page.locator("#send").click()
        await expect(page.locator("#create-status")).to_contain_text("invalid_request")
        await expect(page.locator("#message")).to_have_value("Keep my prompt")
        await page.get_by_role("button", name="Edit creation", exact=True).click()
        await page.locator("#send").click()
        await expect(page.locator("#input-panel")).to_have_attribute("data-mode", "conversation")
        assert len(writes) == 2

        async def fail_sessions(route):
            if route.request.method != "GET":
                await route.continue_()
                return
            await route.fulfill(
                status=500,
                headers=cors_headers(),
                json={"error": {"code": "internal_error", "message": "Read failed"}},
            )

        await page.route("**/v1/sessions", fail_sessions)
        await fill_creation(page, "Create while list fails")
        await page.locator("#send").click()
        await expect(page.get_by_role("status")).to_contain_text("Read failed")
        await expect(page.locator("#create-status")).to_have_text("Session created.")
        created_item = page.locator('[data-session-item][aria-current="true"]')
        await expect(created_item).to_be_visible()
        created_id = await created_item.get_attribute("data-session-item")
        assert created_id
        assert (await runtime.restore(session_id=created_id)).config.model.name == MODEL.name


@pytest.mark.parametrize("operation", ["send", "resume"])
@pytest.mark.parametrize("reconnect", [False, True])
@pytest.mark.parametrize("rejection", [401, 400])
@pytest.mark.requirement("WEB-005")
@pytest.mark.diagram("clients/web/browse.sequence:retry")
async def test_rejected_retry_cannot_clear_original_admission_uncertainty(
    make_runtime, serve, browser_page, operation, reconnect, rejection
):
    """Given a lost admission reply, when retry is rejected, then retain uncertainty."""
    runtime, store = await make_runtime(
        MockModelProvider(
            [ModelResponse(session_id="template", call_id="template", content="done")]
        )
    )
    await runtime.create_session(session_id="saved")
    if operation == "resume":
        await _pause_at_turn_limit(store, "saved")
    page = browser_page
    requests, dialogs = [], []

    async def replies(route):
        if route.request.method != "POST":
            await route.continue_()
            return
        requests.append(route.request.post_data_json)
        if len(requests) == 1:
            await route.fetch()
            await route.abort("connectionreset")
        elif len(requests) == 2:
            await route.fulfill(
                status=rejection,
                headers=cors_headers(),
                json={
                    "error": {
                        "code": "unauthorized" if rejection == 401 else "invalid_request",
                        "message": "Retry rejected before admission",
                    }
                },
            )
        else:
            await route.fulfill(response=await route.fetch())

    async def dismiss(dialog):
        dialogs.append(dialog.message)
        await dialog.dismiss()

    await page.route(_write_pattern(operation), replies)
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await select_session(page, "saved")
        await page.get_by_label("User message", exact=True).fill("preserved draft")
        await page.locator(f"#{operation}").click()
        await expect(page.locator("#input-status")).to_contain_text("Result unknown")
        await page.locator("#retry-input").click()
        await expect(page.locator("#input-status")).to_contain_text(
            "Retry rejected before admission"
        )
        await expect(page.locator("#input-status")).to_contain_text("Result unknown")
        await expect(page.locator("#input-status")).to_have_attribute("data-state", "unknown")
        assert requests[0] == requests[1]
        if reconnect:
            await disconnect(page)
            await page.get_by_label("Service token", exact=True).fill(TOKEN)
            await page.get_by_role("button", name="Connect", exact=True).click()
            await expect(page.get_by_role("status")).to_have_attribute(
                "data-state", re.compile(r"^(ready|empty)$")
            )
            await select_session(page, "saved")
            await expect(page.locator("#input-status")).to_contain_text("Result unknown")
        page.once("dialog", dismiss)
        await page.locator("#edit-input").click()
        assert len(dialogs) == 1 and "may already be accepted" in dialogs[0]
        await expect(page.locator("#message")).to_be_disabled()
        await expect(page.locator("#message")).to_have_value("preserved draft")
        await expect(page.locator("#input-status")).to_contain_text("Result unknown")
        await screenshot(page, f"r1-{operation}-{rejection}-reconnect-{reconnect}.png")
        if rejection == 400:
            await page.locator("#retry-input").click()
            await expect(page.locator("#input-status")).to_contain_text("already admitted")
            await expect(page.locator("#input-status")).to_have_attribute("data-state", "accepted")
            assert requests == [requests[0]] * 3
        else:
            page.once("dialog", lambda dialog: dialog.accept())
            await page.locator("#edit-input").click()
            await expect(page.locator("#message")).to_be_enabled()
            await expect(page.locator("#new-input-warning")).to_be_visible()
            assert len(requests) == 2
        name = "UserInputEvent" if operation == "send" else "ResumeRequestedEvent"
        events = await wait_for_event(runtime, "saved", name)
        assert len(events) == 1 and events[0].event_id == requests[0]["input_id"]


@pytest.mark.parametrize("operation", ["send", "create"])
@pytest.mark.requirement("WEB-003", "WEB-004", "WEB-005")
@pytest.mark.diagram("clients/web/browse.sequence:write", "clients/web/browse.sequence:isolation")
async def test_write_success_during_directory_refresh_restores_all_selectors(
    make_runtime, serve, browser_page, operation
):
    """Given directory refresh, when a write succeeds first, then restore both selectors."""
    runtime, _ = await make_runtime(
        MockModelProvider(
            [ModelResponse(session_id="template", call_id="template", content="done")],
            models=(MODEL,),
            provider_id=MODEL.provider_id,
            provider_type=MODEL.provider_type,
        )
    )
    await runtime.create_session(session_id="saved")
    await runtime.create_session(session_id="other")
    page = browser_page
    entered_write, release_write = asyncio.Event(), asyncio.Event()
    entered_directory, release_directory = asyncio.Event(), asyncio.Event()

    async def hold_write(route):
        if route.request.method != "POST":
            await route.continue_()
            return
        response = await route.fetch()
        entered_write.set()
        await release_write.wait()
        await route.fulfill(response=response)

    async def hold_directory(route):
        if route.request.method != "GET":
            await route.fallback()
            return
        entered_directory.set()
        await release_directory.wait()
        await route.fulfill(response=await route.fetch())

    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await select_session(page, "saved")
        await expect(page.locator("#selected")).to_have_text("saved")
        await page.route(_write_pattern(operation), hold_write)
        await page.route("**/v1/sessions", hold_directory)
        if operation == "send":
            await page.get_by_label("User message", exact=True).fill("send during refresh")
        else:
            await fill_creation(page, "created-during-refresh")
        try:
            await page.locator("#send").click()
            await asyncio.wait_for(entered_write.wait(), 5)
            await refresh(page)
            await asyncio.wait_for(entered_directory.wait(), 5)
            release_write.set()
            await expect(
                page.locator("#input-status" if operation == "send" else "#create-status")
            ).to_contain_text("Input accepted" if operation == "send" else "Session created.")
        finally:
            release_write.set()
            release_directory.set()
        selected = (
            "saved"
            if operation == "send"
            else (await page.locator("#selected").get_attribute("data-session-id") or "").strip()
        )
        await expect(page.locator("#selected")).to_have_attribute("data-session-id", selected)
        await expect(page.locator("#status")).to_have_attribute("data-state", "ready")
        await screenshot(page, f"r2-refresh-race-{operation}.png")
        await select_session(page, "other")
        await expect(page.locator("#selected")).to_have_text("other")
        await select_session(page, selected)
        await expect(page.locator("#selected")).to_have_attribute("data-session-id", selected)


@pytest.mark.requirement("WEB-006", "WEB-005")
@pytest.mark.diagram("clients/web/browse.sequence:observe")
async def test_live_send_result_updates_without_history_polling_or_losing_draft(
    make_runtime, serve, browser_page, monkeypatch
):
    """Given an admitted input, when its result arrives later, then stream it without polling."""
    provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content="live answer")]
    )
    release = asyncio.Event()
    complete = provider.complete

    async def delayed(*args, **kwargs):
        await release.wait()
        return await complete(*args, **kwargs)

    monkeypatch.setattr(provider, "complete", delayed)
    runtime, store = await make_runtime(provider)
    await runtime.create_session(session_id="会话/a%2Fb?#")
    page = browser_page
    reads, writes = [], []
    page.on(
        "request",
        lambda r: (
            reads.append(r.url)
            if r.method == "GET" and r.url.endswith("/history")
            else writes.append(r)
            if r.method == "POST"
            else None
        ),
    )
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await select_session(page, "会话/a%2Fb?#")
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        await page.locator("#message").fill("start")
        try:
            await page.locator("#send").click()
            await expect(page.locator("#input-status")).to_contain_text("Input accepted")
            await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
            await expect(page.locator("#history")).to_contain_text("CallStartedEvent")
            await page.locator("#message").fill("next unsent draft")
            history_reads = len(reads)
        finally:
            release.set()
        await expect(page.locator("#history")).to_contain_text("live answer")
        snapshot = await store.read_snapshot(session_id="会话/a%2Fb?#")
        await expect(page.locator("#history li")).to_have_count(len(snapshot.history))
        await expect(page.locator("#snapshot")).to_contain_text(
            f'"version": {len(snapshot.history)}'
        )
        await expect(page.locator("#message")).to_have_value("next unsent draft")
        await expect(page.locator("#input-status")).to_contain_text("not execution completion")
        assert len(reads) == history_reads and len(writes) == 1
        assert len(provider.requests) == 1
        await screenshot(page, "web-live-result.png")
        await page.set_viewport_size({"width": 390, "height": 844})
        assert await page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        await screenshot(page, "web-live-mobile.png")


@pytest.mark.parametrize("ordering", ["history-behind-live", "history-ahead-live", "overlap"])
@pytest.mark.requirement("WEB-006")
@pytest.mark.diagram("clients/web/browse.sequence:observe")
async def test_checkpoint_first_catchup_merges_all_snapshot_live_orderings(
    make_runtime, serve, browser_page, ordering
):
    """Given concurrent commits, when history and live delivery overlap, then merge without gaps."""
    runtime, store = await make_runtime(
        MockModelProvider(
            [ModelResponse(session_id="template", call_id="template", content="racing answer")]
        )
    )
    await runtime.create_session(session_id="saved")
    page = browser_page
    checkpoint, received, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    held, clients = [], []
    live_count = 0

    def intercept(ws):
        clients.append(ws)
        source = ws.connect_to_server()

        def on_frame(message):
            nonlocal live_count
            frame = json.loads(message)
            if frame["type"] == "checkpoint" and not checkpoint.is_set():
                checkpoint.set()
            elif frame["type"] == "event":
                live_count += 1
                received.set()
            if (
                checkpoint.is_set()
                and ordering == "history-ahead-live"
                and (frame["type"] == "event" or frame.get("cursor", 0) > 0)
            ):
                held.append(message)
            else:
                ws.send(message)

        source.on_message(on_frame)

    await page.route_web_socket("**/v1/sessions/*/events", intercept)

    async def catchup(route):
        if route.request.method == "OPTIONS":
            await route.continue_()
            return
        assert checkpoint.is_set(), "History GET must follow stream readiness"
        response = await route.fetch() if ordering == "history-behind-live" else None
        await runtime.submit_message(session_id="saved", content="during catch-up")
        await wait_for_event(runtime, "saved", "ModelResultEvent")
        snapshot = await store.read_snapshot(session_id="saved")
        async with asyncio.timeout(5):
            while live_count != len(snapshot.history) - 1:
                await asyncio.sleep(0.01)
        received.set()
        await release.wait()
        await route.fulfill(response=response or await route.fetch())

    await page.route("**/v1/sessions/*/history", catchup)
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await select_session(page, "saved")
        try:
            await asyncio.wait_for(received.wait(), 5)
        finally:
            release.set()
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        snapshot = await store.read_snapshot(session_id="saved")
        await expect(page.locator("#history li")).to_have_count(len(snapshot.history))
        for frame in held:
            clients[0].send(frame)
        await expect(page.locator("#history li")).to_have_count(len(snapshot.history))
        await expect(page.locator("#history")).to_contain_text("racing answer")
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        positions = await page.locator("#history summary").all_text_contents()
        assert all(value.startswith(f"#{index} · ") for index, value in enumerate(positions))


@pytest.mark.requirement("WEB-006", "WEB-005")
@pytest.mark.diagram("clients/web/browse.sequence:observe")
async def test_disconnect_reconnect_catches_offline_facts_without_input_replay(
    make_runtime, serve, browser_page
):
    """Given an outage, when reconnecting, then catch up facts without replaying inputs."""
    provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content="offline answer")]
    )
    runtime, store = await make_runtime(provider)
    await runtime.create_session(session_id="saved")
    page = browser_page
    sockets, writes = [], []
    allow = True

    async def intercept(ws):
        sockets.append(ws)
        if allow:
            ws.connect_to_server()
        else:
            await ws.close(code=1012, reason="test offline")

    await page.route_web_socket("**/v1/sessions/*/events", intercept)
    page.on("request", lambda r: writes.append(r) if r.method == "POST" else None)
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await select_session(page, "saved")
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        await page.locator("#message").fill("unsent draft")
        allow = False
        await sockets[0].close(code=1012, reason="test disconnect")
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "reconnecting")
        await runtime.submit_message(session_id="saved", content="offline input")
        await wait_for_event(runtime, "saved", "ModelResultEvent")
        allow = True
        await expect(page.locator("#history")).to_contain_text("offline answer", timeout=10000)
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        await expect(page.locator("#message")).to_have_value("unsent draft")
        snapshot = await store.read_snapshot(session_id="saved")
        await expect(page.locator("#history li")).to_have_count(len(snapshot.history))
        assert writes == [] and len(provider.requests) == 1 and len(sockets) >= 2
        await screenshot(page, "web-reconnected.png")
        await open_debug_tab(page, "Protocol")
        await page.locator("#stop-stream").click()
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "stopped")
        count = len(sockets)
        await page.wait_for_timeout(700)
        assert len(sockets) == count
        await page.locator("#reconnect").click()
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        await disconnect(page)
        count = len(sockets)
        await page.wait_for_timeout(700)
        assert len(sockets) == count
        await expect(page.locator("#reconnect")).to_be_disabled()


@pytest.mark.parametrize(
    "case",
    [
        "event-first",
        "invalid-json",
        "unknown",
        "negative",
        "fractional",
        "bool-cursor",
        "jump",
        "duplicate-event",
        "checkpoint-jump",
        "checkpoint-repeat",
        "bad-item",
        "extra-field",
        "unauthorized",
        "conflict",
        "behind",
        "empty",
        "overflow",
    ],
)
@pytest.mark.requirement("WEB-006")
@pytest.mark.diagram("clients/web/browse.sequence:observe")
async def test_invalid_stream_or_stale_catchup_is_explicit_and_never_retried(
    make_runtime, serve, browser_page, case
):
    """Given invalid stream evidence, when observing, then stop with an explicit error."""
    runtime, _ = await make_runtime(MockModelProvider([]))
    await runtime.create_session(session_id="saved")
    page = browser_page
    connections = []
    item = {
        "index": 1,
        "recorded_at": "2030-01-01T00:00:00Z",
        "event": {"version": 42, "record": {"type": "FutureEvent", "fields": {"text": UNSAFE}}},
    }

    def intercept(ws):
        connections.append(ws)

        def authenticated(message):
            assert json.loads(message) == {"type": "authenticate", "token": TOKEN}
            frames = {
                "event-first": [{"type": "event", "item": item}],
                "invalid-json": ["{"],
                "unknown": [{"type": "future"}],
                "negative": [{"type": "checkpoint", "cursor": -2}],
                "fractional": [{"type": "checkpoint", "cursor": 0.5}],
                "bool-cursor": [{"type": "checkpoint", "cursor": True}],
                "behind": [{"type": "checkpoint", "cursor": 2}],
                "extra-field": [{"type": "checkpoint", "cursor": 0, "extra": 1}],
                "unauthorized": [
                    {
                        "type": "error",
                        "error": {
                            "code": "unauthorized",
                            "message": "Test token rejected",
                        },
                    }
                ],
            }.get(case, [{"type": "checkpoint", "cursor": 0}])
            frames += {
                "jump": [{"type": "event", "item": {**item, "index": 2}}],
                "duplicate-event": [{"type": "event", "item": item}] * 2,
                "checkpoint-jump": [{"type": "checkpoint", "cursor": 2}],
                "checkpoint-repeat": [{"type": "checkpoint", "cursor": 0}],
                "bad-item": [{"type": "event", "item": {"index": 1}}],
            }.get(case, [])
            if case == "overflow":
                frames += [
                    {
                        "type": "event",
                        "item": {
                            **item,
                            "index": index,
                            "event": {"payload": "x" * 300000},
                        },
                    }
                    for index in range(1, 31)
                ]
            for frame in frames:
                ws.send(frame if isinstance(frame, str) else json.dumps(frame))

        ws.on_message(authenticated)

    await page.route_web_socket("**/v1/sessions/*/events", intercept)
    if case == "empty":

        async def stale(route):
            if route.request.method == "OPTIONS":
                await route.continue_()
                return
            await route.fulfill(headers=cors_headers(), json=[])

        await page.route("**/v1/sessions/*/history", stale)
    if case == "conflict":

        async def conflicting(route):
            if route.request.method == "OPTIONS":
                await route.continue_()
                return
            response = await route.fetch()
            events = await response.json()
            await route.fulfill(
                headers=cors_headers(), json=[*events, {**item, "event": {"different": True}}]
            )

        await page.route("**/v1/sessions/*/history", conflicting)
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await select_session(page, "saved")
        if case == "conflict":
            await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
            connections[0].send(json.dumps({"type": "event", "item": item}))
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "error")
        await expect(page.locator("#status")).to_have_attribute(
            "data-state", "unauthorized" if case == "unauthorized" else "invalid-response"
        )
        await page.wait_for_timeout(650)
        assert len(connections) == 1
        assert await page.evaluate("window.historyExecuted") is None
        if case == "unauthorized":
            await expect(page.locator("#token")).to_be_enabled()
        await screenshot(page, f"web-stream-error-{case}.png")


@pytest.mark.requirement("WEB-006")
@pytest.mark.diagram("clients/web/browse.sequence:observe")
async def test_empty_checkpoint_unknown_facts_and_coalesced_resource_refresh(
    make_runtime, serve, browser_page
):
    """Given an empty tail, when unknown facts arrive, then retain JSON and coalesce reads."""
    runtime, _ = await make_runtime(MockModelProvider([]))
    await runtime.create_session(session_id="saved")
    page = browser_page
    connections, resource_reads = [], []
    entered, release = asyncio.Event(), asyncio.Event()

    def intercept(ws):
        connections.append(ws)
        ws.on_message(lambda _: ws.send(json.dumps({"type": "checkpoint", "cursor": -1})))

    async def resource_read(route):
        if route.request.method == "OPTIONS":
            await route.continue_()
            return
        resource_reads.append(route.request.url)
        response = await route.fetch()
        if len(resource_reads) == 2:
            entered.set()
            await release.wait()
        await route.fulfill(response=response)

    async def empty_history(route):
        if route.request.method == "OPTIONS":
            await route.continue_()
            return
        await route.fulfill(headers=cors_headers(), json=[])

    await page.route_web_socket("**/v1/sessions/*/events", intercept)
    await page.route("**/v1/sessions/*/history", empty_history)
    await page.route("**/v1/sessions/saved", resource_read)

    def emit(index):
        connections[0].send(
            json.dumps(
                {
                    "type": "event",
                    "item": {
                        "index": index,
                        "recorded_at": "future-time",
                        "event": {"version": 999, "unknown": UNSAFE},
                    },
                }
            )
        )
        connections[0].send(json.dumps({"type": "checkpoint", "cursor": index}))

    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await select_session(page, "saved")
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        await expect(page.locator("#history li")).to_have_count(0)
        emit(0)
        try:
            await asyncio.wait_for(entered.wait(), 5)
            for index in range(1, 5):
                emit(index)
            await expect(page.locator("#history li")).to_have_count(5)
            await page.wait_for_timeout(300)
            assert len(resource_reads) == 2
        finally:
            release.set()
        async with asyncio.timeout(5):
            while len(resource_reads) != 3:
                await asyncio.sleep(0.01)
        await open_debug_tab(page, "Events")
        await page.locator("#history summary").first.click()
        emit(5)
        await expect(page.locator("#history li")).to_have_count(6)
        await expect(page.locator("#history pre").first).to_be_visible()
        assert json.loads(await page.locator("#history pre").first.inner_text())["event"] == {
            "version": 999,
            "unknown": UNSAFE,
        }
        assert await page.evaluate("window.historyExecuted") is None
        assert await page.locator("#history img, #history script").count() == 0


@pytest.mark.requirement("WEB-006")
@pytest.mark.diagram("clients/web/browse.sequence:observe")
async def test_reconnect_budget_is_finite_and_manual_stop_cancels_scheduled_retry(
    make_runtime, serve, browser_page
):
    """Given a persistent outage, when retries exhaust or stop is chosen, then stop reconnecting."""
    runtime, _ = await make_runtime(MockModelProvider([]))
    await runtime.create_session(session_id="saved")
    page = browser_page
    connections = []

    async def close(ws):
        connections.append(ws)
        await ws.close(code=1012, reason="test outage")

    await page.route_web_socket("**/v1/sessions/*/events", close)
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await select_session(page, "saved")
        await expect(page.locator("#stream-status")).to_have_attribute(
            "data-state", "error", timeout=25000
        )
        assert len(connections) == 6
        await open_debug_tab(page, "Protocol")
        await page.locator("#reconnect").click()
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "reconnecting")
        await page.locator("#stop-stream").click()
        count = len(connections)
        await page.wait_for_timeout(700)
        assert len(connections) == count
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "stopped")


@pytest.mark.parametrize("kind", ["initial", "batch"])
@pytest.mark.requirement("WEB-006")
@pytest.mark.diagram("clients/web/browse.sequence:observe")
async def test_checkpoint_waits_are_bounded(make_runtime, serve, browser_page, kind):
    """Given a silent peer, when a required checkpoint is missing, then report a bounded failure."""
    runtime, _ = await make_runtime(MockModelProvider([]))
    await runtime.create_session(session_id="saved")
    page = browser_page
    connections = []

    def intercept(ws):
        connections.append(ws)
        if kind == "batch":
            ws.on_message(lambda _: ws.send(json.dumps({"type": "checkpoint", "cursor": 0})))

    await page.route_web_socket("**/v1/sessions/*/events", intercept)
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await select_session(page, "saved")
        if kind == "batch":
            await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
            connections[0].send(
                json.dumps(
                    {
                        "type": "event",
                        "item": {
                            "index": 1,
                            "recorded_at": "now",
                            "event": {},
                        },
                    }
                )
            )
        await expect(page.locator("#stream-status")).to_contain_text(
            "checkpoint timed out", timeout=12000
        )
        assert len(connections) == 1
        await disconnect(page)


@pytest.mark.parametrize("action", ["selection", "refresh", "disconnect", "pagehide", "stop"])
@pytest.mark.requirement("WEB-003", "WEB-006")
@pytest.mark.diagram("clients/web/browse.sequence:observe", "clients/web/browse.sequence:isolation")
async def test_delayed_catchup_and_stream_are_retired_together(
    make_runtime, serve, browser_page, action
):
    """Given delayed catch-up, when its view retires, then no old response or socket revives it."""
    runtime, _ = await make_runtime(MockModelProvider([]))
    await runtime.create_session(session_id="slow")
    await runtime.create_session(session_id="fast")
    page = browser_page
    sockets, closed = [], []
    entered, release, completed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    def intercept(ws):
        sockets.append(ws)
        ws.connect_to_server()
        ws.on_close(lambda code, reason: closed.append(ws))

    async def hold_history(route):
        if route.request.method == "OPTIONS":
            await route.continue_()
            return
        response = await route.fetch()
        if not entered.is_set():
            entered.set()
            await release.wait()
        try:
            await route.fulfill(response=response)
        finally:
            completed.set()

    await page.route_web_socket("**/v1/sessions/*/events", intercept)
    await page.route("**/v1/sessions/slow/history", hold_history)
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await select_session(page, "slow")
        try:
            await asyncio.wait_for(entered.wait(), 5)
            await page.locator("#message").fill("retained draft")
            if action == "selection":
                await select_session(page, "fast")
                await expect(page.locator("#selected")).to_have_text("fast")
            elif action == "refresh":
                await refresh(page)
                await expect(page.locator("#selected")).to_have_text("slow")
            elif action == "disconnect":
                await disconnect(page)
            elif action == "stop":
                await open_debug_tab(page, "Protocol")
                await page.locator("#stop-stream").click()
            else:
                await page.evaluate("dispatchEvent(new PageTransitionEvent('pagehide'))")
        finally:
            release.set()
        await asyncio.wait_for(completed.wait(), 5)
        await page.wait_for_timeout(300)
        assert sockets[0] in closed
        if action in {"selection", "refresh"}:
            await expect(page.locator("#selected")).to_have_text(
                "fast" if action == "selection" else "slow"
            )
            await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
            if action == "refresh":
                await expect(page.locator("#message")).to_have_value("retained draft")
        elif action == "stop":
            await expect(page.locator("#history")).to_be_empty()
            await expect(page.locator("#stream-status")).to_have_attribute("data-state", "stopped")
            await expect(page.locator("#empty")).to_contain_text("stopped before a snapshot")
            await expect(page.locator("#message")).to_have_value("retained draft")
            assert len(sockets) == 1
        else:
            await expect(page.locator("#history")).to_be_empty()
            await expect(page.locator("#stream-status")).to_have_attribute("data-state", "stopped")
            await expect(page.locator("#token")).to_be_enabled()
            assert len(sockets) == 1


@pytest.mark.parametrize("kind", ["cursor", "history"])
@pytest.mark.parametrize(
    "trigger", ["automatic", "reconnect", "refresh", "send", "resume", "stopped-send", "fallback"]
)
@pytest.mark.requirement("WEB-006")
@pytest.mark.diagram("clients/web/browse.sequence:observe")
async def test_reconnect_cannot_regress_or_replace_already_observed_facts(
    make_runtime, serve, browser_page, kind, trigger
):
    """Given observed facts, when any reread regresses, then fail instead of replace."""
    runtime, store = await make_runtime(
        MockModelProvider(
            [ModelResponse(session_id="template", call_id="template", content="admitted result")]
        )
    )
    await runtime.create_session(session_id="saved")
    if trigger == "resume":
        await _pause_at_turn_limit(store, "saved")
    page = browser_page
    connections = []

    async def intercept(ws):
        connections.append(ws)
        if trigger == "fallback" and len(connections) > 1:
            await ws.close(code=1012)
            return
        cursor = -1 if kind == "cursor" and len(connections) > 1 else 0
        ws.on_message(lambda _: ws.send(json.dumps({"type": "checkpoint", "cursor": cursor})))

    async def history_read(route):
        if route.request.method == "OPTIONS":
            await route.continue_()
            return
        response = await route.fetch()
        if tamper:
            events = await response.json()
            if kind == "history":
                events[0]["event"] = {"replaced": True}
            else:
                events = []
            await route.fulfill(headers=cors_headers(), json=events)
        else:
            await route.fulfill(response=response)

    tamper = False
    await page.route_web_socket("**/v1/sessions/*/events", intercept)
    await page.route("**/v1/sessions/*/history", history_read)
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await select_session(page, "saved")
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        tamper = True
        if trigger == "automatic":
            await connections[0].close(code=1012)
        elif trigger in {"reconnect", "refresh", "fallback"}:
            if trigger == "reconnect":
                await open_debug_tab(page, "Protocol")
                await page.locator("#reconnect").click()
            else:
                await refresh(page)
        else:
            if trigger == "stopped-send":
                await open_debug_tab(page, "Protocol")
                await page.locator("#stop-stream").click()
            await page.locator("#message").fill("an explicit input")
            await page.locator("#resume" if trigger == "resume" else "#send").click()
            await expect(page.locator("#input-status")).to_contain_text("Input accepted")
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "error")
        await expect(page.locator("#status")).to_have_attribute("data-state", "invalid-response")
        await expect(page.locator("#history")).not_to_contain_text('"replaced": true')
        if trigger == "automatic":
            await expect(page.locator("#history")).to_contain_text("SessionCreatedEvent")
        assert len(connections) == (1 if trigger == "stopped-send" else 2)


@pytest.mark.parametrize("operation", ["send", "resume"])
@pytest.mark.requirement("WEB-004", "WEB-005", "WEB-006")
@pytest.mark.diagram("clients/web/browse.sequence:observe", "clients/web/browse.sequence:write")
async def test_late_write_receipt_refreshes_catalog_without_restarting_stopped_observation(
    make_runtime, serve, browser_page, operation
):
    """Given a pending write, when observation stops, then its late receipt cannot restart it."""
    runtime, store = await make_runtime(
        MockModelProvider(
            [ModelResponse(session_id="template", call_id="template", content="accepted work")]
        )
    )
    await runtime.create_session(session_id="saved")
    if operation == "resume":
        await _pause_at_turn_limit(store, "saved")
    page = browser_page
    sockets, requests, writes = [], [], []
    entered, release = asyncio.Event(), asyncio.Event()

    def intercept(ws):
        sockets.append(ws)
        ws.connect_to_server()

    async def late_receipt(route):
        if route.request.method != "POST":
            await route.continue_()
            return
        writes.append(route.request.post_data_json)
        response = await route.fetch()
        entered.set()
        await release.wait()
        await route.fulfill(response=response)

    await page.route_web_socket("**/v1/sessions/*/events", intercept)
    await page.route(_write_pattern(operation), late_receipt)
    page.on("request", lambda r: requests.append(r.url))
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await select_session(page, "saved")
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        await open_debug_tab(page, "Protocol")
        await page.locator("#message").fill("retained until admission")
        try:
            await page.locator(f"#{operation}").click()
            await asyncio.wait_for(entered.wait(), 5)
            await page.locator("#stop-stream").click()
            await expect(page.locator("#stream-status")).to_have_attribute("data-state", "stopped")
            before = len(requests)
        finally:
            release.set()
        await expect(page.locator("#input-status")).to_contain_text("Input accepted")
        await expect(page.locator("#input-status")).to_contain_text(writes[0]["input_id"])
        await expect(page.locator("#status")).to_contain_text("snapshot loaded")
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "stopped")
        await expect(page.locator('[data-session-item="saved"]')).to_be_enabled()
        await expect(page.locator("#message")).to_have_value(
            "" if operation == "send" else "retained until admission"
        )
        for suffix in [
            "/v1/sessions",
            "/v1/models",
            "/v1/sessions/saved",
            "/v1/sessions/saved/history",
        ]:
            assert any(req_url.endswith(suffix) for req_url in requests[before:])
        await page.wait_for_timeout(650)
        assert len(sockets) == len(writes) == 1
        await page.locator("#reconnect").click()
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        await expect(page.locator("#input-status")).to_contain_text("Input accepted")
        assert len(sockets) == 2 and len(writes) == 1


@pytest.mark.requirement("WEB-003", "WEB-006")
@pytest.mark.diagram("clients/web/browse.sequence:observe", "clients/web/browse.sequence:isolation")
async def test_observation_intent_and_fact_baseline_are_scoped_to_selection_and_authority(
    make_runtime, serve, browser_page
):
    """Given retained observation state, when selection or authority changes, then isolate it."""
    runtime, _ = await make_runtime(MockModelProvider([]))
    for identity in ["saved", "other"]:
        await runtime.create_session(session_id=identity)
    page = browser_page
    replace = False

    async def history_read(route):
        if route.request.method == "OPTIONS":
            await route.continue_()
            return
        response = await route.fetch()
        if replace:
            events = await response.json()
            events[0]["event"] = {"new_authority_fact": True}
            await route.fulfill(headers=cors_headers(), json=events)
        else:
            await route.fulfill(response=response)

    await page.route("**/v1/sessions/*/history", history_read)
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await select_session(page, "saved")
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        await open_debug_tab(page, "Protocol")
        await page.locator("#stop-stream").click()
        await select_session(page, "other")
        await expect(page.locator("#selected")).to_have_text("other")
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        await disconnect(page)
        replace = True
        await page.locator("#token").fill(TOKEN)
        await page.locator("#connect").click()
        await expect(page.locator("#status")).to_have_attribute(
            "data-state", re.compile(r"^(ready|empty)$")
        )
        await select_session(page, "other")
        await expect(page.locator("#history")).to_contain_text('"new_authority_fact": true')
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")


@pytest.mark.requirement("WEB-003", "WEB-006")
@pytest.mark.diagram("clients/web/browse.sequence:observe")
async def test_manual_refresh_can_read_snapshot_when_stream_transport_is_unavailable(
    make_runtime, serve, browser_page
):
    """Given unavailable streaming, when refreshing, then read a labelled static snapshot."""
    runtime, _ = await make_runtime(MockModelProvider([]))
    await runtime.create_session(session_id="saved")
    page = browser_page
    connections, history_reads = [], []
    available = False

    async def intercept(ws):
        connections.append(ws)
        if available:
            ws.connect_to_server()
        else:
            await ws.close(code=1012)

    await page.route_web_socket("**/v1/sessions/*/events", intercept)
    page.on(
        "request",
        lambda r: (
            history_reads.append(r) if r.method == "GET" and r.url.endswith("/history") else None
        ),
    )
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await select_session(page, "saved")
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "reconnecting")
        await refresh(page)
        await expect(page.locator("#history")).to_contain_text("SessionCreatedEvent")
        await expect(page.locator("#status")).to_contain_text("without live coverage")
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "error")
        count = len(connections)
        await page.wait_for_timeout(700)
        assert len(connections) == count and len(history_reads) == 1
        available = True
        await open_debug_tab(page, "Protocol")
        await page.locator("#reconnect").click()
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        assert len(history_reads) == 2
