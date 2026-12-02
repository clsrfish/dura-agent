"""Inquiry answers through Chrome, the loopback transport and real durable builtin work."""

import asyncio
from dataclasses import dataclass
from urllib.parse import quote, urlsplit

import pytest
from aiohttp import ClientSession
from aiohttp.test_utils import TestServer
from playwright.async_api import expect

from duraagent.harness.domain import ModelToolCall
from duraagent.harness.extensions.api import BoundTool, Extension, ToolDefinition
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.runtime import ModelResponse
from duraagent.harness.testing import MockModelProvider
from duraagent.services.bootstrap import create_app as service_app
from tests._support.browser import (
    TOKEN,
    UNSAFE,
    choose_runtime,
    cors_headers,
    running_web,
    screenshot,
    wait_for_event,
)
from tests._support.browser import browser_page as browser_page

pytestmark = pytest.mark.contract


async def pending_inquiries(make_runtime, *, identity="saved", prompts=("Which?",)):
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=tuple(
                    ModelToolCall(
                        tool_call_id=f"question-{index}",
                        name="inquire",
                        arguments={"prompt": prompt},
                    )
                    for index, prompt in enumerate(prompts)
                ),
            ),
            ModelResponse(session_id="template", call_id="template", content="answered"),
        ]
    )
    runtime, store = await make_runtime(provider, extensions=(builtin(),))
    await runtime.submit_message(session_id=identity, content="Ask")
    await runtime.run(session_id=identity)
    state = await runtime.restore(session_id=identity)
    calls = [
        call.request.call_id
        for call in state.calls.values()
        if getattr(call.request, "name", "") == "inquire"
    ]
    assert len(calls) == len(prompts)
    return runtime, store, provider, calls


async def select(page, address, service_url, identity="saved", runtime="main"):
    await choose_runtime(page, address, service_url, runtime)
    await page.get_by_label("Saved Session", exact=True).select_option(label=identity)
    await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")


def inquiry(page, call_id):
    return page.locator(".inquiry").filter(
        has=page.get_by_role("heading", name=f"Inquiry Call: {call_id}", exact=True)
    )


@pytest.mark.parametrize(
    ("mode", "draft", "answer"),
    [
        ("text", UNSAFE, UNSAFE),
        ("text", "true", "true"),
        ("json", '{"value":[true,false,null,"true",3]}', {"value": [True, False, None, "true", 3]}),
        ("json", "false", False),
        ("json", "null", None),
    ],
)
@pytest.mark.requirement("WEB-007", "WEB-008")
@pytest.mark.diagram("clients/web/browse.sequence:answer")
async def test_inquiry_answers_exact_json_and_continues_conversation(
    make_runtime, serve, browser_page, mode, draft, answer
):
    """Given a started inquiry, when answered, then admit exactly one value and continue."""
    runtime, _, provider, calls = await pending_inquiries(
        make_runtime, identity="a/研究%", prompts=(UNSAFE,)
    )
    page = browser_page
    writes = []
    page.on("request", lambda request: writes.append(request) if request.method == "POST" else None)
    async with running_web() as address:
        url = await serve({"r/研究%": runtime}, allowed_origins=(address,))
        await select(page, address, url, "a/研究%", "r/研究%")
        row = inquiry(page, calls[0])
        await expect(row).to_contain_text(UNSAFE)
        await row.get_by_label("Answer mode", exact=True).select_option(mode)
        await row.get_by_label("Answer", exact=True).fill(draft)
        await screenshot(page, f"web-inquiry-{mode}-desktop.png")
        await page.set_viewport_size({"width": 390, "height": 844})
        assert await page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        await screenshot(page, f"web-inquiry-{mode}-mobile.png")
        await row.get_by_role("button", name="Submit answer", exact=True).click(click_count=2)
        await expect(row.locator(".answer-status")).to_contain_text("Answer accepted")
        await expect(row.locator(".answer-status")).to_contain_text(
            "not approval permission or execution completion"
        )
        await expect(row.get_by_label("Answer", exact=True)).to_be_hidden()
        await wait_for_event(runtime, "a/研究%", "ToolResultEvent")
        await expect(page.locator("#history")).to_contain_text("answered")
        assert len(writes) == 1
        expected_path = (
            f"/v1/runtimes/{quote('r/研究%', safe='')}"
            f"/sessions/{quote('a/研究%', safe='')}"
            f"/calls/{quote(calls[0], safe='')}/receipts"
        )
        assert urlsplit(writes[0].url).path == expected_path
        assert writes[0].post_data_json == {"outcome": "succeeded", "result": {"answer": answer}}
        reports = await wait_for_event(runtime, "a/研究%", "ToolReportedEvent")
        assert len(reports) == 1 and reports[0].report.result == {"answer": answer}
        assert len(provider.requests) == 2
        assert await page.evaluate("window.historyExecuted") is None
        assert await row.locator("img,script").count() == 0


@pytest.mark.parametrize("answer", [True, False, "true"])
@pytest.mark.parametrize("lost", [False, True])
@pytest.mark.requirement("WEB-007", "WEB-008")
@pytest.mark.diagram("clients/web/browse.sequence:answer")
async def test_approval_answers_only_derived_inquiry_after_runtime_service_restart(
    make_runtime, make_store, serve, browser_page, answer, lost
):
    """Given durable approval work, when answered after restart, then only true permits effects."""
    effects = []

    @dataclass(frozen=True)
    class NoArguments:
        pass

    async def harmless(arguments, context):
        effects.append(context.call_id)
        return "effect counted"

    extensions = (
        Extension(
            id="counter",
            version="1",
            tools=(
                BoundTool(
                    definition=ToolDefinition(name="count_effect"),
                    arguments_type=NoArguments,
                    handler=harmless,
                ),
            ),
        ),
        builtin(require_approval=("count_effect",)),
    )
    initial = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(tool_call_id="count", name="count_effect", arguments={}),
                ),
            )
        ]
    )
    runtime, _ = await make_runtime(initial, extensions=extensions)
    await runtime.submit_message(session_id="saved", content="Count once")
    await runtime.run(session_id="saved")
    state = await runtime.restore(session_id="saved")
    child = next(c for c in state.calls.values() if getattr(c.request, "name", "") == "inquire")
    parent = state.call(child.request.origin.call_id)
    assert effects == [] and parent.waiting and parent.start is None
    page = browser_page
    async with (
        running_web() as address,
        TestServer(
            service_app({"main": runtime}, token=TOKEN, allowed_origins=(address,))
        ) as old_service,
    ):
        await select(page, address, str(old_service.make_url("/")).rstrip("/"))
        await expect(inquiry(page, child.request.call_id)).to_contain_text(parent.request.call_id)
        await page.get_by_role("button", name="Disconnect", exact=True).click()
    resumed, _ = await make_runtime(
        MockModelProvider(
            [
                ModelResponse(
                    session_id="template",
                    call_id="template",
                    content="done",
                )
            ]
        ),
        extensions=extensions,
        store=make_store(),
    )
    writes = []

    async def receipt(route):
        if route.request.method == "OPTIONS":
            await route.continue_()
            return
        writes.append((route.request.url, route.request.post_data_json))
        response = await route.fetch()
        if lost and len(writes) == 1:
            await route.abort("connectionreset")
        else:
            await route.fulfill(response=response)

    await page.route("**/v1/runtimes/*/sessions/*/calls/*/receipts", receipt)
    async with running_web() as address:
        url = await serve({"main": resumed}, allowed_origins=(address,))
        await select(page, address, url)
        row = inquiry(page, child.request.call_id)
        await expect(row.get_by_label("Answer", exact=True)).to_be_visible()
        assert effects == []
        if isinstance(answer, bool):
            await row.get_by_role("button", name=f"Use boolean {str(answer).lower()}").click()
        else:
            await row.get_by_label("Answer", exact=True).fill(answer)
        kind = "boolean" if isinstance(answer, bool) else "text"
        await screenshot(page, f"web-approval-{kind}-{str(answer).lower()}.png")
        await row.get_by_role("button", name="Submit answer").click()
        if lost:
            await expect(row.locator(".answer-status")).to_have_attribute("data-state", "unknown")
            await expect(page.locator("#history")).to_contain_text('"done"')
            await row.get_by_role("button", name="Retry original answer").click()
        await expect(row.locator(".answer-status")).to_contain_text("Answer accepted")
        await expect(page.locator("#history")).to_contain_text('"done"')
        results = await wait_for_event(resumed, "saved", "ToolResultEvent", 2)
        result = next(item for item in results if item.call_id == parent.request.call_id)
        assert result.outcome == ("succeeded" if answer is True else "failed")
        assert effects == ([parent.request.call_id] if answer is True else [])
        reports = await wait_for_event(resumed, "saved", "ToolReportedEvent")
        assert len([item for item in reports if item.report.call_id == child.request.call_id]) == 1
        assert len(writes) == (2 if lost else 1)
        assert all(write == writes[0] for write in writes)
        assert urlsplit(writes[0][0]).path.endswith(
            f"/calls/{quote(child.request.call_id, safe='')}/receipts"
        )


@pytest.mark.parametrize("rejection", [400, 401, 409])
@pytest.mark.requirement("WEB-008")
@pytest.mark.diagram("clients/web/browse.sequence:answer")
async def test_lost_answer_retry_retains_unknown_across_later_rejection_and_disconnect(
    make_runtime, serve, browser_page, rejection
):
    """Given a lost receipt, when retry is rejected, then retain uncertainty and deduplication."""
    runtime, _, provider, calls = await pending_inquiries(make_runtime)
    page = browser_page
    writes = []

    async def replies(route):
        if route.request.method == "OPTIONS":
            await route.continue_()
            return
        writes.append((route.request.url, route.request.post_data_json))
        if len(writes) == 1:
            await route.fetch()
            await route.abort("connectionreset")
        elif len(writes) == 2:
            await route.fulfill(
                status=rejection,
                headers=cors_headers(),
                json={
                    "error": {"code": "invalid_request", "message": "latest attempt refused"},
                },
            )
        else:
            await route.fulfill(response=await route.fetch())

    await page.route("**/v1/runtimes/*/sessions/*/calls/*/receipts", replies)
    async with running_web() as address:
        url = await serve({"main": runtime}, allowed_origins=(address,))
        await select(page, address, url)
        row = inquiry(page, calls[0])
        await row.get_by_label("Answer", exact=True).fill("original")
        await row.get_by_role("button", name="Submit answer").click()
        await expect(row.locator(".answer-status")).to_have_attribute("data-state", "unknown")
        await expect(page.locator("#history")).to_contain_text("answered")
        await expect(row.get_by_label("Answer", exact=True)).to_be_hidden()
        await row.get_by_role("button", name="Retry original answer").click()
        await expect(row.locator(".answer-status")).to_contain_text("Latest attempt rejected")
        await expect(row.locator(".answer-status")).to_have_attribute("data-state", "unknown")
        await expect(row.get_by_role("button", name="Edit rejected answer")).to_be_hidden()
        await page.get_by_role("button", name="Disconnect", exact=True).click()
        await expect(page.locator("#inquiries")).to_be_empty()
        await page.get_by_label("Service token", exact=True).fill(TOKEN)
        await page.get_by_role("button", name="Connect", exact=True).click()
        await page.get_by_label("Runtime", exact=True).select_option(label="main")
        await page.get_by_label("Saved Session", exact=True).select_option(label="saved")
        await expect(row.locator(".answer-status")).to_have_attribute("data-state", "unknown")
        await row.get_by_role("button", name="Retry original answer").click()
        await expect(row.locator(".answer-status")).to_contain_text("already admitted")
        assert len(writes) == 3 and writes[0] == writes[1] == writes[2]
        assert "input_id" not in writes[0][1]
        reports = await wait_for_event(runtime, "saved", "ToolReportedEvent")
        assert len(reports) == 1 and len(provider.requests) == 2
        await page.reload()
        await expect(page.get_by_role("status")).to_contain_text("Disconnected")
        await expect(page.locator("#inquiries")).to_be_empty()


@pytest.mark.parametrize("case", ["5xx", "malformed", "bad-session", "empty-event", "bad-created"])
@pytest.mark.requirement("WEB-008")
@pytest.mark.diagram("clients/web/browse.sequence:answer")
async def test_ambiguous_answer_receipt_never_claims_admission(
    make_runtime, serve, browser_page, case
):
    """Given ambiguous replies, when submitting an answer, then retain uncertainty."""
    runtime, _, _, calls = await pending_inquiries(make_runtime)
    page = browser_page

    async def ambiguous(route):
        if route.request.method == "OPTIONS":
            await route.continue_()
            return
        if case == "malformed":
            await route.fulfill(
                content_type="application/json",
                headers=cors_headers(),
                body="{",
            )
        else:
            await route.fulfill(
                status=503 if case == "5xx" else 200,
                headers=cors_headers(),
                json={
                    "session_id": "foreign" if case == "bad-session" else "saved",
                    "event_id": " " if case == "empty-event" else "service-generated",
                    "created": "yes" if case == "bad-created" else True,
                },
            )

    await page.route("**/v1/runtimes/*/sessions/*/calls/*/receipts", ambiguous)
    async with running_web() as address:
        url = await serve({"main": runtime}, allowed_origins=(address,))
        await select(page, address, url)
        row = inquiry(page, calls[0])
        await row.get_by_label("Answer", exact=True).fill("draft")
        await row.get_by_role("button", name="Submit answer").click()
        await expect(row.locator(".answer-status")).to_have_attribute("data-state", "unknown")
        await expect(row.get_by_label("Answer", exact=True)).to_be_hidden()
        await expect(row.get_by_role("button", name="Retry original answer")).to_be_visible()
        state = await runtime.restore(session_id="saved")
        assert state.call(calls[0]).result is None


@pytest.mark.requirement("WEB-007", "WEB-008")
@pytest.mark.diagram("clients/web/browse.sequence:answer")
async def test_json_validation_and_other_client_completion_never_send_local_draft(
    make_runtime, serve, browser_page
):
    """Given a draft, when another client completes its Call, then hide controls without sending."""
    runtime, _, _, calls = await pending_inquiries(make_runtime)
    page = browser_page
    writes = []
    page.on("request", lambda request: writes.append(request) if request.method == "POST" else None)
    async with running_web() as address:
        url = await serve({"main": runtime}, allowed_origins=(address,))
        await select(page, address, url)
        row = inquiry(page, calls[0])
        await row.get_by_label("Answer mode", exact=True).select_option("json")
        for draft in ["{", "undefined", '{"nested":[1e999]}', "9007199254740993"]:
            await row.get_by_label("Answer", exact=True).fill(draft)
            await row.get_by_role("button", name="Submit answer").click()
            await expect(row.locator(".answer-status")).to_contain_text("Invalid JSON")
        await row.get_by_label("Answer", exact=True).fill('"unsent"')
        async with ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as http:
            path = f"{url}/v1/runtimes/main/sessions/saved/calls/{calls[0]}/receipts"
            async with http.post(
                path,
                json={
                    "outcome": "succeeded",
                    "result": {"answer": "other client"},
                },
            ) as response:
                assert response.status == 200
        await expect(page.locator("#history")).to_contain_text("other client")
        await expect(row.get_by_label("Answer", exact=True)).to_be_hidden()
        await expect(row).to_contain_text("unsent draft is not an admitted answer")
        assert "Answer accepted" not in await row.inner_text()
        assert writes == []


@pytest.mark.parametrize("change", ["session", "runtime", "disconnect", "stop"])
@pytest.mark.requirement("WEB-006", "WEB-008")
@pytest.mark.diagram("clients/web/browse.sequence:answer", "clients/web/browse.sequence:observe")
async def test_late_answer_preserves_selection_authority_stop_and_full_catalog(
    make_runtime, serve, browser_page, change
):
    """Given a pending answer, when selection or observation changes, then isolate late receipts."""
    runtime, _, _, calls = await pending_inquiries(make_runtime)
    await runtime.create_session(session_id="other")
    page = browser_page
    entered, release = asyncio.Event(), asyncio.Event()
    writes = []

    async def delay(route):
        if route.request.method == "OPTIONS":
            await route.continue_()
            return
        writes.append((route.request.url, route.request.post_data_json))
        response = await route.fetch()
        entered.set()
        await release.wait()
        await route.fulfill(response=response)

    await page.route("**/v1/runtimes/*/sessions/*/calls/*/receipts", delay)
    async with running_web() as address:
        url = await serve({"main": runtime, "alias": runtime}, allowed_origins=(address,))
        await select(page, address, url)
        row = inquiry(page, calls[0])
        await row.get_by_label("Answer", exact=True).fill("original")
        await row.get_by_role("button", name="Submit answer").click(click_count=2)
        await asyncio.wait_for(entered.wait(), 5)
        try:
            if change == "session":
                await page.get_by_label("Saved Session", exact=True).select_option(label="other")
                await expect(page.locator("#selected")).to_have_text("other")
            elif change == "runtime":
                await page.get_by_label("Runtime", exact=True).select_option(label="alias")
            elif change == "disconnect":
                await page.get_by_role("button", name="Disconnect", exact=True).click()
            else:
                await page.get_by_role("button", name="Stop observation", exact=True).click()
                await runtime.create_session(session_id="added")
        finally:
            release.set()
        if change == "stop":
            await expect(row.locator(".answer-status")).to_contain_text("Answer accepted")
            await expect(page.locator("#session option")).to_have_count(4)
            await expect(page.locator("#runtime option")).to_have_count(3)
            await expect(page.locator("#stream-status")).to_have_attribute("data-state", "stopped")
            await expect(page.get_by_role("status")).to_contain_text("Observation remains stopped")
        else:
            await expect(page.locator("#inquiries")).to_be_empty()
            if change == "disconnect":
                await expect(page.get_by_role("status")).to_contain_text("Disconnected")
                await page.get_by_label("Service token", exact=True).fill(TOKEN)
                await page.get_by_role("button", name="Connect", exact=True).click()
                await page.get_by_label("Runtime", exact=True).select_option(label="main")
            elif change == "runtime":
                await page.get_by_label("Runtime", exact=True).select_option(label="main")
            await page.get_by_label("Saved Session", exact=True).select_option(label="saved")
            await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
            await expect(row.locator(".answer-status")).to_have_attribute(
                "data-state",
                "unknown" if change == "disconnect" else "accepted",
            )
        assert len(writes) == 1


@pytest.mark.requirement("WEB-008")
@pytest.mark.diagram("clients/web/browse.sequence:answer")
@pytest.mark.parametrize("operation", ["answer", "send"])
@pytest.mark.parametrize("completed", [False, True])
async def test_write_followup_refresh_keeps_inquiry_focus_cursor_and_typing(
    make_runtime, serve, browser_page, operation, completed
):
    """Given inquiry editing, when another write refreshes, then retain focus until completion."""
    runtime, _, _, calls = await pending_inquiries(
        make_runtime, prompts=("One?", "Two?") if operation == "answer" else ("Only?",)
    )
    page = browser_page
    receipt_entered, release_receipt = asyncio.Event(), asyncio.Event()
    directory_entered, release_directory = asyncio.Event(), asyncio.Event()
    receipt_done, directory_done = asyncio.Event(), asyncio.Event()
    writes = []
    page.on(
        "request",
        lambda request: (
            writes.append(request)
            if request.method == "POST" and "/receipts" in request.url
            else None
        ),
    )

    async def hold_receipt(route):
        if route.request.method == "OPTIONS":
            await route.continue_()
            return
        response = await route.fetch()
        receipt_entered.set()
        await release_receipt.wait()
        try:
            await route.fulfill(response=response)
        finally:
            receipt_done.set()

    async def hold_directory(route):
        if route.request.method == "OPTIONS":
            await route.continue_()
            return
        directory_entered.set()
        await release_directory.wait()
        try:
            await route.fulfill(response=await route.fetch())
        finally:
            directory_done.set()

    receipt_pattern = (
        "**/v1/runtimes/*/sessions/*/calls/*/receipts"
        if operation == "answer"
        else "**/v1/runtimes/*/sessions/*/messages"
    )
    await page.route(receipt_pattern, hold_receipt)
    async with running_web() as address:
        url = await serve({"main": runtime}, allowed_origins=(address,))
        try:
            await select(page, address, url)
            first, editing = inquiry(page, calls[0]), inquiry(page, calls[-1])
            if operation == "answer":
                await first.get_by_label("Answer", exact=True).fill("first answer")
                await first.get_by_role("button", name="Submit answer").click()
            else:
                await page.get_by_label("User message", exact=True).fill("More context")
                await page.get_by_role("button", name="Send message", exact=True).click()
            await asyncio.wait_for(receipt_entered.wait(), 5)
            answer = editing.get_by_label("Answer", exact=True)
            await answer.fill("draft stays")
            await answer.focus()
            await answer.evaluate("el => el.setSelectionRange(3, 3)")
            await page.route("**/v1/runtimes", hold_directory)
            release_receipt.set()
            await asyncio.wait_for(directory_entered.wait(), 5)
            await expect(answer).to_be_focused()
            assert await answer.evaluate("el => [el.selectionStart, el.selectionEnd]") == [3, 3]
            await expect(editing.get_by_role("button", name="Submit answer")).to_be_disabled()
            await page.keyboard.type("|during|")
            await expect(answer).to_have_value("dra|during|ft stays")
            await answer.evaluate("el => el.form.requestSubmit()")
            assert len(writes) == (1 if operation == "answer" else 0)
            await runtime.create_session(session_id="added")
            if completed:
                await runtime.submit_tool_result(
                    session_id="saved", call_id=calls[-1], result={"answer": "another client"}
                )
                await runtime.run(session_id="saved")
            release_directory.set()
            await expect(page.get_by_role("status")).to_contain_text("Loaded Session resource")
            await expect(page.locator("#session option")).to_have_count(3)
            await expect(page.locator("#runtime option")).to_have_count(2)
            if completed:
                await expect(answer).to_be_hidden()
                await expect(editing.get_by_role("button", name="Submit answer")).to_be_hidden()
                assert "Answer accepted" not in await editing.inner_text()
            else:
                await expect(editing.get_by_role("button", name="Submit answer")).to_be_enabled()
                await expect(answer).to_be_focused()
                cursor = await answer.evaluate("el => [el.selectionStart, el.selectionEnd]")
                assert cursor == [11, 11]
                await page.keyboard.type("|after|")
                await expect(answer).to_have_value("dra|during||after|ft stays")
                state = await runtime.restore(session_id="saved")
                assert state.call(calls[-1]).result is None
            assert len(writes) == (1 if operation == "answer" else 0)
        finally:
            release_receipt.set()
            release_directory.set()
            if receipt_entered.is_set():
                await asyncio.wait_for(receipt_done.wait(), 5)
            if directory_entered.is_set():
                await asyncio.wait_for(directory_done.wait(), 5)


@pytest.mark.requirement("WEB-008")
@pytest.mark.diagram("clients/web/browse.sequence:answer")
async def test_multiple_inquiry_drafts_focus_and_target_independence_on_live_updates(
    make_runtime, serve, browser_page
):
    """Given multiple inquiries, when facts and selections change, then preserve each draft."""
    runtime, _, _, calls = await pending_inquiries(make_runtime, prompts=("One?", "Two?"))
    await runtime.create_session(session_id="other")
    page = browser_page
    async with running_web() as address:
        url = await serve({"main": runtime, "alias": runtime}, allowed_origins=(address,))
        await select(page, address, url)
        first, second = [inquiry(page, call) for call in calls]
        await first.get_by_label("Answer", exact=True).fill("draft one")
        await second.get_by_label("Answer", exact=True).fill("draft two")
        await second.get_by_label("Answer", exact=True).focus()
        await runtime.submit_message(session_id="saved", content="unrelated live fact")
        await expect(page.locator("#history")).to_contain_text("unrelated live fact")
        await expect(second.get_by_label("Answer", exact=True)).to_be_focused()
        await expect(first.get_by_label("Answer", exact=True)).to_have_value("draft one")
        await expect(second.get_by_label("Answer", exact=True)).to_have_value("draft two")
        await page.get_by_label("Saved Session", exact=True).select_option(label="other")
        await expect(page.locator("#inquiries")).to_be_empty()
        await page.get_by_label("Saved Session", exact=True).select_option(label="saved")
        await expect(second.get_by_label("Answer", exact=True)).to_have_value("draft two")
        await page.get_by_label("Runtime", exact=True).select_option(label="alias")
        await page.get_by_label("Saved Session", exact=True).select_option(label="saved")
        await expect(second.get_by_label("Answer", exact=True)).to_have_value("")
        await page.get_by_label("Runtime", exact=True).select_option(label="main")
        await page.get_by_label("Saved Session", exact=True).select_option(label="saved")
        await expect(second.get_by_label("Answer", exact=True)).to_have_value("draft two")
        await first.get_by_role("button", name="Submit answer").click()
        await expect(first.locator(".answer-status")).to_contain_text("Answer accepted")
        await expect(second.get_by_label("Answer", exact=True)).to_have_value("draft two")
        await expect(second.get_by_role("button", name="Submit answer")).to_be_visible()


@pytest.mark.parametrize(
    "fault",
    [
        "version",
        "request-session",
        "start-call",
        "schema",
        "origin",
        "parent",
        "duplicate-parent",
        "before",
        "result",
        "duplicate",
    ],
)
@pytest.mark.requirement("WEB-007")
@pytest.mark.diagram("clients/web/browse.sequence:answer")
async def test_unrecognized_or_inconsistent_inquiry_facts_have_no_answer_form(
    make_runtime, serve, browser_page, fault
):
    """Given unsupported inquiry facts, when rendered, then retain JSON without answer controls."""
    runtime, _, _, calls = await pending_inquiries(make_runtime)
    page = browser_page

    async def resource(route):
        if route.request.method == "OPTIONS":
            await route.continue_()
            return
        response = await route.fetch()
        value = await response.json()
        call = next(item for item in value["calls"] if item["call_id"] == calls[0])
        request = call["request"]["record"]["fields"]
        start = call["start"]["record"]["fields"]
        if fault == "version":
            call["request"]["version"] = 2
        elif fault == "request-session":
            request["session_id"] = "foreign"
        elif fault == "start-call":
            start["call_id"] = "foreign"
        elif fault == "schema":
            start["result_spec"]["fields"]["result_schema"] = {"object": {}}
        elif fault == "origin":
            request["origin"] = {"type": "FutureOrigin", "fields": {}}
        elif fault == "parent":
            request["origin"]["fields"]["call_id"] = "foreign-parent"
        elif fault == "duplicate-parent":
            value["calls"].append(
                next(
                    item
                    for item in value["calls"]
                    if item["call_id"] == request["origin"]["fields"]["call_id"]
                )
            )
        elif fault == "before":
            call["status"] = "before"
        elif fault == "result":
            call["result"] = {"unknown": "completed"}
        else:
            value["calls"].append(call)
        await route.fulfill(headers=cors_headers(), json=value)

    await page.route("**/v1/runtimes/main/sessions/saved", resource)
    async with running_web() as address:
        url = await serve({"main": runtime}, allowed_origins=(address,))
        await select(page, address, url)
        await expect(page.locator("#snapshot")).to_contain_text(calls[0])
        await expect(page.locator("#inquiry-notice")).to_contain_text("unsupported or inconsistent")
        await expect(page.get_by_role("button", name="Submit answer")).to_have_count(0)


@pytest.mark.parametrize("fault", ["conflicting", "foreign", "start-id"])
@pytest.mark.requirement("WEB-008")
@pytest.mark.diagram("clients/web/browse.sequence:answer")
async def test_service_rejects_conflicting_foreign_and_stale_answers_without_overwrite(
    make_runtime, serve, browser_page, fault
):
    """Given stale or foreign targets, when submitting, then reject without overwriting facts."""
    runtime, _, _, calls = await pending_inquiries(make_runtime)
    other, _, _, other_calls = await pending_inquiries(make_runtime, identity="other")
    page = browser_page
    async with running_web() as address:
        url = await serve({"main": runtime}, allowed_origins=(address,))
        await select(page, address, url)
        row = inquiry(page, calls[0])
        await row.get_by_label("Answer", exact=True).fill("my draft")
        await page.get_by_role("button", name="Stop observation", exact=True).click()
        if fault == "conflicting":
            await runtime.submit_tool_result(
                session_id="saved",
                call_id=calls[0],
                result={"answer": "other answer"},
            )
            await runtime.run(session_id="saved")
        else:
            state = await runtime.restore(session_id="saved")
            invalid = other_calls[0] if fault == "foreign" else state.call(calls[0]).start.event_id

            async def wrong_call(route):
                if route.request.method == "OPTIONS":
                    await route.continue_()
                    return
                target = route.request.url.replace(calls[0], invalid)
                await route.fulfill(response=await route.fetch(url=target))

            await page.route("**/v1/runtimes/*/sessions/*/calls/*/receipts", wrong_call)
        await row.get_by_role("button", name="Submit answer").click()
        await expect(row.locator(".answer-status")).to_have_attribute("data-state", "rejected")
        await expect(row.locator(".answer-status")).to_contain_text("invalid_request")
        assert "Answer accepted" not in await row.inner_text()
        state = await runtime.restore(session_id="saved")
        reports = [item for item in state.history if type(item).__name__ == "ToolReportedEvent"]
        assert [item.report.result for item in reports] == (
            [{"answer": "other answer"}] if fault == "conflicting" else []
        )
        assert (await other.restore(session_id="other")).call(other_calls[0]).result is None
        await page.get_by_role("button", name="Refresh", exact=True).click()
        if fault == "conflicting":
            await expect(row.get_by_label("Answer", exact=True)).to_be_hidden()
            await expect(row.get_by_role("button", name="Edit rejected answer")).to_be_hidden()
