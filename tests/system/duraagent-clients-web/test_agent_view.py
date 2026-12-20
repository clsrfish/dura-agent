"""Agent View (Session Tree), Foreground/Background workflows & Needs Attention queue."""

from dataclasses import dataclass

import pytest
from playwright.async_api import expect

from duraagent.harness.domain import ExternalInputEvent, ModelToolCall
from duraagent.harness.extensions.api import BoundTool, Extension, Json, ToolContext, ToolDefinition
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.runtime import ModelDescriptor, ModelResponse
from duraagent.harness.testing import MockModelProvider
from tests._support.browser import browser_page as browser_page
from tests._support.browser import (
    choose_runtime,
    disconnect,
    refresh,
    running_web,
    select_session,
    wait_for_event,
)
from tests._support.spec import spec

pytestmark = pytest.mark.contract

MODEL = ModelDescriptor(
    provider_id="local", provider_type="mock", vendor="vendor", model_id="agent-1"
)


@dataclass(frozen=True)
class EchoArgs:
    text: str


@spec(
    given="parent, child, and grandchild sessions with a cyclic parent reference",
    when="viewing Agent View while runtime events stream live",
    then="the session tree renders live topology safely without infinite recursion",
)
async def test_agent_view_tree_live_runtime_updates_and_cycle_safety(
    make_runtime, serve, browser_page
):
    provider = MockModelProvider(
        [
            ModelResponse(session_id="template", call_id="template", content="Grandchild reply"),
        ],
    )
    runtime, _ = await make_runtime(provider)
    await runtime.create_session(
        session_id="root-1",
        metadata={"title": "Coordinator", "mode": "foreground"},
    )
    await runtime.create_session(
        session_id="child-1",
        metadata={
            "title": "Researcher",
            "mode": "background",
            "duraagent.subagent": {
                "parent_session_id": "root-1",
                "spawn_call_id": "call-spawn-1",
                "depth": 1,
                "name": "researcher",
            },
        },
    )
    # Deliberate cycle to verify cycle-safe tree construction never drops nodes or loops.
    await runtime.create_session(
        session_id="cycle-a",
        metadata={
            "duraagent.subagent": {
                "parent_session_id": "cycle-b",
                "spawn_call_id": "call-cyc-a",
                "depth": 1,
            }
        },
    )
    await runtime.create_session(
        session_id="cycle-b",
        metadata={
            "duraagent.subagent": {
                "parent_session_id": "cycle-a",
                "spawn_call_id": "call-cyc-b",
                "depth": 1,
            }
        },
    )

    page = browser_page
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        # Agent View is scoped to a selected session, not shown on the New Session page.
        await expect(page.locator("#view-agents")).to_have_count(0)

        await page.locator('[data-session-item="root-1"]').click()
        await page.locator("#view-agents").click()
        await expect(page.locator("#agent-view")).to_be_visible()
        await expect(page.locator("#runtime-stream-badge")).to_have_attribute("data-state", "live")

        # Parent -> child nesting for root-1 only (unrelated sessions are excluded).
        root_node = page.locator('[data-agent-node="root-1"]')
        child_node = page.locator('[data-agent-node="child-1"]')
        await expect(root_node).to_contain_text("Coordinator")
        await expect(root_node).to_contain_text("foreground")
        await expect(child_node).to_contain_text("Researcher")
        await expect(child_node).to_contain_text("researcher")
        await expect(child_node).to_contain_text("background")
        await expect(page.locator('[data-agent-node="cycle-a"]')).to_have_count(0)
        await expect(page.locator('[data-agent-node="cycle-b"]')).to_have_count(0)

        # Live runtime observation: spawn a grandchild session after page load without Refresh.
        await runtime.create_session(
            session_id="grandchild-1",
            metadata={
                "title": "Verifier",
                "duraagent.subagent": {
                    "parent_session_id": "child-1",
                    "spawn_call_id": "call-spawn-2",
                    "depth": 2,
                    "name": "verifier",
                },
            },
        )
        await runtime.submit_message(session_id="grandchild-1", content="Check build")
        await runtime.run(session_id="grandchild-1")

        grandchild_node = page.locator('[data-agent-node="grandchild-1"]')
        await expect(grandchild_node).to_be_visible()
        await expect(grandchild_node).to_contain_text("Verifier")
        await expect(grandchild_node).to_contain_text("wake: user")

        # Clicking the grandchild node opens its live Conversation view.
        await grandchild_node.get_by_role("button", name="Verifier").click()
        await expect(page.locator("#selected")).to_have_text("Verifier")
        await expect(page.locator("#conversation")).to_contain_text("Grandchild reply")

        # Cycle-safe tree construction never drops nodes or loops when inspecting cycle-a.
        await page.locator('[data-session-item="cycle-a"]').click()
        await page.locator("#view-agents").click()
        await expect(page.locator('[data-agent-node="cycle-a"]')).to_be_visible()
        await expect(page.locator('[data-agent-node="cycle-b"]')).to_be_visible()
        await expect(page.locator('[data-agent-node="root-1"]')).to_have_count(0)


@spec(
    given="foreground and background sessions in the same runtime",
    when="inspecting the sidebar, background tasks, new-session composer, and Agent View",
    then=(
        "only foreground sessions appear in the sidebar, modes remain immutable, and background "
        "sessions are read-only"
    ),
)
async def test_foreground_background_creation_grouping_immutable_mode_and_readonly_inspection(
    make_runtime, serve, browser_page
):
    provider = MockModelProvider(
        [],
        models=(MODEL,),
        provider_id=MODEL.provider_id,
        provider_type=MODEL.provider_type,
    )
    runtime, _ = await make_runtime(provider)
    await runtime.create_session(
        session_id="fg-root",
        metadata={"title": "Main Task", "mode": "foreground"},
    )
    await runtime.create_session(
        session_id="fg-child",
        metadata={
            "title": "Helper Child",
            "mode": "background",
            "duraagent.subagent": {
                "parent_session_id": "fg-root",
                "spawn_call_id": "call-child-1",
                "depth": 1,
                "name": "helper",
            },
        },
    )

    page = browser_page
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)

        # Sidebar shows foreground sessions only — no Foreground/Background split or child rows.
        session_list = page.locator('[data-session-list="sessions"]')
        await expect(session_list).to_contain_text("Main Task")
        await expect(session_list).not_to_contain_text("Helper Child")
        await expect(page.locator('[data-session-group="foreground"]')).to_have_count(0)
        await expect(page.locator('[data-session-group="background"]')).to_have_count(0)

        # Selecting the foreground session shows composer (without Resume when idle),
        # no mode badge, and surfaces its child under Background tasks.
        await session_list.locator('[data-session-item="fg-root"]').click()
        await expect(page.locator("#selected")).to_have_text("Main Task")
        await expect(page.locator("#session-mode-badge")).to_have_count(0)
        await expect(page.locator("#input-panel")).to_be_visible()
        await expect(page.locator("#resume")).to_have_count(0)
        await expect(page.locator('[data-background-readonly="true"]')).to_have_count(0)
        await expect(page.get_by_role("button", name="Move to Background")).to_have_count(0)
        await expect(page.get_by_role("button", name="Bring to Foreground")).to_have_count(0)

        bg_tasks = page.locator('[data-background-tasks="true"]')
        await expect(bg_tasks).to_be_visible()
        await expect(bg_tasks).to_contain_text("Helper Child")

        # Clicking the background task opens read-only inspection with jump-to-owner.
        await bg_tasks.locator('[data-background-task="fg-child"]').click()
        await expect(page.locator("#selected")).to_have_text("Helper Child")
        await expect(page.locator("#session-mode-badge")).to_have_count(0)
        readonly_banner = page.locator('[data-background-readonly="true"]')
        await expect(readonly_banner).to_be_visible()
        await expect(page.locator("#input-panel")).to_have_count(0)
        await expect(page.locator("#resume")).to_have_count(0)
        await expect(page.get_by_role("button", name="Resume session")).to_have_count(0)
        await expect(page.get_by_role("button", name="Move to Background")).to_have_count(0)
        await expect(page.get_by_role("button", name="Bring to Foreground")).to_have_count(0)

        # Jump button returns directly to the owning foreground session.
        await readonly_banner.get_by_role("button", name="Open owning session (Main Task)").click()
        await expect(page.locator("#selected")).to_have_text("Main Task")
        await expect(page.locator("#input-panel")).to_be_visible()
        await expect(page.locator('[data-background-readonly="true"]')).to_have_count(0)

        # New Session creates foreground sessions only (no Mode, Options drawer, or Agent View).
        await page.locator("#quick-new-session").click()
        await expect(page.locator("#new-session-options")).to_have_count(0)
        await expect(page.get_by_label("Mode", exact=True)).to_have_count(0)
        await expect(page.locator("#view-agents")).to_have_count(0)

        # An internally created orphan background session stays out of the sidebar.
        await runtime.create_session(
            session_id="bg-worker",
            metadata={"title": "Nightly Worker", "mode": "background"},
        )
        await refresh(page)
        await expect(session_list).not_to_contain_text("Nightly Worker")
        await expect(page.locator('[data-session-group="background"]')).to_have_count(0)

        # Session-scoped Agent View shows the selected session's hierarchy and children.
        await session_list.locator('[data-session-item="fg-root"]').click()
        await page.locator("#view-agents").click()
        await expect(page.locator("#agent-view")).to_be_visible()
        await expect(page.locator('[data-agent-node="fg-root"]')).to_contain_text("foreground")
        await expect(page.locator('[data-agent-node="fg-child"]')).to_contain_text("background")
        await expect(page.locator('[data-agent-node="bg-worker"]')).to_have_count(0)
        await expect(page.get_by_role("button", name="Move to Background")).to_have_count(0)
        await expect(page.get_by_role("button", name="Bring to Foreground")).to_have_count(0)

        await (
            page.locator('[data-agent-node="fg-child"]')
            .get_by_role("button", name="Helper Child")
            .click()
        )
        await expect(page.locator("#selected")).to_have_text("Helper Child")
        saved_bg = await runtime.restore(session_id="fg-child")
        assert saved_bg.metadata.get("mode") == "background"
        await expect(page.locator("#session-mode-badge")).to_have_count(0)
        await expect(page.locator('[data-background-readonly="true"]')).to_be_visible()
        await expect(page.locator("#input-panel")).to_have_count(0)
        await expect(page.locator("#resume")).to_have_count(0)


@spec(
    given="a background subagent waiting on tool approval",
    when="viewing the owning foreground session and approving the request",
    then="the pending approval bubbles up to the foreground session and resolves the subagent",
)
async def test_background_subagent_approval_bubbles_up_to_owning_foreground_session(
    make_runtime, serve, browser_page
):
    executed: list[str] = []

    async def echo_handler(arguments: EchoArgs, context: ToolContext) -> Json:
        executed.append(arguments.text)
        return {"echoed": arguments.text}

    extensions = (
        Extension(
            id="echo",
            version="1",
            tools=(
                BoundTool(
                    definition=ToolDefinition(name="echo_tool"),
                    arguments_type=EchoArgs,
                    handler=echo_handler,
                ),
            ),
        ),
        builtin(require_approval=("echo_tool",)),
    )
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Requesting subagent deploy approval.",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="call-subagent-echo-1",
                        name="echo_tool",
                        arguments={"text": "bubbled-approval"},
                    ),
                ),
            ),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Subagent deploy completed after foreground approval.",
            ),
        ],
    )
    runtime, _ = await make_runtime(provider, extensions=extensions)
    await runtime.create_session(
        session_id="owner-fg",
        metadata={"title": "Owner Chat", "mode": "foreground"},
    )
    await runtime.create_session(
        session_id="other-fg",
        metadata={"title": "Other Chat", "mode": "foreground"},
    )
    await runtime.create_session(
        session_id="worker-bg",
        metadata={
            "title": "Deploy Worker",
            "mode": "background",
            "duraagent.subagent": {
                "parent_session_id": "owner-fg",
                "spawn_call_id": "call-spawn-worker",
                "depth": 1,
                "name": "deployer",
            },
        },
    )

    page = browser_page
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)

        # Open the owning foreground session before the subagent triggers an approval.
        await page.locator('[data-session-item="owner-fg"]').click()
        await expect(page.locator("#selected")).to_have_text("Owner Chat")
        await expect(page.locator("#attention-count")).to_have_text("0")

        # Trigger the background subagent to wait on approval; bubble-up must arrive live over WS.
        await runtime.submit_message(session_id="worker-bg", content="Run deploy")
        await runtime.run(session_id="worker-bg")

        await expect(page.locator("#attention-count")).to_have_text("1")
        bubbled_card = page.locator('[data-bubbled-inquiry-session="worker-bg"]')
        await expect(bubbled_card).to_be_visible()
        await expect(bubbled_card).to_contain_text("Background subagent")
        await expect(bubbled_card).to_contain_text("deployer")
        await expect(bubbled_card).to_contain_text("Deploy Worker")
        await expect(bubbled_card).to_contain_text("worker-bg")

        # Navigate away to another view/session and click Needs Attention for the background child.
        await page.locator('[data-session-item="other-fg"]').click()
        await expect(page.locator("#selected")).to_have_text("Other Chat")
        await page.locator("#view-agents").click()
        await expect(page.locator("#agent-view")).to_be_visible()

        await page.locator("#attention-button").click()
        popover = page.locator("#attention-popover")
        await expect(popover).to_be_visible()
        await popover.get_by_role("button", name="Deploy Worker").click()
        await expect(popover).to_be_hidden()

        # Needs Attention jumps straight to the owning foreground session in Conversation View.
        await expect(page.locator("#selected")).to_have_text("Owner Chat")
        await expect(page.locator("#conversation")).to_be_visible()
        await expect(bubbled_card).to_be_visible()

        # Approve directly from the bubbled-up card inside the owning foreground session.
        await bubbled_card.get_by_role("button", name="Approve", exact=True).click()
        await wait_for_event(runtime, "worker-bg", "ModelResultEvent", 2)
        await expect(bubbled_card).to_have_count(0)
        await expect(page.locator("#attention-count")).to_have_text("0")
        assert executed == ["bubbled-approval"]

        # Inspecting the background subagent via Background tasks confirms it finished read-only.
        await page.locator('[data-background-task="worker-bg"]').click()
        await expect(page.locator("#selected")).to_have_text("Deploy Worker")
        await expect(page.locator('[data-background-readonly="true"]')).to_be_visible()
        await expect(page.locator("#conversation")).to_contain_text(
            "Subagent deploy completed after foreground approval."
        )


@spec(
    given="a background session waiting for approval",
    when="opening the global Needs Attention queue and jumping to the item",
    then="the queue updates live and navigates directly to one-click approval",
)
async def test_global_needs_attention_queue_and_one_click_approval(
    make_runtime, serve, browser_page
):
    executed: list[str] = []

    async def echo_handler(arguments: EchoArgs, context: ToolContext) -> Json:
        executed.append(arguments.text)
        return {"echoed": arguments.text}

    extensions = (
        Extension(
            id="echo",
            version="1",
            tools=(
                BoundTool(
                    definition=ToolDefinition(name="echo_tool"),
                    arguments_type=EchoArgs,
                    handler=echo_handler,
                ),
            ),
        ),
        builtin(require_approval=("echo_tool",)),
    )
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Running deploy tool.",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="call-bg-echo-1",
                        name="echo_tool",
                        arguments={"text": "bg-approval"},
                    ),
                ),
            ),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Background tool approved and finished.",
            ),
        ],
    )
    runtime, _ = await make_runtime(provider, extensions=extensions)
    await runtime.create_session(
        session_id="active-fg",
        metadata={"title": "Active Chat", "mode": "foreground"},
    )
    await runtime.create_session(
        session_id="bg-approval-session",
        metadata={"title": "Deploy Job", "mode": "background"},
    )

    page = browser_page
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        # Select the foreground session while the background session triggers an approval.
        await select_session(page, "active-fg")
        await expect(page.locator("#selected")).to_have_text("Active Chat")
        await expect(page.locator("#attention-count")).to_have_text("0")

        await runtime.submit_message(session_id="bg-approval-session", content="Run deploy")
        await runtime.run(session_id="bg-approval-session")

        # Global Needs Attention badge and sidebar group update live without refresh.
        await expect(page.locator("#attention-count")).to_have_text("1")
        await expect(page.locator('[data-session-group="attention"]')).to_contain_text("Deploy Job")

        # Open Needs Attention popover and jump straight to the background session.
        await page.locator("#attention-button").click()
        popover = page.locator("#attention-popover")
        await expect(popover).to_be_visible()
        await expect(popover).to_contain_text("Deploy Job")
        await expect(popover).to_contain_text("2 waiting")
        await expect(popover).to_contain_text("wake: user")

        await popover.get_by_role("button", name="Deploy Job").click()
        await expect(popover).to_be_hidden()
        await expect(page.locator("#selected")).to_have_text("Deploy Job")

        # Approve inline and verify execution completes and attention queue clears live.
        approval_card = page.locator(".inquiry").first
        await approval_card.get_by_role("button", name="Approve", exact=True).click()
        await wait_for_event(runtime, "bg-approval-session", "ModelResultEvent")
        await expect(page.locator("#conversation")).to_contain_text(
            "Background tool approved and finished."
        )
        await expect(page.locator("#attention-count")).to_have_text("0")
        assert executed == ["bg-approval"]


@spec(
    given="desktop and mobile browser viewports",
    when="rendering Agent View and the Needs Attention popover",
    then="all panels fit with zero horizontal overflow and zero inline styles",
)
async def test_agent_view_and_attention_queue_zero_overflow_desktop_and_mobile(
    make_runtime, serve, browser_page
):
    provider = MockModelProvider(
        [],
        models=(MODEL,),
        provider_id=MODEL.provider_id,
        provider_type=MODEL.provider_type,
    )
    runtime, _ = await make_runtime(provider)
    await runtime.create_session(
        session_id="root-session-with-a-very-long-identifier-for-overflow-check",
        metadata={"title": "Long Root Session Title", "mode": "foreground"},
    )
    await runtime.create_session(
        session_id="child-session-with-a-very-long-identifier-for-overflow-check",
        metadata={
            "title": "Long Child Session Title",
            "mode": "background",
            "duraagent.subagent": {
                "parent_session_id": "root-session-with-a-very-long-identifier-for-overflow-check",
                "spawn_call_id": "call-overflow-1",
                "depth": 1,
                "name": "worker",
            },
        },
    )

    page = browser_page
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        for width, height in ((1280, 800), (390, 844)):
            await page.set_viewport_size({"width": width, "height": height})
            if width == 1280:
                await choose_runtime(page, address, url)
                await page.locator(
                    '[data-session-item="root-session-with-a-very-long-identifier-for-overflow-check"]'
                ).click()
                await page.locator("#view-agents").click()
            await expect(page.locator("#agent-view")).to_be_visible()
            overflow = await page.evaluate(
                "document.documentElement.scrollWidth > window.innerWidth"
            )
            assert overflow is False, f"Horizontal overflow detected at {width}x{height}"

            await page.locator("#attention-button").click()
            await expect(page.locator("#attention-popover")).to_be_visible()
            popover_overflow = await page.evaluate(
                "document.documentElement.scrollWidth > window.innerWidth"
            )
            assert popover_overflow is False, (
                f"Popover horizontal overflow detected at {width}x{height}"
            )
            await page.keyboard.press("Escape")
            await expect(page.locator("#attention-popover")).to_be_hidden()

            # Verify zero inline style attributes (strict CSP compliance).
            inline_styles = await page.locator("[style]").count()
            assert inline_styles == 0


@spec(
    given="an external event waking a child session",
    when="observing live updates in Agent View and then disconnecting the runtime",
    then=(
        "Agent View tracks idle -> running -> waiting -> idle and disables mutations while "
        "disconnected"
    ),
)
async def test_agent_view_live_external_event_lifecycle_and_disconnect_disables_mutations(
    make_runtime, serve, browser_page
):
    import asyncio

    gate_entered = asyncio.Event()
    release_gate = asyncio.Event()
    executed: list[str] = []

    async def gated_handler(arguments: EchoArgs, context: ToolContext) -> Json:
        executed.append(arguments.text)
        return {"ran": arguments.text}

    class GatedModelProvider(MockModelProvider):
        async def complete(self, model_context, *, session_id, call_id):
            if len(self.requests) == 0:
                gate_entered.set()
                await release_gate.wait()
            return await super().complete(model_context, session_id=session_id, call_id=call_id)

    extensions = (
        Extension(
            id="gated",
            version="1",
            tools=(
                BoundTool(
                    definition=ToolDefinition(name="gated_tool"),
                    arguments_type=EchoArgs,
                    handler=gated_handler,
                ),
            ),
        ),
        builtin(require_approval=("gated_tool",)),
    )
    provider = GatedModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Requesting gated action.",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="call-gated-1",
                        name="gated_tool",
                        arguments={"text": "from-external-event"},
                    ),
                ),
            ),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="External event workflow completed.",
            ),
        ]
    )
    runtime, _ = await make_runtime(provider, extensions=extensions)
    await runtime.create_session(
        session_id="parent-live",
        metadata={"title": "Parent Coordinator", "mode": "foreground"},
    )
    await runtime.create_session(
        session_id="child-live",
        metadata={
            "title": "Background Sync",
            "mode": "background",
            "duraagent.subagent": {
                "parent_session_id": "parent-live",
                "spawn_call_id": "call-spawn-live",
                "depth": 1,
                "name": "syncer",
            },
        },
    )

    page = browser_page
    async with running_web() as address:
        url = await serve(runtime, allowed_origins=(address,))
        await choose_runtime(page, address, url)
        await page.locator('[data-session-item="parent-live"]').click()
        await page.locator("#view-agents").click()
        await expect(page.locator("#runtime-stream-badge")).to_have_attribute("data-state", "live")

        child_node = page.locator('[data-agent-node="child-live"]')
        await expect(child_node).to_have_attribute("data-execution-state", "idle")
        await expect(page.locator("#attention-count")).to_have_text("0")

        # Wake the background child via ExternalInputEvent and run in background task.
        await runtime.submit_event(
            ExternalInputEvent(
                session_id="child-live",
                source="scheduler",
                name="sync_tick",
                value={"batch": 1},
            )
        )
        run_task = asyncio.create_task(runtime.run(session_id="child-live"))
        try:
            await asyncio.wait_for(gate_entered.wait(), timeout=5)
            # Live Runtime WS reflects running state while model call is in flight.
            await expect(child_node).to_have_attribute("data-execution-state", "running")

            # Release model response -> approval-gated tool transitions session to waiting.
            release_gate.set()
            await asyncio.wait_for(run_task, timeout=5)
        finally:
            release_gate.set()
            if not run_task.done():
                await run_task

        await expect(child_node).to_have_attribute("data-execution-state", "waiting")
        await expect(child_node).to_contain_text("wake: external")
        await expect(page.locator("#attention-count")).to_have_text("1")

        # Drill into child session from Agent View and approve the pending tool.
        await child_node.get_by_role("button", name="Background Sync").click()
        await expect(page.locator("#selected")).to_have_text("Background Sync")
        await (
            page.locator(".inquiry").first.get_by_role("button", name="Approve", exact=True).click()
        )
        await wait_for_event(runtime, "child-live", "ModelResultEvent", 2)
        await expect(page.locator("#conversation")).to_contain_text(
            "External event workflow completed."
        )
        assert executed == ["from-external-event"]

        # Return to Agent View -> child is idle and Needs Attention count is 0.
        await page.locator("#view-agents").click()
        await expect(child_node).to_have_attribute("data-execution-state", "idle")
        await expect(page.locator("#attention-count")).to_have_text("0")

        # Mode is immutable: no mode-switching buttons exist on Agent View.
        await expect(child_node.get_by_role("button", name="Bring to Foreground")).to_have_count(0)
        await expect(child_node.get_by_role("button", name="Move to Background")).to_have_count(0)
        await expect(page.locator("#attention-button")).to_be_enabled()

        # Disconnect clears authority and removes/disables session controls.
        await disconnect(page)
        await expect(page.locator("#status")).to_have_attribute("data-state", "disconnected")
        await expect(page.locator("[data-agent-node]")).to_have_count(0)
        await expect(page.locator("#session-mode-toggle")).to_have_count(0)
        await expect(page.locator("#attention-button")).to_have_count(0)
