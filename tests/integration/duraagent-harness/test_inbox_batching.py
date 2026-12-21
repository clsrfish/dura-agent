"""Agent Inbox activation batching, debounce window, and tiered wake-up contracts."""

from __future__ import annotations

import asyncio
import time

import pytest

from duraagent.harness.domain import (
    ExternalInputEvent,
    ModelResultEvent,
    SessionChoices,
    UserInputEvent,
)
from duraagent.harness.runtime import InboxBatchPolicy, ModelResponse, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from tests._support.spec import spec

pytestmark = pytest.mark.contract


def _response(content: str = "done") -> ModelResponse:
    return ModelResponse(session_id="template", call_id="template", content=content)


async def _make_batched_runtime(
    make_store,
    provider: MockModelProvider,
    *,
    policy: InboxBatchPolicy | None,
    store=None,
):
    storage = store if store is not None else make_store()
    runtime = create_runtime(
        store=storage,
        tool_executions=storage,
        extensions=(provider.extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
        inbox_batch_policy=policy,
    )
    await runtime.initialize()
    return runtime, storage


@spec(
    given="an idle Session with debounce_seconds configured",
    when="multiple ExternalInputEvents arrive within the debounce window",
    then=(
        "admit each event durably immediately, wait for the quiet window, and consume all of them "
        "in FIFO order in a single model call"
    ),
)
async def test_external_event_burst_coalesces_into_single_model_call(make_store):
    provider = MockModelProvider([_response("batched")])
    runtime, _ = await _make_batched_runtime(
        make_store,
        provider,
        policy=InboxBatchPolicy(debounce_seconds=0.15),
    )
    await runtime.start()
    try:
        await runtime.create_session(session_id="s-burst")
        events = [
            ExternalInputEvent(
                session_id="s-burst",
                event_id=f"ext-{i}",
                source="webhook",
                name="alert",
                value={"seq": i},
            )
            for i in range(1, 4)
        ]
        for event in events:
            admission = await runtime.submit_event(event)
            assert admission.created is True
            await asyncio.sleep(0.03)

        # Still inside the debounce window: all three events are durably admitted and pending,
        # and the model has not been invoked yet.
        _, pending = await runtime.inspect_state(session_id="s-burst")
        assert [e.event_id for e in pending] == ["ext-1", "ext-2", "ext-3"]
        assert provider.requests == []

        await runtime.wait_idle(session_id="s-burst")
        assert len(provider.requests) == 1
        seen_external = [
            e for e in provider.requests[0].events if isinstance(e, ExternalInputEvent)
        ]
        assert [e.event_id for e in seen_external] == ["ext-1", "ext-2", "ext-3"]

        session_after, pending_after = await runtime.inspect_state(session_id="s-burst")
        assert pending_after == ()
        assert session_after.quiescent is True
    finally:
        await runtime.close()


@spec(
    given="an idle Session with debounce_seconds and max_wait_seconds configured",
    when="ExternalInputEvents keep arriving faster than debounce_seconds",
    then="force activation once max_wait_seconds elapses instead of starving",
)
async def test_max_wait_bounds_debounce_under_continuous_stream(make_store):
    provider = MockModelProvider([_response("first-batch"), _response("second-batch")])
    runtime, _ = await _make_batched_runtime(
        make_store,
        provider,
        policy=InboxBatchPolicy(debounce_seconds=0.12, max_wait_seconds=0.22),
    )
    await runtime.start()
    try:
        await runtime.create_session(session_id="s-max-wait")
        started = time.monotonic()
        for i in range(6):
            await runtime.submit_event(
                ExternalInputEvent(
                    session_id="s-max-wait",
                    event_id=f"stream-{i}",
                    source="monitor",
                    name="tick",
                    value={"i": i},
                )
            )
            if len(provider.requests) >= 1:
                break
            await asyncio.sleep(0.06)

        # At least one activation must have occurred before the stream ended (or right after).
        async with asyncio.timeout(2.0):
            while len(provider.requests) < 1:
                await asyncio.sleep(0.01)
        elapsed = time.monotonic() - started
        assert elapsed < 0.6

        await runtime.wait_idle(session_id="s-max-wait")
        session, pending = await runtime.inspect_state(session_id="s-max-wait")
        assert pending == ()
        assert session.quiescent is True
    finally:
        await runtime.close()


@spec(
    given="an idle Session with ExternalInputEvents waiting in a long debounce window",
    when="a UserInputEvent is submitted",
    then="preempt the debounce window immediately and process all pending events in FIFO order",
)
async def test_immediate_user_input_preempts_debounce_window(make_store):
    provider = MockModelProvider([_response("preempted")])
    runtime, _ = await _make_batched_runtime(
        make_store,
        provider,
        policy=InboxBatchPolicy(debounce_seconds=2.0),
    )
    await runtime.start()
    try:
        await runtime.create_session(session_id="s-preempt")
        await runtime.submit_event(
            ExternalInputEvent(
                session_id="s-preempt",
                event_id="ext-1",
                source="ci",
                name="build",
                value={"status": "ok"},
            )
        )
        await runtime.submit_event(
            ExternalInputEvent(
                session_id="s-preempt",
                event_id="ext-2",
                source="ci",
                name="deploy",
                value={"status": "ok"},
            )
        )
        assert provider.requests == []

        started = time.monotonic()
        await runtime.submit_message(
            session_id="s-preempt",
            content="Summarize status",
            event_id="user-1",
        )
        await asyncio.wait_for(runtime.wait_idle(session_id="s-preempt"), timeout=1.0)
        elapsed = time.monotonic() - started
        assert elapsed < 1.0

        assert len(provider.requests) == 1
        seen_ids = [
            e.event_id
            for e in provider.requests[0].events
            if isinstance(e, ExternalInputEvent | UserInputEvent)
        ]
        assert seen_ids == ["ext-1", "ext-2", "user-1"]
    finally:
        await runtime.close()


@spec(
    given="a wake_classifier marking background digest events as passive",
    when="passive events are submitted to an idle Session",
    then="admit them durably without activating until a wake-eligible event arrives",
)
async def test_passive_events_do_not_self_activate_and_drain_on_next_wake(make_store):
    provider = MockModelProvider([_response("saw-digest")])
    runtime, _ = await _make_batched_runtime(
        make_store,
        provider,
        policy=InboxBatchPolicy(
            debounce_seconds=0.05,
            wake_classifier=lambda event: (
                "passive"
                if isinstance(event, ExternalInputEvent) and event.name == "digest"
                else "immediate"
            ),
        ),
    )
    await runtime.start()
    try:
        await runtime.create_session(session_id="s-passive")
        await runtime.submit_event(
            ExternalInputEvent(
                session_id="s-passive",
                event_id="digest-1",
                source="rss",
                name="digest",
                value={"title": "item-1"},
            )
        )
        await runtime.submit_event(
            ExternalInputEvent(
                session_id="s-passive",
                event_id="digest-2",
                source="rss",
                name="digest",
                value={"title": "item-2"},
            )
        )
        await asyncio.sleep(0.15)
        assert provider.requests == []
        _, pending = await runtime.inspect_state(session_id="s-passive")
        assert [e.event_id for e in pending] == ["digest-1", "digest-2"]

        await runtime.submit_message(
            session_id="s-passive",
            content="Anything new?",
            event_id="user-ask",
        )
        await runtime.wait_idle(session_id="s-passive")
        assert len(provider.requests) == 1
        seen_ids = [
            e.event_id
            for e in provider.requests[0].events
            if isinstance(e, ExternalInputEvent | UserInputEvent)
        ]
        assert seen_ids == ["digest-1", "digest-2", "user-ask"]
    finally:
        await runtime.close()


@spec(
    given="a custom wake_classifier classifying UserInputEvent as batch",
    when="two UserInputEvents arrive within debounce_seconds",
    then="coalesce both user messages into one model call in FIFO order",
)
async def test_custom_classifier_can_batch_user_messages(make_store):
    provider = MockModelProvider([_response("combined-reply")])
    runtime, _ = await _make_batched_runtime(
        make_store,
        provider,
        policy=InboxBatchPolicy(
            debounce_seconds=0.12,
            wake_classifier=lambda _event: "batch",
        ),
    )
    await runtime.start()
    try:
        await runtime.create_session(session_id="s-chat-burst")
        await runtime.submit_message(session_id="s-chat-burst", content="Hey", event_id="u1")
        await asyncio.sleep(0.03)
        await runtime.submit_message(
            session_id="s-chat-burst", content="check the build", event_id="u2"
        )
        await runtime.wait_idle(session_id="s-chat-burst")

        assert len(provider.requests) == 1
        user_events = [e for e in provider.requests[0].events if isinstance(e, UserInputEvent)]
        assert [e.content for e in user_events] == ["Hey", "check the build"]
    finally:
        await runtime.close()


@spec(
    given="two idle Sessions sharing a Runtime with debounce_seconds configured",
    when="Session A receives a batched event and Session B receives an immediate event",
    then="activate Session B immediately without prematurely flushing Session A",
)
async def test_debounce_windows_are_isolated_per_session(make_store):
    provider = MockModelProvider([_response("b-done"), _response("a-done")])
    runtime, _ = await _make_batched_runtime(
        make_store,
        provider,
        policy=InboxBatchPolicy(debounce_seconds=0.4),
    )
    await runtime.start()
    try:
        await runtime.create_session(session_id="s-a")
        await runtime.create_session(session_id="s-b")

        await runtime.submit_event(
            ExternalInputEvent(
                session_id="s-a",
                event_id="a-ext",
                source="cron",
                name="poll",
                value={},
            )
        )
        await runtime.submit_message(
            session_id="s-b",
            content="Run now",
            event_id="b-user",
        )
        await asyncio.wait_for(runtime.wait_idle(session_id="s-b"), timeout=1.0)

        # Session B finished immediately; Session A should still be waiting in its debounce window.
        session_b, pending_b = await runtime.inspect_state(session_id="s-b")
        assert pending_b == ()
        assert any(isinstance(e, ModelResultEvent) for e in session_b.history)

        _, pending_a = await runtime.inspect_state(session_id="s-a")
        assert [e.event_id for e in pending_a] == ["a-ext"]

        # Once Session A's debounce expires, it completes as well.
        await asyncio.wait_for(runtime.wait_idle(session_id="s-a"), timeout=2.0)
        session_a, pending_a_after = await runtime.inspect_state(session_id="s-a")
        assert pending_a_after == ()
        assert any(isinstance(e, ModelResultEvent) for e in session_a.history)
    finally:
        await runtime.close()


@spec(
    given="an ExternalInputEvent waiting in a long debounce window",
    when="explicit runtime.activate is called",
    then="bypass the remaining debounce window and process the pending event immediately",
)
async def test_explicit_activate_flushes_pending_debounce_window(make_store):
    provider = MockModelProvider([_response("flushed")])
    runtime, _ = await _make_batched_runtime(
        make_store,
        provider,
        policy=InboxBatchPolicy(debounce_seconds=5.0),
    )
    await runtime.start()
    try:
        await runtime.create_session(session_id="s-flush")
        await runtime.submit_event(
            ExternalInputEvent(
                session_id="s-flush",
                event_id="ext-wait",
                source="hook",
                name="event",
                value={},
            )
        )
        assert provider.requests == []

        started = time.monotonic()
        await runtime.activate(session_id="s-flush")
        await asyncio.wait_for(runtime.wait_idle(session_id="s-flush"), timeout=1.0)
        assert time.monotonic() - started < 1.0
        assert len(provider.requests) == 1
    finally:
        await runtime.close()


@spec(
    given="a Runtime that closes while an ExternalInputEvent is waiting in a debounce window",
    when="a new Runtime starts against the same store",
    then="rediscover and process the durable pending event without data loss",
)
async def test_pending_batched_event_survives_runtime_restart(make_store):
    store = make_store()
    provider_1 = MockModelProvider([_response("unused")])
    runtime_1, _ = await _make_batched_runtime(
        make_store,
        provider_1,
        policy=InboxBatchPolicy(debounce_seconds=5.0),
        store=store,
    )
    await runtime_1.start()
    await runtime_1.create_session(session_id="s-restart")
    await runtime_1.submit_event(
        ExternalInputEvent(
            session_id="s-restart",
            event_id="ext-survive",
            source="hook",
            name="event",
            value={"ok": True},
        )
    )
    assert provider_1.requests == []
    await runtime_1.close()

    provider_2 = MockModelProvider([_response("recovered")])
    runtime_2, _ = await _make_batched_runtime(
        make_store,
        provider_2,
        policy=InboxBatchPolicy(debounce_seconds=0.05),
        store=store,
    )
    await runtime_2.start()
    try:
        await asyncio.wait_for(runtime_2.wait_idle(session_id="s-restart"), timeout=2.0)
        assert len(provider_2.requests) == 1
        seen = [
            e.event_id for e in provider_2.requests[0].events if isinstance(e, ExternalInputEvent)
        ]
        assert seen == ["ext-survive"]
    finally:
        await runtime_2.close()


@spec(
    given="a Runtime with a passive wake_classifier that restarts with only passive inputs pending",
    when="the new Runtime starts against the same store",
    then="keep the Session unactivated until a wake-eligible input or explicit activate arrives",
)
async def test_passive_only_pending_events_stay_dormant_across_restart(make_store):
    store = make_store()

    def classify(event):
        if isinstance(event, ExternalInputEvent) and event.name == "digest":
            return "passive"
        return "immediate"

    provider_1 = MockModelProvider([_response("unused")])
    runtime_1, _ = await _make_batched_runtime(
        make_store,
        provider_1,
        policy=InboxBatchPolicy(debounce_seconds=0.05, wake_classifier=classify),
        store=store,
    )
    await runtime_1.start()
    await runtime_1.create_session(session_id="s-passive-restart")
    await runtime_1.submit_event(
        ExternalInputEvent(
            session_id="s-passive-restart",
            event_id="digest-restart",
            source="rss",
            name="digest",
            value={"title": "quiet"},
        )
    )
    await runtime_1.close()

    provider_2 = MockModelProvider([_response("woken")])
    runtime_2, _ = await _make_batched_runtime(
        make_store,
        provider_2,
        policy=InboxBatchPolicy(debounce_seconds=0.05, wake_classifier=classify),
        store=store,
    )
    await runtime_2.start()
    try:
        await asyncio.sleep(0.15)
        assert provider_2.requests == []
        _, pending = await runtime_2.inspect_state(session_id="s-passive-restart")
        assert [e.event_id for e in pending] == ["digest-restart"]

        await runtime_2.activate(session_id="s-passive-restart")
        await asyncio.wait_for(runtime_2.wait_idle(session_id="s-passive-restart"), timeout=2.0)
        assert len(provider_2.requests) == 1
    finally:
        await runtime_2.close()
