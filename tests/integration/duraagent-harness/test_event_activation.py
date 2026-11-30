import asyncio
from datetime import timedelta

import pytest

from duraagent.harness.domain import (
    ModelResultEvent,
    ModelToolCall,
    SessionChoices,
    ToolResponse,
    UserInputEvent,
)
from duraagent.harness.runtime import InputRejectedError, ModelResponse
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider


def response(content="done"):
    return ModelResponse(session_id="template", call_id="template", content=content)


async def eventually(read, predicate):
    async with asyncio.timeout(10):
        while True:
            value = await read()
            if predicate(value):
                return value
            await asyncio.sleep(0.01)


async def finished(runtime, *, session_id="session", results=1):
    return await eventually(
        lambda: runtime.restore(session_id=session_id),
        lambda session: (
            sum(isinstance(event, ModelResultEvent) for event in session.history) == results
            and session.quiescent
        ),
    )


async def at_limit(runtime, count):
    from duraagent.harness.domain import TurnLimitReachedEvent

    await eventually(
        lambda: runtime.restore(session_id="session"),
        lambda session: (
            sum(isinstance(event, TurnLimitReachedEvent) for event in session.history) >= count
        ),
    )
    await eventually(
        lambda: runtime.inspect_activation(session_id="session"),
        lambda view: view.state == "idle",
    )
    session = await runtime.restore(session_id="session")
    assert sum(isinstance(event, TurnLimitReachedEvent) for event in session.history) == count
    return session


pytestmark = pytest.mark.contract


@pytest.fixture
async def start_runtime():
    started = []

    async def start(runtime, *, idle_retention=60):
        await runtime.start(idle_retention=idle_retention)
        started.append(runtime)
        return runtime

    yield start
    for runtime in reversed(started):
        await runtime.close()


@pytest.mark.requirement("EVT-003", "RUN-001", "RUN-011")
@pytest.mark.terms("Input event")
@pytest.mark.diagram(
    "harness/runtime/session-activation.sequence:admission",
    "harness/runtime/session-activation.sequence:activation",
    "harness/runtime/session-activation.sequence:processing",
    "harness/execution/session-execution.activity:inputs",
)
async def test_event_admission_automatically_progresses_within_turn_budget(
    make_runtime, start_runtime
):
    """Given durable input and available budget, when admitted, then finish without explicit run."""
    provider = MockModelProvider([response()])
    runtime, store = await make_runtime(provider)
    await runtime.create_session(session_id="session")
    await start_runtime(runtime)
    await runtime.start(idle_retention=60)
    event = UserInputEvent(session_id="session", event_id="input", content="Work")
    admission = await runtime.submit_event(event)
    assert admission.created and admission.item == event
    result = await finished(runtime)
    assert result.history[-1].content == "done"
    assert len(provider.requests) == 1
    assert await store.pending_inputs(session_id="session") == ()
    retried = await runtime.submit_event(event)
    assert not retried.created and retried.item == event
    await eventually(
        lambda: runtime.inspect_activation(session_id="session"),
        lambda view: view.state == "idle",
    )
    assert len(provider.requests) == 1


@pytest.mark.requirement("SES-006", "EVT-003", "RUN-001")
@pytest.mark.terms("Session", "Agent Inbox")
@pytest.mark.diagram(
    "harness/domain/model.class:inbox",
    "harness/runtime/session-activation.sequence:admission",
)
async def test_agent_inboxes_are_session_owned_across_processing_and_restart(make_runtime):
    """Given two Sessions, when processing inputs, then keep their Inboxes isolated."""
    provider = MockModelProvider([response("first done"), response("second done")])
    runtime, store = await make_runtime(provider)
    for session_id in ("first", "second"):
        await runtime.create_session(session_id=session_id)
        _, pending = await runtime.inspect_state(session_id=session_id)
        assert pending == ()

    first = UserInputEvent(session_id="first", event_id="shared-id", content="First work")
    second = UserInputEvent(session_id="second", event_id="shared-id", content="Second work")
    assert (await runtime.submit_event(first)).created
    untouched = await runtime.inspect_state(session_id="second")
    assert untouched[1] == ()
    assert not any(isinstance(event, UserInputEvent) for event in untouched[0].history)
    assert (await runtime.submit_event(second)).created

    snapshots = {
        session_id: await store.read_snapshot(session_id=session_id)
        for session_id in ("first", "second")
    }
    readiness = await store.pending_sessions()
    with pytest.raises(InputRejectedError):
        await store.enqueue(session_id="first", item=second)
    assert await store.pending_sessions() == readiness
    for event in (first, second):
        assert await store.read_snapshot(session_id=event.session_id) == snapshots[event.session_id]
        session, pending = await runtime.inspect_state(session_id=event.session_id)
        assert pending == (event,)
        assert session.history.count(event) == 1
    assert provider.requests == []

    await runtime.run(session_id="first")
    completed_first, pending = await runtime.inspect_state(session_id="first")
    assert pending == () and completed_first.quiescent
    assert completed_first.history.count(first) == 1
    assert completed_first.history[-1].content == "first done"
    assert await store.read_snapshot(session_id="second") == snapshots["second"]

    await runtime.close()
    runtime, store = await make_runtime(provider)
    restored_first, pending = await runtime.inspect_state(session_id="first")
    assert restored_first.history == completed_first.history and pending == ()
    assert await store.read_snapshot(session_id="second") == snapshots["second"]
    for event in (first, second):
        duplicate = await runtime.submit_event(event)
        assert not duplicate.created and duplicate.item == event
    assert await store.pending_inputs(session_id="first") == ()
    assert await store.pending_inputs(session_id="second") == (second,)

    await runtime.run(session_id="second")
    completed_second, pending = await runtime.inspect_state(session_id="second")
    assert pending == () and completed_second.quiescent
    assert completed_second.history.count(second) == 1
    assert completed_second.history[-1].content == "second done"
    assert all(event.session_id == "second" for event in completed_second.history)
    assert (await runtime.restore(session_id="first")).history == completed_first.history
    assert len(provider.requests) == 2
    await runtime.close()


@pytest.mark.requirement("RUN-006", "RUN-011", "RUN-012", "EVT-003")
@pytest.mark.mechanism("SessionExecution", "RuntimeStore", "TurnState")
@pytest.mark.diagram(
    "harness/execution/contracts.class:turn",
    "harness/runtime/session-activation.sequence:limit",
    "harness/runtime/session-activation.sequence:restart",
    "harness/execution/session-execution.activity:turn",
    "harness/execution/session-execution.activity:limit",
)
@pytest.mark.parametrize("input_kind", ["resume", "prompt", "external"])
@pytest.mark.parametrize("residency", ["resident", "reclaimed", "restarted"])
async def test_exhausted_turn_requires_new_input_not_a_notification_or_activation_hint(
    make_runtime, start_runtime, storage_clock, external_tool, input_kind, residency
):
    """Given an exhausted turn, when new input arrives, then grant one fresh bounded turn."""
    from duraagent.harness.domain import (
        ExternalInputEvent,
        ResumeRequestedEvent,
        TurnLimitReachedEvent,
    )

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
    await runtime.create_session(session_id="session")
    await start_runtime(runtime, idle_retention=0.1 if residency == "reclaimed" else 60)
    original_input = UserInputEvent(session_id="session", event_id="initial", content="Work")
    await runtime.submit_event(original_input)
    stopped = await at_limit(runtime, 1)
    limit = next(event for event in stopped.history if isinstance(event, TurnLimitReachedEvent))
    assert limit.operations == limit.limit == 1
    assert stopped.next_request().kind == "tool"
    assert not any(
        call.request.kind == "tool" and call.start is not None for call in stopped.calls.values()
    )
    assert len(provider.requests) == 1

    if residency == "reclaimed":
        storage_clock.current += timedelta(seconds=0.2)
        await eventually(
            lambda: runtime.inspect_activation(session_id="session"),
            lambda view: view.state == "absent",
        )
    elif residency == "restarted":
        await runtime.close()
        runtime, _ = await make_runtime(provider, extensions=(external_tool,))
        await start_runtime(runtime)

    duplicate = await runtime.submit_event(original_input)
    assert not duplicate.created
    with pytest.raises(ValueError):
        await runtime.submit_event(limit)
    for _ in range(2):
        await runtime.activate(session_id="session")
        await runtime.run(session_id="session")
    assert (await runtime.restore(session_id="session")).history == stopped.history
    assert len(provider.requests) == 1

    if input_kind == "resume":
        incoming = ResumeRequestedEvent(session_id="session", event_id="next")
    elif input_kind == "prompt":
        incoming = UserInputEvent(session_id="session", event_id="next", content="More guidance")
    else:
        incoming = ExternalInputEvent(
            session_id="session", event_id="next", source="builder", name="changed", value={}
        )
    await runtime.submit_event(incoming)
    continued = await at_limit(runtime, 2)
    notifications = [
        event for event in continued.history if isinstance(event, TurnLimitReachedEvent)
    ]
    assert len({event.turn_id for event in notifications}) == 2
    assert all(event.limit == event.operations == 1 for event in notifications)
    tool = next(call for call in continued.calls.values() if call.request.kind == "tool")
    assert tool.start is not None and tool.result is None
    assert len(provider.requests) == 1
    assert not (await runtime.submit_event(incoming)).created
    await runtime.run(session_id="session")
    assert (await runtime.restore(session_id="session")).history == continued.history


@pytest.mark.requirement("RUN-006", "RUN-011", "SES-004")
@pytest.mark.diagram("harness/runtime/session-activation.sequence:limit")
@pytest.mark.parametrize("interruption", ["before", "after"])
async def test_limit_commit_interruption_cannot_duplicate_notice_or_reset_budget(
    make_runtime, make_store, store_proxy, start_runtime, external_tool, interruption
):
    """Given interruption at the limit commit, when restored, then finish the same stopped turn."""
    from duraagent.harness.domain import ResumeRequestedEvent, TurnLimitReachedEvent

    class InterruptedLimit(store_proxy):
        async def append(self, **kwargs):
            exhausted = any(isinstance(event, TurnLimitReachedEvent) for event in kwargs["events"])
            if exhausted and interruption == "before":
                raise asyncio.CancelledError
            result = await super().append(**kwargs)
            if exhausted:
                raise asyncio.CancelledError
            return result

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
    previous, _ = await make_runtime(
        provider,
        extensions=(external_tool,),
        config=SessionChoices(model=MOCK_MODEL, max_operations_per_run=1),
        store=InterruptedLimit(make_store()),
    )
    await previous.submit_message(session_id="session", content="Work")
    with pytest.raises(asyncio.CancelledError):
        await previous.run(session_id="session")
    persisted = await previous.restore(session_id="session")
    prior_notices = [
        event for event in persisted.history if isinstance(event, TurnLimitReachedEvent)
    ]
    no_execution = MockModelProvider([])
    runtime, _ = await make_runtime(no_execution, extensions=(external_tool,))
    await runtime.run(session_id="session")
    await start_runtime(runtime)
    await runtime.run(session_id="session")
    restored = await runtime.restore(session_id="session")
    notices = [event for event in restored.history if isinstance(event, TurnLimitReachedEvent)]
    assert len(notices) == 1 and notices[0].operations == notices[0].limit == 1
    if prior_notices:
        assert notices == prior_notices
    assert not any(
        call.request.kind == "tool" and call.start is not None for call in restored.calls.values()
    )
    assert len(provider.requests) == 1 and no_execution.requests == []
    await runtime.submit_event(ResumeRequestedEvent(session_id="session"))
    continued = await at_limit(runtime, 2)
    assert any(call.start is not None for call in continued.calls.values())


@pytest.mark.requirement("RUN-001", "RUN-011", "RUN-012", "SES-004")
@pytest.mark.diagram(
    "harness/runtime/session-activation.sequence:restart",
    "harness/execution/execution-recovery.activity:replay",
)
@pytest.mark.parametrize("restart", [False, True])
async def test_lost_admission_ack_cannot_lose_automatic_activation(
    make_runtime, make_store, store_proxy, start_runtime, restart
):
    """Given input persisted before caller interruption, when discovered, then process it once."""

    class LostAcknowledgement(store_proxy):
        async def enqueue(self, **kwargs):
            admission = await self.store.enqueue(**kwargs)
            if kwargs["item"].event_id == "lost":
                raise asyncio.CancelledError
            return admission

    store = LostAcknowledgement(make_store())
    provider = MockModelProvider([response()])
    runtime, _ = await make_runtime(provider, store=store)
    await runtime.create_session(session_id="session")
    if not restart:
        await start_runtime(runtime)
    with pytest.raises(asyncio.CancelledError):
        await runtime.submit_event(
            UserInputEvent(session_id="session", event_id="lost", content="Work")
        )
    if restart:
        runtime, _ = await make_runtime(provider)
        await start_runtime(runtime)
    result = await finished(runtime)
    assert sum(event.event_id == "lost" for event in result.history) == 1
    assert len(provider.requests) == 1


@pytest.mark.requirement("RUN-002", "RUN-006", "RUN-011", "EVT-003")
@pytest.mark.diagram(
    "harness/runtime/session-activation.sequence:processing",
    "harness/runtime/session-activation.sequence:limit",
)
@pytest.mark.parametrize("arrival", ["before", "after"])
async def test_arrival_racing_with_turn_limit_preserves_next_turn_eligibility(
    make_runtime, make_store, store_proxy, start_runtime, arrival
):
    """Given input racing the limit commit, when the old turn ends, then newer input still runs."""
    from duraagent.harness.domain import TurnLimitReachedEvent

    class ArrivingEvent(store_proxy):
        injected = False

        async def inject(self):
            self.injected = True
            await self.store.enqueue(
                session_id="session",
                item=UserInputEvent(session_id="session", event_id="late", content="Second"),
            )

        async def append(self, **kwargs):
            inject = not self.injected and any(
                isinstance(event, ModelResultEvent) for event in kwargs["events"]
            )
            if inject and arrival == "before":
                await self.inject()
            result = await super().append(**kwargs)
            if inject and arrival == "after":
                await self.inject()
            return result

    provider = MockModelProvider([response("first"), response("second")])
    store = ArrivingEvent(make_store())
    runtime, _ = await make_runtime(
        provider, store=store, config=SessionChoices(model=MOCK_MODEL, max_operations_per_run=1)
    )
    await runtime.create_session(session_id="session")
    await start_runtime(runtime)
    await runtime.submit_event(UserInputEvent(session_id="session", content="First"))
    session = await finished(runtime, results=2)
    assert store.injected and len(provider.requests) == 2
    assert any(event.event_id == "late" for event in session.history)
    assert await store.pending_inputs(session_id="session") == ()
    await eventually(
        lambda: runtime.inspect_activation(session_id="session"),
        lambda view: view.state == "idle",
    )
    assert (
        sum(
            isinstance(event, TurnLimitReachedEvent)
            for event in (await runtime.restore(session_id="session")).history
        )
        == 2
    )


@pytest.mark.requirement("RUN-005", "RUN-011")
@pytest.mark.diagram("harness/runtime/session-activation.sequence:lease")
async def test_duplicate_activation_across_runtimes_has_one_effective_owner(
    make_runtime, start_runtime
):
    """Given concurrent activations, when one Session is running, then execute its work once."""
    entered, release = asyncio.Event(), asyncio.Event()
    delegate = MockModelProvider([response()])
    calls = []

    class HeldProvider(MockModelProvider):
        async def complete(self, model_input, *, session_id, call_id):
            calls.append(call_id)
            entered.set()
            await release.wait()
            return await delegate.complete(model_input, session_id=session_id, call_id=call_id)

    provider = HeldProvider([])
    first, _ = await make_runtime(provider)
    second, _ = await make_runtime(provider)
    await first.create_session(session_id="session")
    await start_runtime(first)
    await start_runtime(second)
    try:
        await first.submit_event(UserInputEvent(session_id="session", content="Work"))
        await asyncio.wait_for(entered.wait(), timeout=10)
        await asyncio.gather(
            *(runtime.activate(session_id="session") for runtime in (first, second, first, second))
        )
        assert len(calls) == 1
    finally:
        release.set()
    await finished(second)
    assert len(calls) == 1 and len(delegate.requests) == 1


@pytest.mark.requirement("RUN-011", "RUN-012")
@pytest.mark.diagram(
    "harness/runtime/session-activation.sequence:idle",
    "harness/runtime/session-activation.sequence:idle-retention",
    "harness/runtime/session-activation.sequence:reclaim-race",
)
@pytest.mark.parametrize("race_expiry", [False, True])
async def test_idle_instance_is_reused_or_restored_without_losing_arriving_input(
    make_runtime, start_runtime, storage_clock, race_expiry
):
    """Given idle execution, when input races expiry, then preserve history and finish new work."""
    provider = MockModelProvider([response("first"), response("second")])
    runtime, _ = await make_runtime(provider)
    await runtime.create_session(session_id="session")
    await start_runtime(runtime, idle_retention=0.1)
    await runtime.submit_event(UserInputEvent(session_id="session", content="First"))
    first = await finished(runtime)
    idle = await eventually(
        lambda: runtime.inspect_activation(session_id="session"),
        lambda view: view.state == "idle",
    )
    assert idle.activation_id is not None
    if race_expiry:
        storage_clock.current += timedelta(seconds=0.2)
    await runtime.submit_event(UserInputEvent(session_id="session", content="Second"))
    second = await finished(runtime, results=2)
    assert second.history[: len(first.history)] == first.history
    retained = await eventually(
        lambda: runtime.inspect_activation(session_id="session"),
        lambda view: view.state == "idle",
    )
    if not race_expiry:
        assert retained.activation_id == idle.activation_id
    storage_clock.current += timedelta(seconds=0.2)
    absent = await eventually(
        lambda: runtime.inspect_activation(session_id="session"),
        lambda view: view.state == "absent",
    )
    assert absent.activation_id is None
    assert (await runtime.restore(session_id="session")).history == second.history
    assert (await runtime.inspect_activation(session_id="session")).state == "absent"
    assert len(provider.requests) == 2


@pytest.mark.requirement("EVT-003", "RUN-006", "RUN-007", "RUN-011", "RUN-012")
@pytest.mark.diagram("harness/runtime/session-activation.sequence:idle")
async def test_tool_report_event_reactivates_evicted_external_wait(
    make_runtime, start_runtime, storage_clock, external_tool
):
    """Given an evicted capped turn, when its result arrives, then resume the same start."""
    from duraagent.harness.domain import ToolReportedEvent

    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(ModelToolCall(tool_call_id="external", name="external", arguments={}),),
            ),
            response(),
        ]
    )
    runtime, store = await make_runtime(
        provider,
        extensions=(external_tool,),
        config=SessionChoices(model=MOCK_MODEL, max_operations_per_run=2),
    )
    await runtime.create_session(session_id="session")
    await start_runtime(runtime, idle_retention=0.1)
    await runtime.submit_event(UserInputEvent(session_id="session", content="Work"))
    pending = await at_limit(runtime, 1)
    tool = next(
        call
        for call in pending.calls.values()
        if call.request.kind == "tool" and not call.finished and call.start is not None
    )
    original_instance = await eventually(
        lambda: runtime.inspect_activation(session_id="session"),
        lambda view: view.state == "idle",
    )
    storage_clock.current += timedelta(seconds=0.2)
    await eventually(
        lambda: runtime.inspect_activation(session_id="session"),
        lambda view: view.state == "absent",
    )
    assert len(provider.requests) == 1
    await runtime.submit_event(
        ToolReportedEvent(
            session_id="session",
            event_id="receipt",
            report=ToolResponse(
                session_id="session",
                call_id=tool.request.call_id,
                result="answer",
            ),
        )
    )
    result = await finished(runtime, results=2)
    from duraagent.harness.domain import CallStartedEvent, ToolResultEvent

    assert [
        event
        for event in result.history
        if isinstance(event, CallStartedEvent) and event.call_id == tool.request.call_id
    ] == [tool.start]
    assert (
        next(
            event
            for event in result.history
            if isinstance(event, ToolResultEvent) and event.call_id == tool.request.call_id
        ).result
        == "answer"
    )
    assert result.quiescent and result.calls == {}
    assert await store.pending_inputs(session_id="session") == ()
    resumed_instance = await eventually(
        lambda: runtime.inspect_activation(session_id="session"),
        lambda view: view.state == "idle",
    )
    assert resumed_instance.activation_id != original_instance.activation_id


@pytest.mark.requirement("EVT-003", "SES-004", "SES-005", "MOD-001", "RUN-001", "RUN-011")
@pytest.mark.diagram(
    "harness/domain/session-progress.activity:input",
    "harness/runtime/session-activation.sequence:admission",
)
async def test_external_input_wakes_session_projects_model_input_and_settles_quiescent(
    make_runtime, start_runtime
):
    """Given an external event, when admitted, then wake Session, project ModelInput, and settle."""
    from duraagent.harness.domain import ExternalInputEvent, ModelResultEvent, Session

    provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content="Build acknowledged")]
    )
    runtime, store = await make_runtime(provider)
    await runtime.create_session(session_id="session")
    event = ExternalInputEvent(
        session_id="session",
        event_id="build",
        source="builder",
        name="finished",
        value={"ok": True},
    )
    admission = await runtime.submit_event(event)
    assert admission.item == event
    assert await store.pending_inputs(session_id="session") == (event,)
    pending_session = await runtime.restore(session_id="session")
    assert event in pending_session.history and not pending_session.quiescent
    await start_runtime(runtime)
    settled = await eventually(
        lambda: runtime.restore(session_id="session"),
        lambda session: (
            session.quiescent
            and any(isinstance(item, ModelResultEvent) for item in session.history)
        ),
    )
    assert event in settled.history and settled.calls == {}
    assert await store.pending_inputs(session_id="session") == ()
    assert len(provider.requests) == 1
    assert provider.requests[0].events == (event,)
    assert not isinstance(provider.requests[0].events[0], UserInputEvent)
    replayed = Session.replay(settled.history)
    assert replayed.quiescent and replayed.calls == {} and replayed.history == settled.history


@pytest.mark.requirement(
    "EVT-003", "SES-004", "SES-005", "MOD-001", "RUN-001", "RUN-011", "RUN-012"
)
@pytest.mark.diagram(
    "harness/runtime/session-activation.sequence:restart",
    "harness/domain/session-progress.activity:input",
)
async def test_external_input_recovers_after_restart_with_replay_equivalence(
    make_runtime, start_runtime
):
    """Given an external event admitted before restart, when restarted, then process and settle."""
    from duraagent.harness.domain import ExternalInputEvent, ModelResultEvent, Session

    event = ExternalInputEvent(
        session_id="session",
        event_id="webhook-1",
        source="webhook",
        name="pr.merged",
        value={"pr": 42},
    )
    first_runtime, _ = await make_runtime(MockModelProvider([]))
    await first_runtime.create_session(session_id="session")
    await first_runtime.submit_event(event)
    await first_runtime.close()

    provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content="Merged handled")]
    )
    restarted, store = await make_runtime(provider)
    await start_runtime(restarted)
    settled = await eventually(
        lambda: restarted.restore(session_id="session"),
        lambda session: (
            session.quiescent
            and any(isinstance(item, ModelResultEvent) for item in session.history)
        ),
    )
    assert settled.calls == {} and await store.pending_inputs(session_id="session") == ()
    assert len(provider.requests) == 1 and provider.requests[0].events == (event,)
    replayed = Session.replay(settled.history)
    assert replayed.quiescent and replayed.history == settled.history


@pytest.mark.requirement("RUN-003", "RUN-006", "RUN-011")
@pytest.mark.diagram(
    "harness/runtime/session-activation.sequence:activation",
    "harness/execution/session-execution.activity:progress",
    "harness/execution/session-execution.activity:selection",
)
async def test_startup_recovers_remaining_turn_budget_even_when_inbox_is_empty(
    make_runtime, make_store, store_proxy, start_runtime, external_tool
):
    """Given an interrupted turn, when restarted, then preserve its remaining budget."""
    from duraagent.harness.domain import TurnLimitReachedEvent

    class InterruptedTurn(store_proxy):
        async def append(self, **kwargs):
            result = await super().append(**kwargs)
            if any(isinstance(event, ModelResultEvent) for event in kwargs["events"]):
                raise asyncio.CancelledError
            return result

    proposal = ModelResponse(
        session_id="template",
        call_id="template",
        content="",
        tool_calls=(ModelToolCall(tool_call_id="external", name="external", arguments={}),),
    )
    previous, store = await make_runtime(
        MockModelProvider([proposal]),
        extensions=(external_tool,),
        config=SessionChoices(model=MOCK_MODEL, max_operations_per_run=2),
        store=InterruptedTurn(make_store()),
    )
    await previous.submit_message(session_id="session", content="Work")
    with pytest.raises(asyncio.CancelledError):
        await previous.run(session_id="session")
    persisted = await previous.restore(session_id="session")
    assert any(isinstance(event, ModelResultEvent) for event in persisted.history)
    assert not any(
        call.request.kind == "tool" and call.start is not None for call in persisted.calls.values()
    )
    assert await store.pending_inputs(session_id="session") == ()
    resumed, _ = await make_runtime(MockModelProvider([]), extensions=(external_tool,))
    await start_runtime(resumed)
    pending = await eventually(
        lambda: resumed.restore(session_id="session"),
        lambda session: any(isinstance(event, TurnLimitReachedEvent) for event in session.history),
    )
    assert pending.history[: len(persisted.history)] == persisted.history
    assert len(pending.calls) == 2
    assert any(
        call.request.kind == "tool" and call.start is not None for call in pending.calls.values()
    )
    notifications = [event for event in pending.history if isinstance(event, TurnLimitReachedEvent)]
    assert len(notifications) == 1
    assert notifications[0].operations == notifications[0].limit == 2


@pytest.mark.requirement("EVT-003", "RUN-001")
async def test_event_ingress_cannot_inject_a_final_result(make_runtime, external_tool):
    """Given a caller-supplied domain completion, when submitted as input, then reject injection."""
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
    runtime, store = await make_runtime(provider, extensions=(external_tool,))
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    tool = session.active_call
    forged = session.accept(
        ToolResponse(
            session_id="session",
            call_id=tool.request.call_id,
            result="forged",
            received_at=store.now(),
        ).final_result()
    ).history[-1]
    with pytest.raises(ValueError):
        await runtime.submit_event(forged)
    assert (await runtime.restore(session_id="session")).history == session.history
    assert await store.pending_inputs(session_id="session") == ()


@pytest.mark.requirement("EVT-003", "RUN-002", "RUN-003", "RUN-011")
@pytest.mark.diagram(
    "harness/execution/call-execution.activity:report",
    "harness/runtime/session-activation.sequence:processing",
)
async def test_model_output_is_a_durable_input_event_until_atomic_final_commit(
    make_runtime, make_store, store_proxy, start_runtime
):
    """Given final commitment failure, when restarted, then consume the original report event."""
    from duraagent.harness.domain import ModelReportedEvent

    class FailedFinalCommit(store_proxy):
        async def append(self, **kwargs):
            if any(isinstance(event, ModelResultEvent) for event in kwargs["events"]):
                raise RuntimeError("final commit unavailable")
            return await super().append(**kwargs)

    store = FailedFinalCommit(make_store())
    provider = MockModelProvider([response("original")])
    runtime, _ = await make_runtime(provider, store=store)
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(RuntimeError, match="final commit unavailable"):
        await runtime.run(session_id="session")
    pending = await store.pending_inputs(session_id="session")
    reports = [event for event in pending if isinstance(event, ModelReportedEvent)]
    assert len(reports) == 1 and reports[0].report.content == "original"
    received = await runtime.restore(session_id="session")
    assert received.active_call.result is None and reports[0] in received.history
    no_execution = MockModelProvider([])
    resumed, _ = await make_runtime(no_execution)
    await start_runtime(resumed)
    result = await finished(resumed)
    assert result.history[-1].content == "original"
    assert sum(event.event_id == reports[0].event_id for event in result.history) == 1
    assert await store.pending_inputs(session_id="session") == ()
    retry = await resumed.submit_event(reports[0])
    assert not retry.created and retry.item == reports[0]
    assert len(provider.requests) == 1 and no_execution.requests == []


@pytest.mark.requirement("RUN-006", "RUN-011")
async def test_background_failure_is_visible_without_stopping_other_sessions(
    make_runtime, start_runtime, caplog
):
    """Given provider failure, when automatically processed, then report and isolate it."""
    provider = MockModelProvider([RuntimeError("provider rejected work"), response()])
    runtime, _ = await make_runtime(provider)
    await runtime.create_session(session_id="failed")
    await runtime.create_session(session_id="healthy")
    await start_runtime(runtime)
    await runtime.submit_event(UserInputEvent(session_id="failed", content="First"))
    failure = await finished(runtime, session_id="failed")
    assert failure.history[-1].outcome == "failed"
    await eventually(
        lambda: runtime.inspect_activation(session_id="failed"),
        lambda view: view.state == "idle",
    )
    assert any(
        record.levelname == "ERROR"
        and "provider rejected work" in (record.getMessage() + str(record.exc_info))
        for record in caplog.records
    )
    await runtime.submit_event(UserInputEvent(session_id="healthy", content="Second"))
    success = await finished(runtime, session_id="healthy")
    assert success.history[-1].content == "done"
