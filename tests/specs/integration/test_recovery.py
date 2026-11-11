import asyncio
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import ClassVar

import pytest

from duraagent.harness.domain import (
    CallStartedEvent,
    ContributedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelToolCall,
    SessionChoices,
    ToolCallRequestEvent,
    ToolReportedEvent,
    ToolResponse,
    ToolResultEvent,
)
from duraagent.harness.extensions.api import BoundTool, CallContributions, Extension, ToolDefinition
from duraagent.harness.runtime import (
    Continue,
    ModelResponse,
    RunLeaseLostError,
    ToolResultSpec,
)
from duraagent.harness.testing import MockModelProvider


@dataclass(frozen=True)
class ValueArguments:
    value: str


def tool_extension(*, handler=None, expires_at=None):

    async def prepare(arguments):
        return ToolResultSpec(
            result_schema={"type": "integer"},
            expires_at=expires_at,
        )

    return Extension(
        id="tools",
        version="1",
        tools=(
            BoundTool(
                definition=ToolDefinition(
                    name="write",
                    description="Write value",
                    input_schema={
                        "type": "object",
                        "properties": {"value": {"type": "string"}},
                        "required": ["value"],
                        "additionalProperties": False,
                    },
                ),
                arguments_type=ValueArguments,
                handler=handler,
                prepare=prepare,
            ),
        ),
    )


def model_result(*, tool=False, stop_reason=None):
    return ModelResponse(
        session_id="template",
        call_id="template",
        content="" if tool else "done",
        stop_reason=stop_reason,
        tool_calls=(ModelToolCall(tool_call_id="write-1", name="write", arguments={"value": "a"}),)
        if tool
        else (),
    )


class Gate:
    id = "gate"
    version = "1"
    phases = ("before",)
    binding: ClassVar[dict[str, object]] = {}

    def __init__(self):
        self.calls = []

    async def intercept(self, session, call_id, point, *, report=None):
        self.calls.append(call_id)
        return Continue()


@pytest.mark.spec("RUN-002", "RUN-003", "EXT-009", "SES-004")
@pytest.mark.mechanism("SessionExecution", "RuntimeStore", "StagedResult", "Report")
@pytest.mark.diagram(
    "harness/execution/contracts.class:commit",
    "harness/execution/call-execution.activity:report",
    "harness/execution/call-execution.activity:after",
    "harness/execution/call-execution.activity:final",
    "harness/execution/call-execution.activity:observe",
    "harness/execution/execution-recovery.activity:replay",
    "harness/execution/execution-recovery.activity:completed",
    "harness/execution/execution-recovery.activity:staged-result",
    "harness/execution/call-execution.activity:received",
    "harness/execution/result-commit.sequence:stage",
    "harness/execution/result-commit.sequence:after",
    "harness/execution/result-commit.sequence:commit",
    "harness/execution/result-commit.sequence:acknowledgement",
)
@pytest.mark.parametrize("lost_acknowledgement", [False, True])
async def test_final_commit_is_atomic_and_staged_model_output_is_reused(
    make_runtime, make_store, store_proxy, lost_acknowledgement
):
    """Given staged output, when final append fails, then recovery does not repeat the model."""

    class InterruptedStore(store_proxy):
        staged = False

        async def stage_result(self, **kwargs):
            result = await super().stage_result(**kwargs)
            self.staged = True
            return result

        async def append(self, **kwargs):
            if kwargs.get("consume_result") is not None:
                if lost_acknowledgement:
                    await super().append(**kwargs)
                raise RuntimeError("interrupted final append")
            return await super().append(**kwargs)

    store = InterruptedStore(make_store())
    after_results = []
    published = []
    gate = Gate()

    class Settlement:
        id = "settlement"
        version = "1"
        phases = ("after",)

        @property
        def binding(self):
            return {}

        async def intercept(self, session, call_id, point, *, report=None):
            assert store.staged
            assert session.call(call_id).result is None
            after_results.append(report)
            return Continue(
                events=(
                    ContributedEvent(
                        session_id=session.session_id,
                        call_id=call_id,
                        origin_id=point.origin_id,
                        origin_version=point.origin_version,
                        hook=point.hook,
                        phase=point.phase,
                        name="settled",
                        value={"units": 1},
                    ),
                )
            )

    async def observe(envelope, call_next):
        published.append(envelope.event.event_id)
        return await call_next(envelope)

    extensions = (
        Extension(
            id="settlement",
            version="1",
            model_call=CallContributions(interceptors=(gate, Settlement())),
        ),
        Extension(id="observe", version="1", bind_to_session=False, event_commit=(observe,)),
    )
    provider = MockModelProvider([model_result()])
    runtime, _ = await make_runtime(provider, extensions=extensions, store=store)
    await runtime.submit_message(session_id="session", content="Work")
    if lost_acknowledgement:
        await runtime.run(session_id="session")
    else:
        with pytest.raises(RuntimeError, match="interrupted final append"):
            await runtime.run(session_id="session")
    before = await runtime.restore(session_id="session")
    assert len(provider.requests) == 1
    results = [event for event in before.history if isinstance(event, ModelResultEvent)]
    events = [event for event in before.history if isinstance(event, ContributedEvent)]
    assert len(results) == len(events) == int(lost_acknowledgement)
    if not lost_acknowledgement:
        assert before.active_call.result is None
    resumed_provider = MockModelProvider([])
    resumed, _ = await make_runtime(resumed_provider, extensions=extensions)
    observed_before = list(published)
    assert (await resumed.restore(session_id="session")).history == before.history
    assert published == observed_before
    await resumed.run(session_id="session")
    finished = await resumed.restore(session_id="session")
    assert resumed_provider.requests == []
    assert len([event for event in finished.history if isinstance(event, ModelResultEvent)]) == 1
    assert len([event for event in finished.history if isinstance(event, ContributedEvent)]) == 1
    assert finished.history[-1].content == after_results[0].content
    assert finished.history[-1].call_id == after_results[0].call_id
    assert finished.active_call is None
    await resumed.run(session_id="session")
    assert (await resumed.restore(session_id="session")).history == finished.history
    assert len(gate.calls) == 1


@pytest.mark.spec("RUN-003", "RUN-004", "RUN-010", "CAL-005")
@pytest.mark.mechanism("SessionExecution", "ToolExecutions", "ToolExecution")
@pytest.mark.diagram(
    "harness/execution/contracts.class:recovery",
    "harness/execution/call-execution.activity:delivery",
    "harness/execution/call-execution.activity:effect",
    "harness/execution/execution-recovery.activity:ledger-result",
    "harness/execution/execution-recovery.activity:recovery",
    "harness/execution/session-execution.activity:suspend",
    "harness/execution/call-execution.activity:pending",
)
@pytest.mark.parametrize("result_recorded", [False, True])
async def test_interrupted_tool_effect_recovers_from_evidence_without_domain_confirmation(
    make_runtime, make_store, store_proxy, result_recorded
):
    """Given a lost reply, when resumed, then reuse evidence or retry the same execution ID."""

    class InterruptedStore(store_proxy):
        async def complete_tool_call(self, **kwargs):
            result = await super().complete_tool_call(**kwargs)
            if result_recorded:
                raise asyncio.CancelledError
            return result

    store = InterruptedStore(make_store())
    effects = []
    invocations = []
    external_results = {}

    async def identify(session, call_id, point, call_next):
        assert call_id == session.call(call_id).start.call_id
        invocations.append(call_id)
        return await call_next()

    async def write(arguments, *, session_id, call_id):
        history = await store.read_history(session_id="session")
        assert isinstance(history[-1].event, CallStartedEvent)
        assert call_id == invocations[-1]
        if call_id not in external_results:
            effects.append(arguments.value)
            external_results[call_id] = 7
            if not result_recorded:
                raise asyncio.CancelledError
        return external_results[call_id]

    extensions = (
        tool_extension(handler=write),
        Extension(id="identity", version="1", tool_call=CallContributions(wrappers=(identify,))),
    )
    first_provider = MockModelProvider([model_result(tool=True)])
    runtime, _ = await make_runtime(first_provider, extensions=extensions, store=store)
    await runtime.submit_message(session_id="session", content="Write")
    with pytest.raises(asyncio.CancelledError):
        await runtime.run(session_id="session")
    assert effects == ["a"]
    provider = MockModelProvider([model_result()])
    resumed, _ = await make_runtime(provider, extensions=extensions)
    await resumed.run(session_id="session")
    finished = await resumed.restore(session_id="session")
    completed_tool = next(event for event in finished.history if isinstance(event, ToolResultEvent))
    assert completed_tool.result == 7
    assert effects == ["a"] and len(provider.requests) == 1
    assert len(set(invocations)) == 1
    assert len(invocations) == (1 if result_recorded else 2)
    assert finished.active_call is None


@pytest.mark.spec("RUN-005")
@pytest.mark.diagram(
    "harness/runtime/session-activation.sequence:lease",
    "harness/runtime/session-activation.sequence:release",
)
async def test_other_worker_cannot_advance_a_leased_session(make_runtime):
    """Given an active lease, when another worker runs, then it cannot invoke the Provider."""
    provider = MockModelProvider([model_result()])
    runtime, store = await make_runtime(provider)
    await runtime.submit_message(session_id="session", content="Work")
    assert await store.acquire_run(session_id="session", owner="worker", lease_seconds=60)
    assert await runtime.run(session_id="session") is None
    assert provider.requests == []
    await store.release_run(session_id="session", owner="worker")
    await runtime.run(session_id="session")
    assert len(provider.requests) == 1


@pytest.mark.spec("RUN-005")
@pytest.mark.diagram("harness/execution/call-execution.activity:claim")
async def test_expired_owner_cannot_append_or_claim_after_takeover(
    make_store, tool_session, storage_clock, persist_history
):
    """Given lease takeover, when the former owner writes or claims, then fencing rejects it."""
    session, request, dispatch = tool_session
    store = make_store("fencing")
    await persist_history(store, session.history, owner="old", lease_seconds=10)
    storage_clock.current += timedelta(seconds=11)
    assert await store.acquire_run(session_id="session", owner="new", lease_seconds=10)
    before = await store.read_history(session_id="session")
    with pytest.raises(RunLeaseLostError):
        await store.append(
            session_id="session",
            owner="old",
            lease_seconds=10,
            expected_next_index=len(before),
            events=(dispatch,),
        )
    with pytest.raises(RunLeaseLostError):
        await store.claim_tool_call(session_id="session", request=request, owner="old")
    assert await store.read_history(session_id="session") == before
    await store.append(
        session_id="session",
        owner="new",
        lease_seconds=10,
        expected_next_index=len(before),
        events=(dispatch,),
    )
    assert (
        await store.claim_tool_call(session_id="session", request=request, owner="new")
    ).state == "claimed"
    await store.release_run(session_id="session", owner="new")


@pytest.mark.spec("RUN-006")
async def test_operation_bound_splits_an_interaction_without_losing_work(make_runtime):
    """Given a one-operation bound, when explicitly resumed, then advance one turn at a time."""
    from duraagent.harness.domain import ResumeRequestedEvent, TurnLimitReachedEvent

    effects = []

    async def write(arguments, *, session_id, call_id):
        effects.append(arguments.value)
        return 7

    provider = MockModelProvider([model_result(tool=True), model_result()])
    runtime, _ = await make_runtime(
        provider,
        extensions=(tool_extension(handler=write),),
        config=SessionChoices(max_operations_per_run=1),
    )
    await runtime.submit_message(session_id="session", content="Write")
    await runtime.run(session_id="session")
    assert len(provider.requests) == 1 and effects == []
    stopped = await runtime.restore(session_id="session")
    assert isinstance(stopped.next_request(), ToolCallRequestEvent)
    await runtime.run(session_id="session")
    assert (await runtime.restore(session_id="session")).history == stopped.history
    await runtime.submit_event(ResumeRequestedEvent(session_id="session"))
    await runtime.run(session_id="session")
    assert effects == ["a"] and len(provider.requests) == 1
    assert isinstance(
        (await runtime.restore(session_id="session")).next_request(), ModelCallRequestEvent
    )
    await runtime.submit_event(ResumeRequestedEvent(session_id="session"))
    await runtime.run(session_id="session")
    assert len(provider.requests) == 2 and effects == ["a"]
    finished = await runtime.restore(session_id="session")
    assert finished.calls == {} and finished.quiescent and finished.next_request() is None
    assert (
        sum(
            isinstance(event, ModelCallRequestEvent | ToolCallRequestEvent)
            for event in finished.history
        )
        == 3
    )
    assert sum(isinstance(event, TurnLimitReachedEvent) for event in finished.history) == 3
    assert all(
        not isinstance(event, (ResumeRequestedEvent, TurnLimitReachedEvent))
        for request in provider.requests
        for event in request.events
    )


@pytest.mark.spec("RUN-007")
@pytest.mark.diagram(
    "harness/execution/call-execution.activity:receipt",
    "harness/execution/session-execution.activity:suspend",
)
@pytest.mark.parametrize("arrives_late", [False, True])
async def test_reply_receipt_time_not_resume_time_decides_expiry(
    make_runtime, storage_clock, arrives_late
):
    """Given dispatch expiry, when receipt and resume straddle it, then receipt time wins."""
    expires = storage_clock.current + timedelta(seconds=10)
    extensions = (tool_extension(expires_at=expires),)
    runtime, _ = await make_runtime(
        MockModelProvider([model_result(tool=True)]), extensions=extensions
    )
    await runtime.submit_message(session_id="session", content="Write")
    await runtime.run(session_id="session")
    dispatch = (await runtime.restore(session_id="session")).active_call.start
    reply = dict(
        session_id="session",
        call_id=dispatch.call_id,
        result=7,
    )
    if arrives_late:
        storage_clock.current = expires
        with pytest.raises(ValueError):
            await runtime.submit_tool_result(**reply)
    else:
        accepted = await runtime.submit_tool_result(**reply)
        assert accepted.created and accepted.item.report.received_at == storage_clock.current
        duplicate = await runtime.submit_tool_result(**reply)
        assert not duplicate.created and duplicate.item == accepted.item
        with pytest.raises(ValueError):
            await runtime.submit_tool_result(**reply | {"result": 8})
    storage_clock.current = expires + timedelta(seconds=1)
    resumed, _ = await make_runtime(MockModelProvider([model_result()]), extensions=extensions)
    await resumed.run(session_id="session")
    session = await resumed.restore(session_id="session")
    result = next(
        event
        for event in session.history
        if isinstance(event, ToolResultEvent) and event.call_id == dispatch.call_id
    )
    assert result.outcome == ("failed" if arrives_late else "succeeded")
    if not arrives_late:
        assert result.result == 7
        assert not (await resumed.submit_tool_result(**reply)).created


@pytest.mark.spec("RUN-007")
@pytest.mark.diagram("harness/execution/call-execution.activity:receipt")
@pytest.mark.parametrize("fault", ["start-event", "wrong-call", "wrong-schema"])
async def test_invalid_reply_does_not_consume_the_live_dispatch(make_runtime, storage_clock, fault):
    """Given a pending dispatch, when a reply is invalid, then a valid reply remains possible."""
    expires = storage_clock.current + timedelta(seconds=10)
    runtime, store = await make_runtime(
        MockModelProvider([model_result(tool=True)]),
        extensions=(tool_extension(expires_at=expires),),
    )
    await runtime.submit_message(session_id="session", content="Write")
    await runtime.run(session_id="session")
    dispatch = (await runtime.restore(session_id="session")).active_call.start
    fields = dict(
        session_id="session",
        call_id=dispatch.call_id,
        result=7,
    )
    changed = {
        "start-event": {"call_id": dispatch.event_id},
        "wrong-call": {"call_id": "wrong"},
        "wrong-schema": {"result": "not integer"},
    }[fault]
    snapshot = await store.read_snapshot(session_id="session")
    activation = await runtime.inspect_activation(session_id="session")
    readiness = await store.pending_sessions()
    with pytest.raises(ValueError):
        await runtime.submit_tool_result(**fields | changed)
    assert await store.read_snapshot(session_id="session") == snapshot
    assert await runtime.inspect_activation(session_id="session") == activation
    assert await store.pending_sessions() == readiness
    assert await store.read_response(session_id="session", call_id=dispatch.call_id) is None
    assert (await runtime.submit_tool_result(**fields)).created
    assert not any(
        isinstance(event, ToolResultEvent)
        for event in (await runtime.restore(session_id="session")).history
    )


@pytest.mark.spec("RUN-007", "RUN-010", "CAL-003")
async def test_receipt_lookup_preserves_session_scope_for_equal_call_ids(
    make_store, tool_session, persist_history
):
    """Given equal Call IDs across Sessions, when receipts arrive, then keep reports separate."""
    session, request, start = tool_session
    store = make_store()
    for identity in ("left", "right"):
        history = tuple(replace(event, session_id=identity) for event in (*session.history, start))
        await persist_history(store, history)
    reports = {}
    for identity, value in (("left", 7), ("right", 8)):
        assert await store.read_response(session_id=identity, call_id=request.call_id) is None
        admitted = await store.enqueue(
            session_id=identity,
            item=ToolReportedEvent(
                session_id=identity,
                report=ToolResponse(session_id=identity, call_id=request.call_id, result=value),
            ),
        )
        reports[identity] = admitted.item.report
    for identity, report in reports.items():
        assert await store.read_response(session_id=identity, call_id=request.call_id) == report
        assert await store.read_response(session_id=identity, call_id=start.event_id) is None
        await store.release_run(session_id=identity, owner="worker")
    assert reports["left"].result != reports["right"].result


@pytest.mark.spec("RUN-007")
@pytest.mark.parametrize("arrives_late", [False, True])
async def test_consumer_timestamp_cannot_override_store_receipt_time(
    make_runtime, storage_clock, arrives_late
):
    """Given a forged timestamp, when accepting a reply, then store time is authoritative."""
    from duraagent.harness.domain import ToolReportedEvent

    original_time = storage_clock.current
    expires = original_time + timedelta(seconds=10)
    runtime, store = await make_runtime(
        MockModelProvider([model_result(tool=True)]),
        extensions=(tool_extension(expires_at=expires),),
    )
    await runtime.submit_message(session_id="session", content="Write")
    await runtime.run(session_id="session")
    dispatch = (await runtime.restore(session_id="session")).active_call.start
    forged = ToolResponse(
        session_id="session",
        call_id=dispatch.call_id,
        outcome="succeeded",
        result=7,
        received_at=original_time if arrives_late else expires + timedelta(days=1),
    )
    event = ToolReportedEvent(session_id="session", report=forged)
    if arrives_late:
        storage_clock.current = expires
        with pytest.raises(ValueError):
            await store.enqueue(session_id="session", item=event)
        assert await store.read_response(session_id="session", call_id=dispatch.call_id) is None
    else:
        accepted = await store.enqueue(session_id="session", item=event)
        assert accepted.item.report.received_at == original_time


@pytest.mark.spec("RUN-002")
async def test_rejected_acknowledgement_rolls_back_events_and_preserves_staged_output(
    make_store, make_session, start_model, finish_model, altered, persist_history
):
    """Given staged output, when final content disagrees, then the entire commit rolls back."""
    request = ModelCallRequestEvent(session_id="session")
    session = make_session(request, start_model(request))
    store = make_store("atomic")
    await persist_history(store, session.history)
    result = altered(
        finish_model(request),
        {
            "causation_id": request.event_id,
            "correlation_id": "trace",
            "dependencies": (session.history[0].event_id,),
        },
    )
    response = ModelResponse(session_id="session", call_id=request.call_id, content=result.content)
    staged = await store.stage_result(
        session_id="session", owner="worker", lease_seconds=60, response=response
    )
    event = ContributedEvent(
        session_id="session",
        call_id=request.call_id,
        origin_id="policy",
        origin_version="1",
        hook="model_call",
        phase="after",
        name="settled",
        value={"units": 1},
    )
    before = await store.read_history(session_id="session")
    with pytest.raises(ValueError):
        await store.append(
            session_id="session",
            owner="worker",
            lease_seconds=60,
            expected_next_index=len(before),
            events=(event, altered(result, {"content": "Replacement"})),
            consume_result=staged.result_id,
        )
    assert await store.read_history(session_id="session") == before
    assert (
        await store.staged_result(
            session_id="session", call_id=request.call_id, owner="worker", lease_seconds=60
        )
        == staged
    )
    await store.append(
        session_id="session",
        owner="worker",
        lease_seconds=60,
        expected_next_index=len(before),
        events=(event, result),
        consume_result=staged.result_id,
    )
    assert [entry.event for entry in await store.read_history(session_id="session")][-2:] == [
        event,
        result,
    ]
    assert (
        await store.staged_result(
            session_id="session", call_id=request.call_id, owner="worker", lease_seconds=60
        )
        is None
    )
    await store.release_run(session_id="session", owner="worker")


@pytest.mark.spec("RUN-003", "RUN-004", "RUN-005", "RUN-010")
@pytest.mark.diagram("harness/execution/execution-recovery.activity:recovery")
async def test_interrupted_model_without_staged_output_can_resume_the_same_call(make_runtime):
    """Given an interrupted model without output, when resumed, then reuse the original request."""
    identifiers = []

    async def identify(session, call_id, point, call_next):
        identifiers.append(call_id)
        return await call_next()

    extensions = (
        Extension(id="identity", version="1", model_call=CallContributions(wrappers=(identify,))),
    )

    class InterruptedProvider:
        async def complete(self, model_input, *, session_id, call_id):
            raise asyncio.CancelledError

    runtime, _ = await make_runtime(InterruptedProvider(), extensions=extensions)
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(asyncio.CancelledError):
        await runtime.run(session_id="session")
    suspended = await runtime.restore(session_id="session")
    original = suspended.active_call.request
    provider = MockModelProvider([model_result()])
    resumed, _ = await make_runtime(provider, extensions=extensions)
    await resumed.run(session_id="session")
    finished = await resumed.restore(session_id="session")
    assert finished.calls == {} and finished.quiescent
    assert original in finished.history
    result = next(event for event in finished.history if isinstance(event, ModelResultEvent))
    assert result.call_id == original.call_id and result.outcome == "succeeded"
    assert len(provider.requests) == 1
    assert len(identifiers) == 2 and identifiers[0] == identifiers[1]
    starts = [event for event in finished.history if isinstance(event, CallStartedEvent)]
    assert len(starts) == 1 and starts[0].call_id == identifiers[0]


@pytest.mark.spec("RUN-003", "RUN-005", "RUN-007", "EXT-008")
@pytest.mark.diagram(
    "harness/execution/execution-recovery.activity:unstarted",
    "harness/execution/call-execution.activity:claim",
    "harness/execution/execution-recovery.activity:external-pending",
    "harness/execution/session-execution.activity:stalled",
)
@pytest.mark.parametrize("phase", ["unassigned", "unclaimed", "external"])
async def test_recovery_distinguishes_unstarted_work_from_a_started_external_call(
    make_runtime, make_store, store_proxy, phase
):
    """Given no effect yet, when recovered, then only eligible local work executes once."""
    effects = []
    gate = Gate()

    async def write(arguments, *, session_id, call_id):
        effects.append(arguments.value)
        return 7

    class InterruptedStore(store_proxy):
        async def append(self, **kwargs):
            start = any(
                isinstance(event, CallStartedEvent) and event.result_spec is not None
                for event in kwargs["events"]
            )
            if start and phase == "unassigned":
                raise asyncio.CancelledError
            result = await super().append(**kwargs)
            if start and phase == "unclaimed":
                raise asyncio.CancelledError
            return result

    extensions = (
        tool_extension(handler=None if phase == "external" else write),
        Extension(id="gate", version="1", tool_call=CallContributions(interceptors=(gate,))),
    )
    initial = MockModelProvider([model_result(tool=True)])
    runtime, _ = await make_runtime(
        initial, extensions=extensions, store=InterruptedStore(make_store())
    )
    await runtime.submit_message(session_id="session", content="Write")
    if phase == "external":
        await runtime.run(session_id="session")
    else:
        with pytest.raises(asyncio.CancelledError):
            await runtime.run(session_id="session")
    before = await runtime.restore(session_id="session")
    call_id = before.active_call.request.call_id
    assert before.active_call.result is None
    assert effects == []
    provider = MockModelProvider([model_result()])
    resumed, _ = await make_runtime(provider, extensions=extensions)
    await resumed.run(session_id="session")
    if phase == "external":
        pending = await resumed.restore(session_id="session")
        assert pending.history == before.history
        assert provider.requests == [] and effects == []
        await resumed.submit_tool_result(
            session_id="session",
            call_id=call_id,
            result=7,
        )
        await resumed.run(session_id="session")
    finished = await resumed.restore(session_id="session")
    assert (
        next(
            event
            for event in finished.history
            if isinstance(event, ToolResultEvent) and event.call_id == call_id
        ).result
        == 7
    )
    assert effects == ([] if phase == "external" else ["a"])
    assert len(gate.calls) == (2 if phase == "unassigned" else 1)
    assert (
        len(
            [
                event
                for event in finished.history
                if isinstance(event, CallStartedEvent) and event.result_spec is not None
            ]
        )
        == 1
    )
    assert len(initial.requests) == len(provider.requests) == 1


@pytest.mark.spec("CAL-003", "DEP-002", "DEP-003", "RUN-003", "RUN-006", "EXT-005")
@pytest.mark.terms("Derivation", "Call start", "Waiting for derived calls")
@pytest.mark.mechanism("Wrapper", "ExecutionPoint")
@pytest.mark.diagram(
    "harness/execution/call-execution.activity:consumer-wait",
    "harness/domain/call.state:blocking",
    "harness/execution/execution-recovery.activity:derived-continuation",
)
async def test_execution_derivation_survives_restart_without_restarting_or_reauthorization(
    make_runtime,
):
    """Given an assigned consumer with derived work, when resumed, then the effect runs once."""
    from duraagent.harness.domain import ResumeRequestedEvent
    from duraagent.harness.runtime import Await

    effects = []
    call_ids = []
    gate = Gate()

    async def write(arguments, *, session_id, call_id):
        effects.append(arguments.value)
        return 7

    async def inspect_first(session, call_id, point, call_next):
        call = session.call(call_id)
        call_ids.append(call.start.call_id)
        received = call.received(point.point)
        if not received:
            child = ModelCallRequestEvent(session_id=session.session_id, prompt="Inspect first")
            return Await(
                calls=(session.derive_call(call_id, child, point=point.point, key="inspect"),)
            )
        assert len(received) == 1 and received[0].finished
        assert received[0].result.content == "Inspected"
        return await call_next()

    extensions = (
        tool_extension(handler=write),
        Extension(
            id="consumer",
            version="1",
            tool_call=CallContributions(
                interceptors=(gate,),
                wrappers=(inspect_first,),
            ),
        ),
    )
    initial = MockModelProvider([model_result(tool=True)])
    runtime, _ = await make_runtime(
        initial, extensions=extensions, config=SessionChoices(max_operations_per_run=2)
    )
    await runtime.submit_message(session_id="session", content="Write after inspection")
    await runtime.run(session_id="session")
    assert effects == [] and len(call_ids) == len(gate.calls) == 1
    suspended = await runtime.restore(session_id="session")
    parent = next(call for call in suspended.calls.values() if call.request.kind == "tool")
    assert parent.waiting and parent.status == "executing"
    provider = MockModelProvider(
        [
            ModelResponse(session_id="template", call_id="template", content="Inspected"),
            model_result(),
        ]
    )
    resumed, _ = await make_runtime(provider, extensions=extensions)
    for _ in range(3):
        await resumed.submit_event(ResumeRequestedEvent(session_id="session"))
        await resumed.run(session_id="session")
        if (await resumed.restore(session_id="session")).quiescent:
            break
    finished = await resumed.restore(session_id="session")
    assert effects == ["a"] and len(gate.calls) == 1
    assert call_ids == [call_ids[0], call_ids[0]]
    assert (
        len(
            [
                event
                for event in finished.history
                if isinstance(event, CallStartedEvent) and event.result_spec is not None
            ]
        )
        == 1
    )
    assert (
        next(
            event
            for event in finished.history
            if isinstance(event, ToolResultEvent) and event.call_id == parent.request.call_id
        ).result
        == 7
    )
    assert finished.active_call is None


@pytest.mark.spec("RUN-003", "RUN-004", "EXT-005")
@pytest.mark.parametrize("failure", [ValueError, ConnectionError, TimeoutError])
async def test_wrapper_failure_cannot_discard_known_effect_evidence(make_runtime, altered, failure):
    """Given known output and invalid wrapping, when resumed, then reuse durable evidence."""
    effects = []

    async def write(arguments, *, session_id, call_id):
        effects.append(arguments.value)
        return 7

    async def substitute(session, call_id, point, call_next):
        receipt = await call_next()
        if failure is not ValueError:
            raise failure("Wrapper lost its reply after receiving the effect result")
        return altered(receipt, {"session_id": "foreign"})

    extensions = (
        tool_extension(handler=write),
        Extension(id="wrapper", version="1", tool_call=CallContributions(wrappers=(substitute,))),
    )
    runtime, _ = await make_runtime(
        MockModelProvider([model_result(tool=True), model_result()]), extensions=extensions
    )
    await runtime.submit_message(session_id="session", content="Write")
    with pytest.raises(failure):
        await runtime.run(session_id="session")
    call = (await runtime.restore(session_id="session")).active_call
    assert call.result is None and effects == ["a"]
    await runtime.run(session_id="session")
    assert effects == ["a"]
    finished = await runtime.restore(session_id="session")
    assert (
        next(
            event
            for event in finished.history
            if isinstance(event, ToolResultEvent) and event.call_id == call.request.call_id
        ).result
        == 7
    )
    assert finished.active_call is None


@pytest.mark.spec("RUN-003", "RUN-004", "CAL-005")
async def test_invalid_local_result_is_a_definitive_execution_failure(make_runtime):
    """Given invalid local output, when recovered, then preserve failure without repeating work."""
    effects = []

    async def write(arguments, *, session_id, call_id):
        effects.append(arguments.value)
        return "not an integer"

    runtime, store = await make_runtime(
        MockModelProvider([model_result(tool=True), model_result()]),
        extensions=(tool_extension(handler=write),),
    )
    await runtime.submit_message(session_id="session", content="Write")
    with pytest.raises(ValueError):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    call = next(call for call in session.calls.values() if call.request.kind == "tool")
    assert call.finished and call.outcome == "failed"
    execution = await store.read_tool_call(session_id="session", call_id=call.request.call_id)
    assert execution.state != "completed"
    await runtime.run(session_id="session")
    assert effects == ["a"]
    assert (await runtime.restore(session_id="session")).active_call is None


@pytest.mark.spec("RUN-003", "RUN-007")
@pytest.mark.parametrize("late", [False, True])
async def test_local_durable_report_time_survives_interrupted_delivery(
    make_runtime, make_store, store_proxy, storage_clock, late
):
    """Given an undelivered ledger report, when resumed, then its durable receipt time wins."""
    expires = storage_clock.current + timedelta(seconds=10)
    effects = []

    class InterruptedStore(store_proxy):
        async def complete_tool_call(self, **kwargs):
            await super().complete_tool_call(**kwargs)
            raise asyncio.CancelledError

    async def write(arguments, *, session_id, call_id):
        effects.append(arguments.value)
        storage_clock.current = expires if late else expires - timedelta(seconds=1)
        return 7

    extensions = (tool_extension(handler=write, expires_at=expires),)
    runtime, _ = await make_runtime(
        MockModelProvider([model_result(tool=True)]),
        extensions=extensions,
        store=InterruptedStore(make_store()),
    )
    await runtime.submit_message(session_id="session", content="Write")
    with pytest.raises(asyncio.CancelledError):
        await runtime.run(session_id="session")
    storage_clock.current = expires + timedelta(seconds=1)
    resumed, _ = await make_runtime(MockModelProvider([model_result()]), extensions=extensions)
    await resumed.run(session_id="session")
    session = await resumed.restore(session_id="session")
    result = next(event for event in session.history if isinstance(event, ToolResultEvent))
    assert result.outcome == ("failed" if late else "succeeded")
    if not late:
        assert result.received_at == expires - timedelta(seconds=1)
    assert effects == ["a"] and session.active_call is None


@pytest.mark.spec("DEP-003", "RUN-003", "RUN-004", "RUN-006", "RUN-010")
async def test_completed_derivation_resumes_the_same_idempotent_execution_after_interruption(
    make_runtime,
):
    """Given completed derived work, when retried, then retain the execution's external identity."""
    from duraagent.harness.domain import ResumeRequestedEvent
    from duraagent.harness.runtime import Await

    effects = []
    visits = []
    external_results = {}

    async def write(arguments, *, session_id, call_id):
        assert call_id == visits[-1]
        if call_id not in external_results:
            effects.append(arguments.value)
            external_results[call_id] = 7
            raise asyncio.CancelledError
        return external_results[call_id]

    async def inspect_first(session, call_id, point, call_next):
        visits.append(call_id)
        if not session.call(call_id).received(point.point):
            child = ModelCallRequestEvent(session_id=session.session_id, prompt="Inspect")
            return Await(
                calls=(session.derive_call(call_id, child, point=point.point, key="inspect"),)
            )
        return await call_next()

    extensions = (
        tool_extension(handler=write),
        Extension(
            id="consumer", version="1", tool_call=CallContributions(wrappers=(inspect_first,))
        ),
    )
    runtime, _ = await make_runtime(
        MockModelProvider([model_result(tool=True)]),
        extensions=extensions,
        config=SessionChoices(max_operations_per_run=2),
    )
    await runtime.submit_message(session_id="session", content="Write")
    await runtime.run(session_id="session")
    resumed, _ = await make_runtime(MockModelProvider([model_result()]), extensions=extensions)
    await resumed.submit_event(ResumeRequestedEvent(session_id="session"))
    with pytest.raises(asyncio.CancelledError):
        await resumed.run(session_id="session")
    final_provider = MockModelProvider([model_result()])
    recovered, _ = await make_runtime(final_provider, extensions=extensions)
    await recovered.run(session_id="session")
    assert final_provider.requests == []
    await recovered.submit_event(ResumeRequestedEvent(session_id="session"))
    await recovered.run(session_id="session")
    finished = await recovered.restore(session_id="session")
    assert finished.active_call is None
    assert effects == ["a"] and len(visits) == 3 and len(set(visits)) == 1
    assert len(final_provider.requests) == 1


@pytest.mark.spec("RUN-003", "RUN-007")
@pytest.mark.diagram(
    "harness/execution/call-execution.activity:receipt",
    "harness/execution/call-execution.activity:claim",
)
@pytest.mark.parametrize("race", ["expiry", "claim", "claimed"])
async def test_receipt_arriving_after_a_read_miss_prevents_expiry_or_execution(
    make_runtime, make_store, store_proxy, storage_clock, race
):
    """Given a concurrent receipt, when expiring or claiming, then accepted evidence wins."""
    from duraagent.harness.domain import ToolReportedEvent

    expires = storage_clock.current + timedelta(seconds=10)
    effects = []

    async def write(arguments, *, session_id, call_id):
        effects.append(arguments.value)
        return 7

    class ConcurrentReceiptStore(store_proxy):
        injected = False

        async def acquire_run(self, **kwargs):
            self.owner = kwargs["owner"]
            return await self.store.acquire_run(**kwargs)

        async def read_response(self, **kwargs):
            report = await self.store.read_response(**kwargs)
            if report is None and not self.injected:
                self.injected = True
                history = await self.store.read_history(session_id=kwargs["session_id"])
                start = next(
                    entry.event
                    for entry in history
                    if isinstance(entry.event, CallStartedEvent)
                    and entry.event.call_id == kwargs["call_id"]
                )
                if race == "claimed":
                    request = next(
                        entry.event
                        for entry in history
                        if isinstance(entry.event, ToolCallRequestEvent)
                        and entry.event.call_id == start.call_id
                    )
                    await self.store.claim_tool_call(
                        session_id=kwargs["session_id"], request=request, owner=self.owner
                    )
                await self.store.enqueue(
                    session_id=kwargs["session_id"],
                    item=ToolReportedEvent(
                        session_id=kwargs["session_id"],
                        report=ToolResponse(
                            session_id=kwargs["session_id"],
                            call_id=start.call_id,
                            result=7,
                        ),
                    ),
                )
                if race in {"expiry", "claimed"}:
                    storage_clock.current = expires
            return report

    runtime, _ = await make_runtime(
        MockModelProvider([model_result(tool=True), model_result()]),
        extensions=(
            tool_extension(handler=write if race == "claim" else None, expires_at=expires),
        ),
        store=ConcurrentReceiptStore(make_store()),
    )
    await runtime.submit_message(session_id="session", content="Write")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    tool = next(event for event in session.history if isinstance(event, ToolResultEvent))
    assert tool.outcome == "succeeded" and tool.result == 7
    assert effects == [] and session.active_call is None


@pytest.mark.spec("RUN-002", "RUN-007")
@pytest.mark.diagram(
    "harness/execution/call-execution.activity:receipt",
    "harness/execution/call-execution.activity:after",
)
@pytest.mark.parametrize("changed_field", ["received_at", "result", "outcome"])
async def test_final_acknowledgement_preserves_the_staged_tool_report(
    make_store, tool_session, storage_clock, altered, changed_field, persist_history
):
    """Given a receipt, when acknowledging changed report data, then reject all writes."""
    session, request, start = tool_session
    store = make_store()
    await persist_history(store, (*session.history, start))
    session = session.accept(start)
    staged = await store.stage_result(
        session_id="session",
        owner="worker",
        lease_seconds=60,
        response=ToolResponse(
            session_id="session",
            call_id=request.call_id,
            result=7,
        ),
    )
    final = session.accept(staged.response.final_result()).calls[request.call_id].result
    changes = {
        "received_at": storage_clock.current - timedelta(seconds=1),
        "result": 8,
        "outcome": "failed",
    }
    changed = altered(final, {changed_field: changes[changed_field]})
    before = await store.read_history(session_id="session")
    with pytest.raises(ValueError):
        await store.append(
            session_id="session",
            owner="worker",
            lease_seconds=60,
            expected_next_index=len(before),
            events=(changed,),
            consume_result=staged.result_id,
        )
    assert await store.read_history(session_id="session") == before


@pytest.mark.spec("RUN-004", "RUN-006", "RUN-007")
async def test_concurrent_receipt_does_not_hide_a_consumer_exception(make_runtime):
    """Given a report, when consumption raises, then expose the error and retain evidence."""
    visits = []

    async def broken(arguments, *, session_id, call_id):
        visits.append(arguments.value)
        session = await runtime.restore(session_id="session")
        call = session.active_call
        await runtime.submit_tool_result(
            session_id="session",
            call_id=call.request.call_id,
            result=7,
        )
        raise RuntimeError("consumer failed after a concurrent receipt")

    runtime, _ = await make_runtime(
        MockModelProvider([model_result(tool=True), model_result()]),
        extensions=(tool_extension(handler=broken),),
    )
    await runtime.submit_message(session_id="session", content="Write")
    with pytest.raises(RuntimeError, match="consumer failed"):
        await runtime.run(session_id="session")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    tool = next(event for event in session.history if isinstance(event, ToolResultEvent))
    assert tool.outcome == "succeeded" and tool.result == 7
    assert visits == ["a"] and session.active_call is None


@pytest.mark.spec("EVT-004", "EVT-005", "RUN-013", "RUN-010", "RUN-003", "MOD-002")
@pytest.mark.terms("Call attempt failure", "Retry arrangement")
@pytest.mark.diagram(
    "harness/execution/call-execution.activity:retry",
    "harness/execution/execution-recovery.activity:retry",
    "harness/execution/execution-recovery.activity:retry-invocation",
)
@pytest.mark.parametrize("receipt_wins", [False, True])
async def test_retry_restores_intent_identity_and_input_without_repeating_known_output(
    make_runtime, storage_clock, receipt_wins
):
    """Given retry intent, when restarted, then wait until due or reuse an earlier report."""
    from duraagent.harness.domain import (
        CallAttemptFailedEvent,
        CallRetryScheduledEvent,
        ModelReportedEvent,
    )

    invocations = []

    class Provider:
        async def complete(self, model_input, *, session_id, call_id):
            invocations.append((model_input, session_id, call_id))
            if len(invocations) == 1:
                raise TimeoutError("Model request timed out")
            return ModelResponse(session_id=session_id, call_id=call_id, content="recovered")

    provider = Provider()
    runtime, store = await make_runtime(provider)
    await runtime.submit_message(session_id="session", content="Original")
    with pytest.raises(TimeoutError, match="timed out"):
        await runtime.run(session_id="session")
    failed = await runtime.restore(session_id="session")
    failures = [event for event in failed.history if isinstance(event, CallAttemptFailedEvent)]
    assert len(failures) == 1 and "timed out" in failures[0].reason
    call = failed.active_call
    assert call.status == "executing" and call.result is None
    assert call.attempt_failure == failures[0]
    retry = CallRetryScheduledEvent(
        session_id="session",
        call_id=call.request.call_id,
        causation_id=failures[0].event_id,
        retry_at=storage_clock.current + timedelta(seconds=10),
    )
    assert await store.acquire_run(session_id="session", owner="scheduler", lease_seconds=60)
    try:
        await store.append(
            session_id="session",
            owner="scheduler",
            lease_seconds=60,
            expected_next_index=failed.version,
            events=(retry,),
        )
    finally:
        await store.release_run(session_id="session", owner="scheduler")
    resumed, _ = await make_runtime(provider)
    restored = await resumed.restore(session_id="session")
    assert restored.call(call.request.call_id).retry == retry and not restored.quiescent
    await resumed.run(session_id="session")
    assert len(invocations) == 1
    if receipt_wins:
        await resumed.submit_event(
            ModelReportedEvent(
                session_id="session",
                report=ModelResponse(
                    session_id="session", call_id=call.request.call_id, content="recovered"
                ),
            )
        )
    else:
        storage_clock.current = retry.retry_at
    await resumed.run(session_id="session")
    settled = await resumed.restore(session_id="session")
    assert settled.quiescent and settled.calls == {}
    assert len(invocations) == (1 if receipt_wins else 2)
    assert all(invocation == invocations[0] for invocation in invocations)
    assert [event for event in settled.history if isinstance(event, CallStartedEvent)] == [
        call.start
    ]
    results = [event for event in settled.history if isinstance(event, ModelResultEvent)]
    assert len(results) == 1 and results[0].content == "recovered"
    assert failures[0] in settled.history and retry in settled.history


@pytest.mark.spec("EVT-004", "RUN-013", "RUN-006")
async def test_failure_fact_persistence_error_is_not_an_execution_result(
    make_runtime, make_store, store_proxy
):
    """Given unavailable history, when recording failure, then preserve unfinished work."""
    from duraagent.harness.domain import CallAttemptFailedEvent

    class FailedFactStore(store_proxy):
        async def append(self, **kwargs):
            if any(isinstance(event, CallAttemptFailedEvent) for event in kwargs["events"]):
                raise OSError("history unavailable")
            return await super().append(**kwargs)

    provider = MockModelProvider([TimeoutError("request timed out")])
    runtime, _ = await make_runtime(provider, store=FailedFactStore(make_store()))
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(OSError, match="history unavailable"):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    assert session.active_call.status == "executing" and session.active_call.result is None
    assert not any(isinstance(event, ModelResultEvent) for event in session.history)
    assert len(provider.requests) == 1


@pytest.mark.spec("RUN-003", "RUN-004", "EXT-005", "EXT-009")
@pytest.mark.parametrize("failure", [ValueError, ConnectionError, TimeoutError, "derive"])
async def test_model_wrapper_failure_preserves_known_output(make_runtime, failure):
    """Given provider output, when its wrapper fails, then recover without repeating it."""
    from duraagent.harness.domain import CallAttemptFailedEvent, ModelReportedEvent
    from duraagent.harness.runtime import Await

    visits = []

    async def broken(session, call_id, point, call_next):
        visits.append(call_id)
        await call_next()
        if failure == "derive":
            return Await(
                calls=(
                    session.derive_call(
                        call_id,
                        ModelCallRequestEvent(session_id="session", prompt="Too late"),
                        point=point.point,
                        key="late",
                    ),
                )
            )
        raise failure("wrapper failed")

    provider = MockModelProvider([model_result()])
    extensions = (
        Extension(id="wrapper", version="1", model_call=CallContributions(wrappers=(broken,))),
    )
    runtime, _ = await make_runtime(provider, extensions=extensions)
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(ValueError if failure == "derive" else failure):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    assert session.active_call.result is None
    assert sum(isinstance(event, ModelReportedEvent) for event in session.history) == 1
    assert not any(isinstance(event, CallAttemptFailedEvent) for event in session.history)
    resumed, _ = await make_runtime(provider, extensions=extensions)
    await resumed.run(session_id="session")
    settled = await resumed.restore(session_id="session")
    assert settled.quiescent and len(visits) == len(provider.requests) == 1
    results = [event for event in settled.history if isinstance(event, ModelResultEvent)]
    assert len(results) == 1 and results[0].content == "done"


@pytest.mark.spec("RUN-002", "RUN-003", "EXT-005")
async def test_model_derivation_persistence_error_does_not_finalize_source(
    make_runtime, make_store, store_proxy
):
    """Given proposed local work, when its commit fails, then retain the executing source."""
    from duraagent.harness.domain import CallAttemptFailedEvent
    from duraagent.harness.runtime import Await

    class InterruptedStore(store_proxy):
        interrupted = False

        async def append(self, **kwargs):
            if not self.interrupted and any(
                isinstance(event, ModelCallRequestEvent) and event.origin is not None
                for event in kwargs["events"]
            ):
                self.interrupted = True
                raise OSError("derived history unavailable")
            return await super().append(**kwargs)

    async def inspect_first(session, call_id, point, call_next):
        call = session.call(call_id)
        if call.request.prompt is None and not call.received(point.point):
            return Await(
                calls=(
                    session.derive_call(
                        call_id,
                        ModelCallRequestEvent(session_id="session", prompt="Inspect"),
                        point=point.point,
                        key="inspect",
                    ),
                )
            )
        return await call_next()

    provider = MockModelProvider([model_result(), model_result()])
    runtime, _ = await make_runtime(
        provider,
        store=InterruptedStore(make_store()),
        extensions=(
            Extension(
                id="inspection",
                version="1",
                model_call=CallContributions(wrappers=(inspect_first,)),
            ),
        ),
    )
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(OSError, match="derived history unavailable"):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    original = session.active_call
    assert original.status == "executing" and not provider.requests
    assert not any(
        isinstance(event, (CallAttemptFailedEvent, ModelResultEvent)) for event in session.history
    )
    await runtime.run(session_id="session")
    settled = await runtime.restore(session_id="session")
    assert settled.quiescent and len(provider.requests) == 2
    assert (
        sum(
            isinstance(event, CallStartedEvent) and event.call_id == original.request.call_id
            for event in settled.history
        )
        == 1
    )


@pytest.mark.spec("RUN-004", "RUN-007", "EVT-004")
@pytest.mark.parametrize("receipt", [False, True])
async def test_definitive_model_failure_records_attempt_unless_report_wins(make_runtime, receipt):
    """Given an invocation error, when a valid report races it, then preserve that report."""
    from duraagent.harness.domain import CallAttemptFailedEvent, ModelReportedEvent

    class Provider:
        calls = 0

        async def complete(self, model_input, *, session_id, call_id):
            self.calls += 1
            if receipt:
                await runtime.submit_event(
                    ModelReportedEvent(
                        session_id=session_id,
                        report=ModelResponse(
                            session_id=session_id, call_id=call_id, content="received"
                        ),
                    )
                )
            raise ValueError("invalid invocation")

    provider = Provider()
    runtime, _ = await make_runtime(provider)
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(ValueError, match="invalid invocation"):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    if receipt:
        assert session.active_call.result is None
        await runtime.run(session_id="session")
        session = await runtime.restore(session_id="session")
    failures = [event for event in session.history if isinstance(event, CallAttemptFailedEvent)]
    results = [event for event in session.history if isinstance(event, ModelResultEvent)]
    assert len(failures) == (0 if receipt else 1)
    assert len(results) == 1 and provider.calls == 1
    assert results[0].outcome == ("succeeded" if receipt else "failed")
    assert session.quiescent


@pytest.mark.spec("RUN-013", "EVT-005", "RUN-010")
@pytest.mark.parametrize("scheduled", [False, True])
async def test_resume_arranges_missing_retry_without_bringing_forward_scheduled_work(
    make_runtime, storage_clock, scheduled
):
    """Given a failed attempt, when explicitly resumed, then record only a missing arrangement."""
    from duraagent.harness.domain import CallRetryScheduledEvent, ResumeRequestedEvent

    provider = MockModelProvider([TimeoutError("timed out"), model_result()])
    runtime, store = await make_runtime(provider)
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(TimeoutError):
        await runtime.run(session_id="session")
    failed = await runtime.restore(session_id="session")
    call = failed.active_call
    if scheduled:
        retry = CallRetryScheduledEvent(
            session_id="session",
            call_id=call.request.call_id,
            causation_id=call.attempt_failure.event_id,
            retry_at=storage_clock.current + timedelta(seconds=10),
        )
        assert await store.acquire_run(session_id="session", owner="scheduler", lease_seconds=60)
        try:
            await store.append(
                session_id="session",
                owner="scheduler",
                lease_seconds=60,
                expected_next_index=failed.version,
                events=(retry,),
            )
        finally:
            await store.release_run(session_id="session", owner="scheduler")
    await runtime.run(session_id="session")
    assert len(provider.requests) == 1
    await runtime.submit_event(ResumeRequestedEvent(session_id="session"))
    await runtime.run(session_id="session")
    if scheduled:
        assert len(provider.requests) == 1
        storage_clock.current = retry.retry_at
        await runtime.run(session_id="session")
    settled = await runtime.restore(session_id="session")
    arrangements = [
        event for event in settled.history if isinstance(event, CallRetryScheduledEvent)
    ]
    assert len(arrangements) == 1
    assert arrangements[0].causation_id == call.attempt_failure.event_id
    assert len(provider.requests) == 2 and provider.requests[0] == provider.requests[1]
    assert settled.quiescent
