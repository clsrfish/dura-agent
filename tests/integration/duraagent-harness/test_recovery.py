import asyncio
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import ClassVar

import pytest

from duraagent.harness.domain import (
    CallAttemptFailedEvent,
    CallStartedEvent,
    ContributedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelToolCall,
    SessionChoices,
    ToolCallRequestEvent,
    ToolResponse,
    ToolResultEvent,
)
from duraagent.harness.extensions.api import BoundTool, Extension, ToolDefinition
from duraagent.harness.runtime import (
    Continue,
    ModelResponse,
    RunLeaseLostError,
    ToolResultSpec,
)
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider


@dataclass(frozen=True)
class ValueArguments:
    value: str


def tool_extension(*, handler=None, expires_at=None, result_schema=None):

    async def prepare(arguments):
        return ToolResultSpec(
            result_schema={"type": "integer"} if result_schema is None else result_schema,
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


pytestmark = pytest.mark.contract


@pytest.mark.requirement("RUN-002", "RUN-003", "EXT-009", "SES-004")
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
            model_call=(gate, Settlement()),
        ),
        Extension(id="observe", version="1", event_commit=(observe,)),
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


@pytest.mark.requirement("RUN-003", "RUN-004", "RUN-010", "CAL-005")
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

    class _Identify:
        id = "identify"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            invocations.append(context.request.call_id)
            return await call_next()

    async def write(arguments, context):
        history = await store.read_history(session_id="session")
        assert isinstance(history[-1].event, CallStartedEvent)
        assert context.call_id == invocations[-1]
        if context.call_id not in external_results:
            effects.append(arguments.value)
            external_results[context.call_id] = 7
            if not result_recorded:
                raise asyncio.CancelledError
        return external_results[context.call_id]

    extensions = (
        tool_extension(handler=write),
        Extension(id="identity", version="1", tool_call=(_Identify(),)),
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


@pytest.mark.requirement("RUN-005")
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


@pytest.mark.requirement("RUN-005")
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


@pytest.mark.requirement("RUN-006")
async def test_operation_bound_splits_an_interaction_without_losing_work(make_runtime):
    """Given a one-operation bound, when explicitly resumed, then advance one turn at a time."""
    from duraagent.harness.domain import ResumeRequestedEvent, TurnLimitReachedEvent

    effects = []

    async def write(arguments, context):
        effects.append(arguments.value)
        return 7

    provider = MockModelProvider([model_result(tool=True), model_result()])
    runtime, _ = await make_runtime(
        provider,
        extensions=(tool_extension(handler=write),),
        config=SessionChoices(model=MOCK_MODEL, max_operations_per_run=1),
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


@pytest.mark.requirement("RUN-007")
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
        assert accepted.created and accepted.response.received_at == storage_clock.current
        duplicate = await runtime.submit_tool_result(**reply)
        assert not duplicate.created and duplicate.response == accepted.response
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


@pytest.mark.requirement("RUN-007")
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


@pytest.mark.requirement("RUN-007", "RUN-010", "CAL-003")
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
        admitted = await store.admit_response(
            session_id=identity,
            response=ToolResponse(session_id=identity, call_id=request.call_id, result=value),
        )
        reports[identity] = admitted.response
    for identity, report in reports.items():
        assert await store.read_response(session_id=identity, call_id=request.call_id) == report
        assert await store.read_response(session_id=identity, call_id=start.event_id) is None
        await store.release_run(session_id=identity, owner="worker")
    assert reports["left"].result != reports["right"].result


@pytest.mark.requirement("RUN-007")
@pytest.mark.parametrize("arrives_late", [False, True])
async def test_consumer_timestamp_cannot_override_store_receipt_time(
    make_runtime, storage_clock, arrives_late
):
    """Given a forged timestamp, when accepting a reply, then store time is authoritative."""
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
    if arrives_late:
        storage_clock.current = expires
        with pytest.raises(ValueError):
            await store.admit_response(session_id="session", response=forged)
        assert await store.read_response(session_id="session", call_id=dispatch.call_id) is None
    else:
        accepted = await store.admit_response(session_id="session", response=forged)
        assert accepted.response.received_at == original_time


@pytest.mark.requirement("RUN-002")
async def test_rejected_acknowledgement_rolls_back_events_and_preserves_staged_output(
    make_store, make_session, start_model, finish_model, persist_history
):
    """Given staged output, when final content disagrees, then the entire commit rolls back."""
    request = ModelCallRequestEvent(session_id="session")
    session = make_session(request, start_model(request))
    store = make_store("atomic")
    await persist_history(store, session.history)
    result = replace(
        finish_model(request),
        causation_id=request.event_id,
        correlation_id="trace",
        dependencies=(session.history[0].event_id,),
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
            events=(event, replace(result, content="Replacement")),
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


@pytest.mark.requirement("RUN-003", "RUN-004", "RUN-005", "RUN-010")
@pytest.mark.diagram("harness/execution/execution-recovery.activity:recovery")
async def test_interrupted_model_without_staged_output_can_resume_the_same_call(make_runtime):
    """Given an interrupted model without output, when resumed, then reuse the original request."""
    identifiers = []

    class _Identify:
        id = "identify"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            identifiers.append(context.request.call_id)
            return await call_next()

    extensions = (Extension(id="identity", version="1", model_call=(_Identify(),)),)

    class InterruptedProvider(MockModelProvider):
        async def complete(self, model_input, *, session_id, call_id):
            raise asyncio.CancelledError

    runtime, _ = await make_runtime(InterruptedProvider([]), extensions=extensions)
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


@pytest.mark.requirement("RUN-003", "RUN-005", "RUN-007", "EXT-008")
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

    async def write(arguments, context):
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
        Extension(id="gate", version="1", tool_call=(gate,)),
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


@pytest.mark.requirement("CAL-003", "DEP-002", "DEP-003", "RUN-003", "RUN-006", "EXT-005")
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

    async def write(arguments, context):
        effects.append(arguments.value)
        return 7

    class _InspectFirst:
        id = "inspect-first"
        version = "1"
        phases = ("before",)

        @property
        def binding(self):
            return {}

        async def intercept(self, session, call_id, point, *, report=None):
            call = session.call(call_id)
            call_ids.append(call_id)
            received = call.received(point.point)
            if not received:
                child = ModelCallRequestEvent(session_id=session.session_id, prompt="Inspect first")
                return Await(
                    calls=(session.derive_call(call_id, child, point=point.point, key="inspect"),)
                )
            assert len(received) == 1 and received[0].finished
            assert received[0].result.content == "Inspected"
            return Continue()

    extensions = (
        tool_extension(handler=write),
        Extension(
            id="consumer",
            version="1",
            tool_call=(gate, _InspectFirst()),
        ),
    )
    initial = MockModelProvider([model_result(tool=True)])
    runtime, _ = await make_runtime(
        initial,
        extensions=extensions,
        config=SessionChoices(model=MOCK_MODEL, max_operations_per_run=2),
    )
    await runtime.submit_message(session_id="session", content="Write after inspection")
    await runtime.run(session_id="session")
    assert effects == [] and len(call_ids) == len(gate.calls) == 1
    suspended = await runtime.restore(session_id="session")
    parent = next(call for call in suspended.calls.values() if call.request.kind == "tool")
    assert parent.waiting and parent.status == "before"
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
    assert effects == ["a"] and len(gate.calls) == 2 and len(set(gate.calls)) == 1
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


@pytest.mark.requirement("RUN-003", "RUN-004", "EXT-005")
@pytest.mark.diagram("harness/execution/call-execution.activity:known-output")
@pytest.mark.parametrize("failure", [ValueError, ConnectionError, TimeoutError])
@pytest.mark.parametrize("nested", [False, True])
async def test_wrapper_failure_cannot_discard_known_effect_evidence(make_runtime, failure, nested):
    """Given known output, when wrapping corrupts or fails, then restart reuses that output."""
    effects = []

    async def write(arguments, context):
        effects.append(arguments.value)
        return {"values": [7]} if nested else 7

    class _Substitute:
        id = "substitute"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            receipt = await call_next()
            if nested:
                receipt.result["values"][0] = "corrupted"
            if failure is not ValueError:
                raise failure("Wrapper lost its reply after receiving the effect result")
            return replace(receipt, session_id="foreign")

    extensions = (
        tool_extension(
            handler=write,
            result_schema={
                "type": "object",
                "properties": {"values": {"type": "array", "items": {"type": "integer"}}},
                "required": ["values"],
                "additionalProperties": False,
            }
            if nested
            else None,
        ),
        Extension(id="wrapper", version="1", tool_call=(_Substitute(),)),
    )
    provider = MockModelProvider([model_result(tool=True), model_result()])
    runtime, store = await make_runtime(provider, extensions=extensions)
    await runtime.submit_message(session_id="session", content="Write")
    with pytest.raises(failure):
        await runtime.run(session_id="session")
    call = (await runtime.restore(session_id="session")).active_call
    assert call.result is None and call.attempt_failure is None and effects == ["a"]
    expected = {"values": [7]} if nested else 7
    evidence = await store.read_tool_call(session_id="session", call_id=call.request.call_id)
    assert evidence.state == "completed" and evidence.result == expected
    resumed, _ = await make_runtime(provider, extensions=extensions)
    await resumed.run(session_id="session")
    assert effects == ["a"]
    finished = await resumed.restore(session_id="session")
    assert (
        next(
            event
            for event in finished.history
            if isinstance(event, ToolResultEvent) and event.call_id == call.request.call_id
        ).result
        == expected
    )
    assert finished.active_call is None


@pytest.mark.requirement("RUN-003", "RUN-004", "CAL-005")
async def test_invalid_local_result_is_a_definitive_execution_failure(make_runtime):
    """Given invalid local output, when recovered, then preserve failure without repeating work."""
    effects = []

    async def write(arguments, context):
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


@pytest.mark.requirement("RUN-003", "RUN-007")
@pytest.mark.diagram("harness/execution/execution-recovery.activity:ledger-result")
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

    async def write(arguments, context):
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


@pytest.mark.requirement("DEP-003", "RUN-003", "RUN-004", "RUN-006", "RUN-010")
async def test_completed_derivation_resumes_the_same_idempotent_execution_after_interruption(
    make_runtime,
):
    """Given completed derived work, when retried, then retain the execution's external identity."""
    from duraagent.harness.domain import ResumeRequestedEvent
    from duraagent.harness.runtime import Await

    effects = []
    visits = []
    external_results = {}

    async def write(arguments, context):
        assert context.call_id == visits[-1]
        if context.call_id not in external_results:
            effects.append(arguments.value)
            external_results[context.call_id] = 7
            raise asyncio.CancelledError
        return external_results[context.call_id]

    class _InspectFirst:
        id = "inspect-first"
        version = "1"
        phases = ("before",)

        @property
        def binding(self):
            return {}

        async def intercept(self, session, call_id, point, *, report=None):
            visits.append(call_id)
            if not session.call(call_id).received(point.point):
                child = ModelCallRequestEvent(session_id=session.session_id, prompt="Inspect")
                return Await(
                    calls=(session.derive_call(call_id, child, point=point.point, key="inspect"),)
                )
            return Continue()

    extensions = (
        tool_extension(handler=write),
        Extension(id="consumer", version="1", tool_call=(_InspectFirst(),)),
    )
    runtime, _ = await make_runtime(
        MockModelProvider([model_result(tool=True)]),
        extensions=extensions,
        config=SessionChoices(model=MOCK_MODEL, max_operations_per_run=2),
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
    assert effects == ["a"] and len(visits) == 2 and len(set(visits)) == 1
    assert len(final_provider.requests) == 1


@pytest.mark.requirement("RUN-003", "RUN-006", "RUN-007")
@pytest.mark.diagram(
    "harness/execution/call-execution.activity:receipt",
    "harness/execution/call-execution.activity:claim",
)
@pytest.mark.parametrize("race", ["expiry", "claim", "claimed"])
async def test_receipt_arriving_after_a_read_miss_prevents_expiry_or_execution(
    make_runtime, make_store, store_proxy, storage_clock, race
):
    """Given a concurrent receipt, when expiring or claiming, then accepted evidence wins."""
    expires = storage_clock.current + timedelta(seconds=10)
    effects = []

    async def write(arguments, context):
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
                history = await self.store.read_history(session_id=kwargs["session_id"])
                request = next(
                    (
                        entry.event
                        for entry in history
                        if isinstance(entry.event, ToolCallRequestEvent)
                        and entry.event.call_id == kwargs["call_id"]
                    ),
                    None,
                )
                if request is None:
                    return report
                self.injected = True
                start = next(
                    entry.event
                    for entry in history
                    if isinstance(entry.event, CallStartedEvent)
                    and entry.event.call_id == kwargs["call_id"]
                )
                if race == "claimed":
                    await self.store.claim_tool_call(
                        session_id=kwargs["session_id"], request=request, owner=self.owner
                    )
                await self.store.admit_response(
                    session_id=kwargs["session_id"],
                    response=ToolResponse(
                        session_id=kwargs["session_id"],
                        call_id=start.call_id,
                        result=7,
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
        config=SessionChoices(model=MOCK_MODEL, max_operations_per_run=3),
    )
    await runtime.submit_message(session_id="session", content="Write")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    tool = next(event for event in session.history if isinstance(event, ToolResultEvent))
    assert tool.outcome == "succeeded" and tool.result == 7
    assert effects == [] and session.active_call is None


@pytest.mark.requirement("RUN-002", "RUN-007")
@pytest.mark.diagram(
    "harness/execution/call-execution.activity:receipt",
    "harness/execution/call-execution.activity:after",
)
@pytest.mark.parametrize("changed_field", ["received_at", "result", "outcome"])
async def test_final_acknowledgement_preserves_the_staged_tool_report(
    make_store, tool_session, storage_clock, changed_field, persist_history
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
    changed = replace(final, **{changed_field: changes[changed_field]})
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


@pytest.mark.requirement("RUN-004", "RUN-006", "RUN-007", "EVT-004", "RUN-013")
async def test_concurrent_receipt_does_not_hide_a_consumer_exception(make_runtime):
    """Given a report, when consumption raises, then expose the error and retain evidence."""
    visits = []

    async def broken(arguments, context):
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
    failed = await runtime.restore(session_id="session")
    failures = [event for event in failed.history if isinstance(event, CallAttemptFailedEvent)]
    assert len(failures) == 1 and "consumer failed" in failures[0].reason
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    tool = next(event for event in session.history if isinstance(event, ToolResultEvent))
    assert tool.outcome == "succeeded" and tool.result == 7
    assert visits == ["a"] and session.active_call is None


@pytest.mark.requirement("EVT-004", "EVT-005", "RUN-013", "RUN-010", "RUN-003", "MOD-002")
@pytest.mark.terms("Call attempt failure", "Retry arrangement")
@pytest.mark.diagram(
    "harness/execution/call-execution.activity:retry",
    "harness/execution/execution-recovery.activity:retry",
    "harness/execution/execution-recovery.activity:retry-invocation",
    "harness/execution/execution-recovery.activity:pending-report",
)
@pytest.mark.parametrize("receipt_wins", [False, True])
async def test_retry_restores_intent_identity_and_input_without_repeating_known_output(
    make_runtime, storage_clock, receipt_wins
):
    """Given retry intent, when restarted, then wait until due or reuse an earlier report."""
    from duraagent.harness.domain import CallAttemptFailedEvent, CallRetryScheduledEvent

    invocations = []

    class Provider(MockModelProvider):
        async def complete(self, model_input, *, session_id, call_id):
            invocations.append((model_input, session_id, call_id))
            if len(invocations) == 1:
                raise TimeoutError("Model request timed out")
            return ModelResponse(session_id=session_id, call_id=call_id, content="recovered")

    provider = Provider([])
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
        await resumed.submit_response(
            session_id="session",
            response=ModelResponse(
                session_id="session", call_id=call.request.call_id, content="recovered"
            ),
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


@pytest.mark.requirement("EVT-004", "RUN-013", "RUN-006")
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


@pytest.mark.requirement("RUN-003", "RUN-004", "EXT-005", "EXT-009")
@pytest.mark.diagram("harness/execution/call-execution.activity:known-output")
@pytest.mark.parametrize("failure", [ValueError, ConnectionError, TimeoutError, "invalid-type"])
async def test_model_wrapper_failure_preserves_known_output(make_runtime, failure):
    """Given provider output, when around fails, recover without repeating it."""
    from duraagent.harness.domain import CallAttemptFailedEvent

    visits = []

    class _Broken:
        id = "broken"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            visits.append(context.request.call_id)
            await call_next()
            if failure == "invalid-type":
                return "not-a-model-response"
            raise failure("wrapper failed")

    provider = MockModelProvider([model_result()])
    extensions = (Extension(id="wrapper", version="1", model_call=(_Broken(),)),)
    runtime, store = await make_runtime(provider, extensions=extensions)
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(TypeError if failure == "invalid-type" else failure):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    assert session.active_call.result is None
    assert (
        await store.read_response(session_id="session", call_id=session.active_call.request.call_id)
        is not None
    )
    assert not any(isinstance(event, CallAttemptFailedEvent) for event in session.history)
    resumed, _ = await make_runtime(provider, extensions=extensions)
    await resumed.run(session_id="session")
    settled = await resumed.restore(session_id="session")
    assert settled.quiescent and len(visits) == len(provider.requests) == 1
    results = [event for event in settled.history if isinstance(event, ModelResultEvent)]
    assert len(results) == 1 and results[0].content == "done"


@pytest.mark.requirement("RUN-002", "RUN-003", "RUN-013", "EXT-005")
@pytest.mark.diagram("harness/execution/call-execution.activity:consumer-wait")
@pytest.mark.parametrize("kind", ["model", "tool"])
async def test_derivation_persistence_error_does_not_finalize_source(
    make_runtime, make_store, store_proxy, kind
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

    class _InspectFirst:
        id = "inspect-first"
        version = "1"
        phases = ("before",)

        @property
        def binding(self):
            return {}

        async def intercept(self, session, call_id, point, *, report=None):
            call = session.call(call_id)
            if (kind == "tool" or call.request.prompt is None) and not call.received(point.point):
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
            return Continue()

    effects = []

    async def write(arguments, context):
        effects.append(context.call_id)
        return 7

    provider = MockModelProvider(
        ([model_result(tool=True)] if kind == "tool" else []) + [model_result(), model_result()]
    )
    contribution = (_InspectFirst(),)
    runtime, store = await make_runtime(
        provider,
        store=InterruptedStore(make_store()),
        extensions=(
            tool_extension(handler=write),
            Extension(
                id="inspection",
                version="1",
                model_call=contribution if kind == "model" else (),
                tool_call=contribution if kind == "tool" else (),
            ),
        ),
    )
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(OSError, match="derived history unavailable"):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    original = session.active_call
    assert original.status == "before" and len(provider.requests) == int(kind == "tool")
    assert (
        await store.read_turn(session_id="session")
    ).inflight_call_id == original.request.call_id
    assert not any(
        isinstance(event, (CallAttemptFailedEvent, ModelResultEvent, ToolResultEvent))
        and event.call_id == original.request.call_id
        for event in session.history
    )
    await runtime.run(session_id="session")
    settled = await runtime.restore(session_id="session")
    assert settled.quiescent and len(provider.requests) == 2 + int(kind == "tool")
    assert effects == ([original.request.call_id] if kind == "tool" else [])
    assert (
        sum(
            isinstance(event, CallStartedEvent) and event.call_id == original.request.call_id
            for event in settled.history
        )
        == 1
    )


@pytest.mark.requirement("RUN-004", "RUN-006", "RUN-007", "EVT-004", "RUN-013")
@pytest.mark.diagram("harness/execution/call-execution.activity:failure")
@pytest.mark.parametrize("receipt", [False, True])
async def test_definitive_model_failure_records_attempt_even_when_report_wins(
    make_runtime, receipt
):
    """Given an invocation error, when a valid report races it, then preserve that report."""
    from duraagent.harness.domain import CallAttemptFailedEvent

    class Provider(MockModelProvider):
        calls = 0

        async def complete(self, model_input, *, session_id, call_id):
            self.calls += 1
            if receipt:
                await runtime.submit_response(
                    session_id=session_id,
                    response=ModelResponse(
                        session_id=session_id, call_id=call_id, content="received"
                    ),
                )
            raise ValueError("invalid invocation")

    provider = Provider([])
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
    assert len(failures) == 1 and "invalid invocation" in failures[0].reason
    assert len(results) == 1 and provider.calls == 1
    assert results[0].outcome == ("succeeded" if receipt else "failed")
    assert session.quiescent


@pytest.mark.requirement("RUN-013", "EVT-005", "RUN-010")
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


@pytest.mark.requirement("RUN-003", "RUN-006", "RUN-007", "RUN-010", "RUN-013")
@pytest.mark.diagram("harness/execution/call-execution.activity:effect")
@pytest.mark.parametrize("kind", ["model", "tool"])
@pytest.mark.parametrize("retry", [False, True])
async def test_report_admitted_inside_wrapper_prevents_terminal_invocation(
    make_runtime, kind, retry
):
    """Given a newly admitted report, when a wrapper continues, then reuse it without an effect."""
    from duraagent.harness.domain import ResumeRequestedEvent

    effects = []
    visits = []

    async def write(arguments, context):
        effects.append((context.session_id, context.call_id))
        raise TimeoutError("initial tool interruption")

    class _ReportFirst:
        id = "report-first"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            call_id = context.request.call_id
            session_id = context.request.session_id
            visits.append(call_id)
            if retry and len(visits) == 1:
                return await call_next()
            if kind == "model":
                await runtime.submit_response(
                    session_id=session_id,
                    response=ModelResponse(
                        session_id=session_id, call_id=call_id, content="received"
                    ),
                )
            else:
                await runtime.submit_tool_result(session_id=session_id, call_id=call_id, result=7)
            return await call_next()

    contribution = (_ReportFirst(),)
    wrapper = Extension(
        id="receipt-wrapper",
        version="1",
        model_call=contribution if kind == "model" else (),
        tool_call=contribution if kind == "tool" else (),
    )
    provider = MockModelProvider(
        [model_result(tool=True), model_result()]
        if kind == "tool"
        else [TimeoutError("initial model interruption")]
        if retry
        else []
    )
    runtime, store = await make_runtime(
        provider,
        extensions=(tool_extension(handler=write), wrapper),
        config=SessionChoices(model=MOCK_MODEL, max_operations_per_run=1 if kind == "model" else 3),
    )
    await runtime.submit_message(session_id="session", content="Work")
    if retry:
        with pytest.raises(TimeoutError, match="initial"):
            await runtime.run(session_id="session")
        await runtime.submit_event(ResumeRequestedEvent(session_id="session"))
    await runtime.run(session_id="session")
    settled = await runtime.restore(session_id="session")
    assert settled.quiescent
    assert len(provider.requests) == (2 if kind == "tool" else int(retry))
    assert len(effects) == (int(retry) if kind == "tool" else 0)
    assert len(visits) == 1 + int(retry) and len(set(visits)) == 1
    assert sum(isinstance(event, CallAttemptFailedEvent) for event in settled.history) == int(retry)
    result = next(
        event
        for event in settled.history
        if isinstance(event, ModelResultEvent | ToolResultEvent) and event.call_id == visits[0]
    )
    assert result.outcome == "succeeded"
    assert (result.content if kind == "model" else result.result) == (
        "received" if kind == "model" else 7
    )
    assert (await store.read_turn(session_id="session")).operations == (
        1 if kind == "model" else 2 if retry else 3
    )


@pytest.mark.requirement("RUN-004", "RUN-006", "RUN-013", "EVT-004", "EXT-005")
@pytest.mark.diagram("harness/execution/call-execution.activity:consumer-wait")
@pytest.mark.parametrize("kind", ["model", "tool"])
@pytest.mark.parametrize(
    "failure", ["exception", "contributed-await", "duplicate-event", "duplicate-call"]
)
async def test_definitive_wrapper_failure_without_output_is_a_failed_attempt(
    make_runtime, kind, failure
):
    """Given no produced output, when execution wrapping fails, then retain failure and Final."""
    from duraagent.harness.runtime import Await

    class _Broken:
        id = "broken"
        version = "1"
        phases = ("before",) if failure != "exception" else ("around",)

        @property
        def binding(self):
            return {}

        async def intercept(self, session, call_id, point, *, report=None):
            if failure in {"duplicate-event", "duplicate-call"}:
                proposal = ModelCallRequestEvent(session_id=session.session_id, prompt="Inspect")
                first = session.derive_call(call_id, proposal, point=point.point, key="first")
                second = session.derive_call(call_id, proposal, point=point.point, key="second")
                second = (
                    replace(second, call_id="another-derived-call")
                    if failure == "duplicate-event"
                    else replace(second, event_id="another-derived-event")
                )
                return Await(calls=(first, second))
            if failure == "contributed-await":
                return Await(
                    calls=(
                        session.derive_call(
                            call_id,
                            ModelCallRequestEvent(session_id=session.session_id, prompt="Inspect"),
                            point=point.point,
                            key="inspect",
                        ),
                    ),
                    events=(
                        ContributedEvent(
                            session_id=session.session_id,
                            call_id=call_id,
                            origin_id=point.origin_id,
                            origin_version=point.origin_version,
                            hook=point.hook,
                            phase="after",
                            name="invalid-wrapper-contribution",
                            value=True,
                        ),
                    ),
                )
            return Continue()

        async def around(self, context, call_next):
            raise ValueError("invalid execution wrapper")

    async def unexpected(arguments, context):
        raise AssertionError("The terminal handler must not execute")

    contribution = (_Broken(),)
    wrapper = Extension(
        id="broken",
        version="1",
        model_call=contribution if kind == "model" else (),
        tool_call=contribution if kind == "tool" else (),
    )
    provider = MockModelProvider(
        [model_result(tool=True), model_result()] if kind == "tool" else []
    )
    runtime, store = await make_runtime(
        provider, extensions=(tool_extension(handler=unexpected), wrapper)
    )
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(ValueError) as caught:
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    failures = [event for event in session.history if isinstance(event, CallAttemptFailedEvent)]
    if failure == "exception":
        assert len(failures) == 1 and failures[0].reason == str(caught.value)
        failed_call_id = failures[0].call_id
    else:
        assert failures == []
        failed_call_id = next(
            event.call_id
            for event in session.history
            if isinstance(event, ModelResultEvent | ToolResultEvent) and event.outcome == "failed"
        )
    result = next(
        event
        for event in session.history
        if isinstance(event, ModelResultEvent | ToolResultEvent) and event.call_id == failed_call_id
    )
    assert result.outcome == "failed"
    assert len(provider.requests) == int(kind == "tool")
    assert sum(isinstance(event, ModelCallRequestEvent) for event in session.history) == 1
    assert not any(isinstance(event, ContributedEvent) for event in session.history)
    assert (await store.read_turn(session_id="session")).inflight_call_id is None
    await runtime.run(session_id="session")
    settled = await runtime.restore(session_id="session")
    assert settled.quiescent
    assert sum(isinstance(event, CallAttemptFailedEvent) for event in settled.history) == int(
        failure == "exception"
    )
    assert len(provider.requests) == (2 if kind == "tool" else 0)


@pytest.mark.requirement("RUN-003", "RUN-005", "RUN-006", "RUN-010", "RUN-013")
@pytest.mark.diagram("harness/execution/call-execution.activity:effect")
@pytest.mark.parametrize("kind", ["model", "tool"])
@pytest.mark.parametrize("failure", ["storage", "authority"])
@pytest.mark.parametrize("swallow", [False, True])
async def test_terminal_boundary_failure_is_not_an_executor_failure(
    make_runtime, make_store, store_proxy, storage_clock, kind, failure, swallow
):
    """Given a failed entry check, when a wrapper continues, then reject it without an effect."""

    class InterruptedStore(store_proxy):
        armed = False

        async def begin_operation(self, **kwargs):
            if self.armed:
                self.armed = False
                raise OSError("invocation guard storage unavailable")
            return await self.store.begin_operation(**kwargs)

    store = InterruptedStore(make_store())
    visits = []
    effects = []

    async def write(arguments, context):
        effects.append(context.call_id)
        return 7

    class _Interrupt:
        id = "interrupt"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            if not visits:
                if failure == "storage":
                    store.armed = True
                else:
                    storage_clock.current += timedelta(seconds=61)
            visits.append(context.request.call_id)
            try:
                return await call_next()
            except OSError, RunLeaseLostError:
                if not swallow:
                    raise
                return (
                    ModelResponse(
                        session_id=context.request.session_id,
                        call_id=context.request.call_id,
                        content="invalid fallback",
                    )
                    if kind == "model"
                    else ToolResponse(
                        session_id=context.request.session_id,
                        call_id=context.request.call_id,
                        result=8,
                    )
                )

    contribution = (_Interrupt(),)
    wrapper = Extension(
        id="interruption",
        version="1",
        model_call=contribution if kind == "model" else (),
        tool_call=contribution if kind == "tool" else (),
    )
    provider = MockModelProvider(
        [model_result(tool=True), model_result()] if kind == "tool" else [model_result()]
    )
    runtime, _ = await make_runtime(
        provider, extensions=(tool_extension(handler=write), wrapper), store=store
    )
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(OSError if failure == "storage" else RunLeaseLostError):
        await runtime.run(session_id="session")
    interrupted = await runtime.restore(session_id="session")
    call = interrupted.call(visits[0])
    assert call.start is not None and call.result is None and call.attempt_failure is None
    assert len(provider.requests) == int(kind == "tool") and effects == []
    before = await store.read_turn(session_id="session")
    assert before.inflight_call_id == call.request.call_id
    await runtime.run(session_id="session")
    settled = await runtime.restore(session_id="session")
    assert settled.quiescent and not any(
        isinstance(event, CallAttemptFailedEvent) for event in settled.history
    )
    assert visits == [call.request.call_id, call.request.call_id]
    assert len(provider.requests) == (2 if kind == "tool" else 1)
    assert effects == ([call.request.call_id] if kind == "tool" else [])
    assert (await store.read_turn(session_id="session")).operations == (
        before.operations + int(kind == "tool")
    )


@pytest.mark.requirement("EVT-003", "RUN-003", "RUN-007")
@pytest.mark.diagram("harness/execution/call-execution.activity:receipt")
@pytest.mark.parametrize("conflict", [False, True])
@pytest.mark.parametrize("late", [False, True])
async def test_report_admission_respects_previously_recorded_tool_output(
    make_runtime, make_store, store_proxy, storage_clock, conflict, late
):
    """Given durable tool output, when a report arrives, then retain its value and receipt time."""

    class InterruptedStore(store_proxy):
        async def complete_tool_call(self, **kwargs):
            await super().complete_tool_call(**kwargs)
            raise asyncio.CancelledError

    effects = []

    async def write(arguments, context):
        effects.append(context.call_id)
        return 7

    received_at = storage_clock.current
    expires = received_at + timedelta(seconds=10)
    extensions = (tool_extension(handler=write, expires_at=expires),)
    runtime, store = await make_runtime(
        MockModelProvider([model_result(tool=True)]),
        extensions=extensions,
        store=InterruptedStore(make_store()),
    )
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(asyncio.CancelledError):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    call = session.active_call
    if late:
        storage_clock.current = expires + timedelta(seconds=1)
    snapshot = await store.read_snapshot(session_id="session")
    readiness = await store.pending_sessions()
    if conflict:
        with pytest.raises(ValueError, match="contradict"):
            await runtime.submit_tool_result(
                session_id="session", call_id=call.request.call_id, result=8
            )
        assert await store.read_snapshot(session_id="session") == snapshot
        assert await store.pending_sessions() == readiness
    else:
        admission = await runtime.submit_tool_result(
            session_id="session", call_id=call.request.call_id, result=7
        )
        assert admission.created and admission.response.received_at == received_at
    resumed, _ = await make_runtime(MockModelProvider([model_result()]), extensions=extensions)
    await resumed.run(session_id="session")
    settled = await resumed.restore(session_id="session")
    result = next(event for event in settled.history if isinstance(event, ToolResultEvent))
    assert result.outcome == "succeeded" and result.result == 7
    assert result.received_at == received_at
    assert settled.quiescent and effects == [call.request.call_id]


@pytest.mark.requirement("RUN-003", "RUN-007")
@pytest.mark.diagram("harness/execution/call-execution.activity:receipt")
async def test_conflicting_local_output_cannot_poison_an_admitted_tool_report(make_runtime):
    """Given a report, when local output conflicts, then reject it and recover the report."""
    effects = []

    async def write(arguments, context):
        effects.append(context.call_id)
        await runtime.submit_tool_result(
            session_id=context.session_id, call_id=context.call_id, result=7
        )
        return 8

    runtime, store = await make_runtime(
        MockModelProvider([model_result(tool=True), model_result()]),
        extensions=(tool_extension(handler=write),),
    )
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(ValueError):
        await runtime.run(session_id="session")
    evidence = await store.read_tool_call(session_id="session", call_id=effects[0])
    assert evidence.state != "completed"
    await runtime.run(session_id="session")
    settled = await runtime.restore(session_id="session")
    result = next(event for event in settled.history if isinstance(event, ToolResultEvent))
    assert result.outcome == "succeeded" and result.result == 7
    assert settled.quiescent and len(effects) == 1


@pytest.mark.requirement("EXT-008", "EXT-009", "DEP-002", "DEP-003", "SES-004")
@pytest.mark.diagram(
    "harness/execution/call-execution.activity:before",
    "harness/execution/call-execution.activity:after",
)
async def test_before_overrides_after_await_and_report_transforms_recover_across_restart(
    make_runtime, make_store, store_proxy
):
    """Given before overrides and after Await + transform, restarts preserve exact durable state."""
    from duraagent.harness.domain import (
        CallReportTransformedEvent,
        ResumeRequestedEvent,
        Session,
    )
    from duraagent.harness.runtime import Await

    before_model_runs = 0
    before_tool_runs = 0
    tool_runs = []

    class BeforeModel:
        id = "route"
        version = "1"
        phases = ("before",)

        @property
        def binding(self):
            return {}

        async def intercept(self, session, call_id, point, *, report=None):
            nonlocal before_model_runs
            before_model_runs += 1
            return Continue(model=replace(MOCK_MODEL, reasoning_effort="high"))

    class ToolHooks:
        id = "tool-hooks"
        version = "1"
        phases = ("before", "after")

        @property
        def binding(self):
            return {}

        async def intercept(self, session, call_id, point, *, report=None):
            nonlocal before_tool_runs
            if point.phase == "before":
                before_tool_runs += 1
                return Continue(arguments={"value": "sanitized"})
            received = session.call(call_id).received(point.point)
            if not received:
                return Await(
                    calls=(
                        session.derive_call(
                            call_id,
                            ModelCallRequestEvent(
                                session_id=session.session_id,
                                prompt=f"audit:{report.result}",
                            ),
                            point=point.point,
                            key="audit",
                        ),
                    )
                )
            return Continue(report=replace(report, result=report.result + 1))

    async def write(arguments, context):
        tool_runs.append(arguments.value)
        return len(arguments.value)

    class CrashAfterFirstStart(store_proxy):
        crashed = False

        async def append(self, **kwargs):
            await self.store.append(**kwargs)
            if not self.crashed and any(
                isinstance(event, CallStartedEvent) for event in kwargs["events"]
            ):
                self.crashed = True
                raise asyncio.CancelledError

    store = CrashAfterFirstStart(make_store())
    extensions = (
        tool_extension(handler=write),
        Extension(
            id="hooks",
            version="1",
            model_call=(BeforeModel(),),
            tool_call=(ToolHooks(),),
        ),
    )
    provider = MockModelProvider([model_result(tool=True), model_result(), model_result()])
    first, _ = await make_runtime(
        provider,
        store=store,
        extensions=extensions,
        config=SessionChoices(model=MOCK_MODEL, max_operations_per_run=1),
    )
    await first.submit_message(session_id="session", content="Work")
    with pytest.raises(asyncio.CancelledError):
        await first.run(session_id="session")
    assert before_model_runs == 1 and len(provider.requests) == 0

    # Restart across every remaining single-operation turn with a fresh Runtime instance.
    for _ in range(8):
        restarted, _ = await make_runtime(
            provider,
            store=store.store,
            extensions=extensions,
            config=SessionChoices(model=MOCK_MODEL, max_operations_per_run=1),
        )
        session = await restarted.restore(session_id="session")
        if session.quiescent:
            break
        await restarted.submit_event(ResumeRequestedEvent(session_id="session"))
        await restarted.run(session_id="session")

    settled = await restarted.restore(session_id="session")
    assert settled.quiescent
    # First model call did not re-run before after crash; 3 total model calls = 3 before runs.
    assert before_model_runs == 3
    assert before_tool_runs == 1
    assert tool_runs == ["sanitized"]
    assert provider.requests[0].model == replace(MOCK_MODEL, reasoning_effort="high")
    transforms = [
        event for event in settled.history if isinstance(event, CallReportTransformedEvent)
    ]
    assert len(transforms) == 1 and transforms[0].report.result == 10
    tool_result = next(event for event in settled.history if isinstance(event, ToolResultEvent))
    assert tool_result.result == 10
    assert Session.replay(settled.history).history == settled.history


@pytest.mark.requirement("RUN-013", "EVT-004", "EVT-005", "SES-004")
@pytest.mark.mechanism("Interceptor", "Retry")
@pytest.mark.diagram(
    "harness/execution/call-execution.activity:retry",
    "harness/extensions/contracts.class:retry",
)
async def test_retry_policy_scheduled_backoff_survives_restart_without_rerunning_before(
    make_runtime, make_store, storage_clock
):
    """Given an on_error Retry backoff, a fresh Runtime honors retry_at without rerunning before."""
    from duraagent.harness.domain import CallRetryScheduledEvent, Session
    from duraagent.harness.runtime import Retry

    class ServiceUnavailableError(RuntimeError):
        pass

    before_runs = 0

    class CountBefore:
        id = "count-before"
        version = "1"
        phases = ("before",)

        @property
        def binding(self):
            return {}

        async def intercept(self, session, call_id, point, *, report=None):
            nonlocal before_runs
            before_runs += 1
            return Continue()

    class _Retry503:
        id = "retry-503"
        version = "1"
        phases = ("on_error",)

        @property
        def binding(self):
            return {}

        async def intercept(self, session, call_id, point, *, report=None, error=None, now=None):
            if isinstance(error, ServiceUnavailableError):
                return Retry(
                    retry_at=now + timedelta(seconds=15),
                    reason="HTTP 503 backoff",
                )
            return Continue()

    store = make_store()
    extensions = (
        Extension(
            id="resilience",
            version="1",
            model_call=(CountBefore(), _Retry503()),
        ),
    )
    provider = MockModelProvider([ServiceUnavailableError("503"), model_result()])
    first, _ = await make_runtime(provider, store=store, extensions=extensions)
    await first.submit_message(session_id="session", content="Work")
    with pytest.raises(ServiceUnavailableError):
        await first.run(session_id="session")
    assert before_runs == 1

    # Fresh Runtime before retry_at does not re-invoke.
    second, _ = await make_runtime(provider, store=store, extensions=extensions)
    await second.run(session_id="session")
    assert len(provider.requests) == 1

    # Advance clock to retry_at and run on fresh Runtime without ResumeRequestedEvent.
    storage_clock.current += timedelta(seconds=15)
    await second.run(session_id="session")
    settled = await second.restore(session_id="session")
    assert settled.quiescent
    assert before_runs == 1
    assert len(provider.requests) == 2
    assert sum(isinstance(event, CallRetryScheduledEvent) for event in settled.history) == 1
    assert Session.replay(settled.history).history == settled.history


@pytest.mark.requirement("RUN-013", "EVT-004")
@pytest.mark.mechanism("Interceptor")
@pytest.mark.diagram("harness/execution/call-execution.activity:retry")
@pytest.mark.parametrize("kind", ["model", "tool"])
async def test_retry_policy_exception_retains_concurrent_receipt(make_runtime, kind):
    """Given a concurrent receipt, a raising on_error interceptor retains it and exposes error."""
    from duraagent.harness.domain import CallAttemptFailedEvent

    class _BrokenPolicy:
        id = "broken-policy"
        version = "1"
        phases = ("on_error",)

        @property
        def binding(self):
            return {}

        async def intercept(self, session, call_id, point, *, report=None, error=None, now=None):
            raise RuntimeError("retry policy crashed")

    model_calls = 0

    class ConcurrentModelProvider(MockModelProvider):
        async def complete(self, model_input, *, session_id, call_id):
            nonlocal model_calls
            model_calls += 1
            if kind == "model" and model_calls == 1:
                await runtime.submit_response(
                    session_id=session_id,
                    response=ModelResponse(
                        session_id=session_id,
                        call_id=call_id,
                        content="concurrent model receipt",
                    ),
                )
                raise RuntimeError("provider failed after concurrent receipt")
            return await super().complete(model_input, session_id=session_id, call_id=call_id)

    tool_calls = 0

    async def broken_tool(arguments, context):
        nonlocal tool_calls
        tool_calls += 1
        await runtime.submit_tool_result(
            session_id=context.session_id,
            call_id=context.call_id,
            result=42,
        )
        raise RuntimeError("tool failed after concurrent receipt")

    retry_ext = Extension(
        id="broken-retry",
        version="1",
        model_call=(_BrokenPolicy(),) if kind == "model" else (),
        tool_call=(_BrokenPolicy(),) if kind == "tool" else (),
    )
    extensions = (
        (tool_extension(handler=broken_tool), retry_ext) if kind == "tool" else (retry_ext,)
    )
    provider = ConcurrentModelProvider(
        [model_result(tool=True), model_result()] if kind == "tool" else [model_result()]
    )
    runtime, _ = await make_runtime(provider, extensions=extensions)
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(RuntimeError, match="retry policy crashed"):
        await runtime.run(session_id="session")

    failed = await runtime.restore(session_id="session")
    failures = [event for event in failed.history if isinstance(event, CallAttemptFailedEvent)]
    assert len(failures) == 1 and "retry policy crashed" in failures[0].reason

    await runtime.run(session_id="session")
    settled = await runtime.restore(session_id="session")
    assert settled.quiescent
    if kind == "model":
        assert settled.history[-1].content == "concurrent model receipt"
        assert model_calls == 1
    else:
        tool_result = next(event for event in settled.history if isinstance(event, ToolResultEvent))
        assert tool_result.outcome == "succeeded" and tool_result.result == 42
        assert tool_calls == 1


@pytest.mark.requirement("RUN-003", "RUN-006", "RUN-007")
@pytest.mark.diagram("harness/execution/call-execution.activity:claim")
@pytest.mark.parametrize("claim_number", [1, 2])
async def test_completed_claim_preserves_the_current_advancement_budget(
    make_runtime, make_store, store_proxy, claim_number
):
    """Given completion found during a claim, when reselecting evidence, then keep the same slot."""
    from duraagent.harness.domain import ResumeRequestedEvent, TurnLimitReachedEvent

    class ConcurrentCompletion(store_proxy):
        claims = 0

        async def claim_tool_call(self, **kwargs):
            claim = await super().claim_tool_call(**kwargs)
            self.claims += 1
            if self.claims == claim_number:
                return await self.store.complete_tool_call(**kwargs, outcome="succeeded", result=7)
            return claim

    effects = []

    async def write(arguments, context):
        effects.append(context.call_id)
        return 8

    provider = MockModelProvider([model_result(tool=True), model_result()])
    runtime, store = await make_runtime(
        provider,
        extensions=(tool_extension(handler=write),),
        store=ConcurrentCompletion(make_store()),
        config=SessionChoices(model=MOCK_MODEL, max_operations_per_run=2),
    )
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    stopped = await runtime.restore(session_id="session")
    results = [event for event in stopped.history if isinstance(event, ToolResultEvent)]
    assert len(results) == 1 and results[0].outcome == "succeeded" and results[0].result == 7
    assert stopped.next_request().kind == "model"
    turn = await store.read_turn(session_id="session")
    assert turn.operations == 2 and turn.exhausted and turn.inflight_call_id is None
    limits = [event for event in stopped.history if isinstance(event, TurnLimitReachedEvent)]
    assert len(limits) == 1 and limits[0].turn_id == turn.turn_id
    assert len(provider.requests) == 1 and effects == []
    await runtime.run(session_id="session")
    assert (await runtime.restore(session_id="session")).history == stopped.history
    await runtime.submit_event(ResumeRequestedEvent(session_id="session"))
    await runtime.run(session_id="session")
    assert (await runtime.restore(session_id="session")).quiescent
    assert len(provider.requests) == 2 and effects == []


@pytest.mark.requirement("DEP-003", "EXT-004", "EXT-008", "RUN-002")
@pytest.mark.diagram("harness/execution/call-execution.activity:derive")
async def test_before_derivation_keeps_its_descriptive_contribution(make_runtime):
    """Given before interception, when it derives work with a note, then commit both together."""
    from duraagent.harness.runtime import Await

    class Annotate(Gate):
        async def intercept(self, session, call_id, point, *, report=None):
            call = session.call(call_id)
            if call.request.prompt is not None or call.received(point.point):
                return Continue()
            return Await(
                calls=(
                    session.derive_call(
                        call_id,
                        ModelCallRequestEvent(session_id=session.session_id, prompt="Inspect"),
                        point=point.point,
                        key="inspect",
                    ),
                ),
                events=(
                    ContributedEvent(
                        session_id=session.session_id,
                        call_id=call_id,
                        origin_id=point.origin_id,
                        origin_version=point.origin_version,
                        hook=point.hook,
                        phase=point.phase,
                        name="inspection-started",
                        value=True,
                    ),
                ),
            )

    provider = MockModelProvider([model_result(), model_result()])
    runtime, _ = await make_runtime(
        provider,
        extensions=(
            Extension(
                id="annotation",
                version="1",
                model_call=(Annotate(),),
            ),
        ),
    )
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    notes = [event for event in session.history if isinstance(event, ContributedEvent)]
    requests = [event for event in session.history if isinstance(event, ModelCallRequestEvent)]
    assert len(notes) == 1 and notes[0].call_id == requests[0].call_id
    assert session.history.index(requests[1]) == session.history.index(notes[0]) + 1
    assert len(requests) == len(provider.requests) == 2 and session.quiescent
