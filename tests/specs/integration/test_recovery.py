import asyncio
from dataclasses import dataclass
from datetime import timedelta
from typing import ClassVar

import pytest

from duraagent.harness.domain import (
    CallStartedEvent,
    ContributedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    SessionChoices,
    ToolCallRequestEvent,
    ToolProposal,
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
        tool_calls=(ToolProposal(proposal_id="write-1", name="write", arguments={"value": "a"}),)
        if tool
        else (),
    )


@pytest.mark.spec("RUN-002", "RUN-003", "POL-002", "SES-004")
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
    before_calls = []

    class Gate:
        id = "gate"
        version = "1"
        phases = ("before",)
        binding: ClassVar[dict[str, object]] = {}

        async def intercept(self, context):
            before_calls.append(context.request.call_id)
            return Continue()

    class Settlement:
        id = "settlement"
        version = "1"
        phases = ("after",)

        @property
        def binding(self):
            return {}

        async def intercept(self, context):
            assert store.staged
            after_results.append(context.result)
            return Continue(events=(context.event("settled", {"units": 1}),))

    async def observe(envelope, call_next):
        published.append(envelope.event.event_id)
        return await call_next(envelope)

    extensions = (
        Extension(
            id="settlement",
            version="1",
            model_call=CallContributions(interceptors=(Gate(), Settlement())),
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
    assert len(before_calls) == 1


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

    async def identify(context, call_next):
        assert context.execution_id == context.start.execution_id
        invocations.append(context.execution_id)
        return await call_next(context)

    async def write(arguments):
        history = await store.read_history(session_id="session")
        assert isinstance(history[-1].event, CallStartedEvent)
        execution_id = invocations[-1]
        if execution_id not in external_results:
            effects.append(arguments.value)
            external_results[execution_id] = 7
            if not result_recorded:
                raise asyncio.CancelledError
        return external_results[execution_id]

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
    completed_tool = next(call for call in finished.calls.values() if call.request.kind == "tool")
    assert completed_tool.result.result == 7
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
    make_store, tool_session, storage_clock
):
    """Given lease takeover, when the former owner writes or claims, then fencing rejects it."""
    session, request, dispatch = tool_session
    store = make_store("fencing")
    await store.initialize()
    await store.create_session(event=session.history[0])
    assert await store.acquire_run(session_id="session", owner="old", lease_seconds=10)
    await store.append(
        session_id="session",
        owner="old",
        lease_seconds=10,
        expected_next_index=1,
        events=session.history[1:],
    )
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

    async def write(arguments):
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
    assert stopped.tool_proposals()
    await runtime.run(session_id="session")
    assert (await runtime.restore(session_id="session")).history == stopped.history
    await runtime.submit_event(ResumeRequestedEvent(session_id="session"))
    await runtime.run(session_id="session")
    assert effects == ["a"] and len(provider.requests) == 1
    assert (await runtime.restore(session_id="session")).model_pending
    await runtime.submit_event(ResumeRequestedEvent(session_id="session"))
    await runtime.run(session_id="session")
    assert len(provider.requests) == 2 and effects == ["a"]
    finished = await runtime.restore(session_id="session")
    assert len(finished.calls) == 3 and finished.next_request() is None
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
        execution_id=dispatch.execution_id,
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
    result = session.calls[dispatch.call_id].result
    assert result.outcome == ("failed" if arrives_late else "succeeded")
    if not arrives_late:
        assert result.result == 7
        assert not (await resumed.submit_tool_result(**reply)).created


@pytest.mark.spec("RUN-007")
@pytest.mark.diagram("harness/execution/call-execution.activity:receipt")
@pytest.mark.parametrize("fault", ["wrong-receipt", "wrong-call", "wrong-schema"])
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
        execution_id=dispatch.execution_id,
        result=7,
    )
    changed = {
        "wrong-receipt": {"execution_id": "wrong"},
        "wrong-call": {"call_id": "wrong"},
        "wrong-schema": {"result": "not integer"},
    }[fault]
    with pytest.raises(LookupError if fault == "wrong-receipt" else ValueError):
        await runtime.submit_tool_result(**fields | changed)
    assert (
        await store.read_response(session_id="session", execution_id=dispatch.execution_id) is None
    )
    assert (await runtime.submit_tool_result(**fields)).created
    assert not any(
        isinstance(event, ToolResultEvent)
        for event in (await runtime.restore(session_id="session")).history
    )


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
        execution_id=dispatch.execution_id,
        outcome="succeeded",
        result=7,
        received_at=original_time if arrives_late else expires + timedelta(days=1),
    )
    event = ToolReportedEvent(session_id="session", report=forged)
    if arrives_late:
        storage_clock.current = expires
        with pytest.raises(ValueError):
            await store.enqueue(session_id="session", item=event)
        assert (
            await store.read_response(session_id="session", execution_id=dispatch.execution_id)
            is None
        )
    else:
        accepted = await store.enqueue(session_id="session", item=event)
        assert accepted.item.report.received_at == original_time


@pytest.mark.spec("RUN-002")
async def test_rejected_acknowledgement_rolls_back_events_and_preserves_staged_output(
    make_store, make_session, finish_model, altered
):
    """Given staged output, when final content disagrees, then the entire commit rolls back."""
    request = ModelCallRequestEvent(session_id="session")
    session = make_session(request)
    store = make_store("atomic")
    await store.initialize()
    await store.create_session(event=session.history[0])
    assert await store.acquire_run(session_id="session", owner="worker", lease_seconds=60)
    await store.append(
        session_id="session",
        owner="worker",
        lease_seconds=60,
        expected_next_index=1,
        events=(request,),
    )
    result = finish_model(request)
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
            expected_next_index=2,
            events=(event, altered(result, {"content": "Replacement"})),
            consume_result=staged.result_id,
        )
    assert await store.read_history(session_id="session") == before
    assert (
        await store.pending_result(
            session_id="session", call_id=request.call_id, owner="worker", lease_seconds=60
        )
        == response
    )
    await store.append(
        session_id="session",
        owner="worker",
        lease_seconds=60,
        expected_next_index=2,
        events=(event, result),
        consume_result=staged.result_id,
    )
    assert [entry.event for entry in await store.read_history(session_id="session")][-2:] == [
        event,
        result,
    ]
    assert (
        await store.pending_result(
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

    async def identify(context, call_next):
        identifiers.append(context.execution_id)
        return await call_next(context)

    extensions = (
        Extension(id="identity", version="1", model_call=CallContributions(wrappers=(identify,))),
    )

    class InterruptedProvider:
        async def complete(self, context):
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
    assert len(finished.calls) == 1
    assert finished.calls[original.call_id].request == original
    assert finished.calls[original.call_id].outcome == "succeeded"
    assert len(provider.requests) == 1
    assert len(identifiers) == 2 and identifiers[0] == identifiers[1]
    assert finished.calls[original.call_id].execution_id == identifiers[0]


@pytest.mark.spec("RUN-003", "RUN-005", "RUN-007", "POL-001")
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
    before_calls = []

    async def write(arguments):
        effects.append(arguments.value)
        return 7

    class Gate:
        id = "gate"
        version = "1"
        phases = ("before",)
        binding: ClassVar[dict[str, object]] = {}

        async def intercept(self, context):
            before_calls.append(context.request.call_id)
            return Continue()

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
        Extension(id="gate", version="1", tool_call=CallContributions(interceptors=(Gate(),))),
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
        start = pending.active_call.start
        await resumed.submit_tool_result(
            session_id="session",
            call_id=call_id,
            execution_id=start.execution_id,
            result=7,
        )
        await resumed.run(session_id="session")
    finished = await resumed.restore(session_id="session")
    assert finished.calls[call_id].result.result == 7
    assert effects == ([] if phase == "external" else ["a"])
    assert len(before_calls) == (2 if phase == "unassigned" else 1)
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
@pytest.mark.mechanism("Wrapper", "CallContext")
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
    execution_ids = []
    before_calls = []

    class Gate:
        id = "gate"
        version = "1"
        phases = ("before",)
        binding: ClassVar[dict[str, object]] = {}

        async def intercept(self, context):
            before_calls.append(context.request.call_id)
            return Continue()

    async def write(arguments):
        effects.append(arguments.value)
        return 7

    async def inspect_first(context, call_next):
        execution_ids.append(context.start.execution_id)
        if not context.derived:
            child = ModelCallRequestEvent(session_id=context.session_id, prompt="Inspect first")
            return Await(calls=(context.derive(child, key="inspect"),))
        assert len(context.derived) == 1 and context.derived[0].finished
        assert context.derived[0].result.content == "Inspected"
        return await call_next(context)

    extensions = (
        tool_extension(handler=write),
        Extension(
            id="consumer",
            version="1",
            tool_call=CallContributions(
                interceptors=(Gate(),),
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
    assert effects == [] and len(execution_ids) == len(before_calls) == 1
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
        if all(
            call.finished for call in (await resumed.restore(session_id="session")).calls.values()
        ):
            break
    finished = await resumed.restore(session_id="session")
    assert effects == ["a"] and len(before_calls) == 1
    assert execution_ids == [execution_ids[0], execution_ids[0]]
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
    assert finished.calls[parent.request.call_id].result.result == 7
    assert finished.active_call is None


@pytest.mark.spec("RUN-003", "RUN-004", "EXT-005")
@pytest.mark.parametrize("failure", [ValueError, ConnectionError, TimeoutError])
async def test_wrapper_failure_cannot_discard_known_effect_evidence(make_runtime, altered, failure):
    """Given known output and invalid wrapping, when resumed, then reuse durable evidence."""
    effects = []

    async def write(arguments):
        effects.append(arguments.value)
        return 7

    async def substitute(context, call_next):
        receipt = await call_next(context)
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
    assert finished.calls[call.request.call_id].result.result == 7
    assert finished.active_call is None


@pytest.mark.spec("RUN-003", "RUN-004", "CAL-005")
async def test_invalid_local_result_is_a_definitive_execution_failure(make_runtime):
    """Given invalid local output, when recovered, then preserve failure without repeating work."""
    effects = []

    async def write(arguments):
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

    async def write(arguments):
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
    result = next(call.result for call in session.calls.values() if call.request.kind == "tool")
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

    async def write(arguments):
        execution_id = visits[-1]
        if execution_id not in external_results:
            effects.append(arguments.value)
            external_results[execution_id] = 7
            raise asyncio.CancelledError
        return external_results[execution_id]

    async def inspect_first(context, call_next):
        visits.append(context.execution_id)
        if not context.derived:
            child = ModelCallRequestEvent(session_id=context.session_id, prompt="Inspect")
            return Await(calls=(context.derive(child, key="inspect"),))
        return await call_next(context)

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

    async def write(arguments):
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
                    and entry.event.execution_id == kwargs["execution_id"]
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
                            execution_id=start.execution_id,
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
    tool = next(call for call in session.calls.values() if call.request.kind == "tool")
    assert tool.outcome == "succeeded" and tool.result.result == 7
    assert effects == [] and session.active_call is None


@pytest.mark.spec("RUN-002", "RUN-007")
@pytest.mark.diagram(
    "harness/execution/call-execution.activity:receipt",
    "harness/execution/call-execution.activity:after",
)
async def test_final_acknowledgement_cannot_rewrite_the_authoritative_receipt_time(
    make_store, tool_session, storage_clock, altered
):
    """Given a receipt, when acknowledging a changed timestamp, then reject all writes."""
    session, request, start = tool_session
    store = make_store()
    await store.initialize()
    await store.create_session(event=session.history[0])
    assert await store.acquire_run(session_id="session", owner="worker", lease_seconds=60)
    events = (*session.history[1:], start)
    await store.append(
        session_id="session",
        owner="worker",
        lease_seconds=60,
        expected_next_index=1,
        events=events,
    )
    session = session.accept(start)
    staged = await store.stage_result(
        session_id="session",
        owner="worker",
        lease_seconds=60,
        response=ToolResponse(
            session_id="session",
            call_id=request.call_id,
            execution_id=start.execution_id,
            result=7,
        ),
    )
    final = session.accept_tool_response(staged.response).calls[request.call_id].result
    changed = altered(final, {"received_at": storage_clock.current - timedelta(seconds=1)})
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

    async def broken(arguments):
        visits.append(arguments.value)
        session = await runtime.restore(session_id="session")
        call = session.active_call
        await runtime.submit_tool_result(
            session_id="session",
            call_id=call.request.call_id,
            execution_id=call.start.execution_id,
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
    tool = next(call for call in session.calls.values() if call.request.kind == "tool")
    assert tool.outcome == "succeeded" and tool.result.result == 7
    assert visits == ["a"] and session.active_call is None
