import asyncio
from dataclasses import dataclass
from datetime import timedelta
from typing import ClassVar

import pytest

from duraagent.harness.domain import (
    ContributedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    SessionChoices,
    ToolAssignmentEvent,
    ToolCallRequestEvent,
    ToolProposal,
    ToolReceipt,
    ToolResultEvent,
)
from duraagent.harness.extensions.api import BoundTool, CallContributions, Extension, ToolDefinition
from duraagent.harness.runtime import (
    AssignmentTerms,
    ChildCallRequest,
    Continue,
    ModelResponse,
    RunLeaseLostError,
    Wait,
)
from duraagent.harness.testing import MockModelProvider


@dataclass(frozen=True)
class ValueArguments:
    value: str


def tool_extension(*, handler=None, expires_at=None):

    async def prepare(arguments):
        return AssignmentTerms(
            arguments={"value": arguments.value},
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
@pytest.mark.diagram(
    "harness-runtime-execution-recovery:model",
    "harness-runtime-execution-recovery:finalize",
    "harness-runtime-execution-recovery:after-success",
    "harness-runtime-execution-recovery:observe",
    "harness-runtime-execution-recovery:replay",
    "harness-runtime-execution-recovery:completed",
    "harness-runtime-execution-recovery:staged-result",
    "harness-call-progress:final",
    "harness-call-progress:received",
    "harness-extensions-api-composition:result",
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
        assert before.active_call.result is None and (not before.active_call.blocked)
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


@pytest.mark.spec("RUN-003", "RUN-004")
@pytest.mark.diagram(
    "harness-runtime-execution-recovery:delivery",
    "harness-runtime-execution-recovery:effect",
    "harness-runtime-execution-recovery:known-effect",
    "harness-runtime-execution-recovery:uncertain-effect",
    "harness-runtime-execution-recovery:ledger-result",
    "harness-runtime-execution-recovery:lost-result",
)
@pytest.mark.parametrize("result_recorded", [False, True])
async def test_interrupted_tool_effect_is_recovered_or_blocked_without_reexecution(
    make_runtime, make_store, store_proxy, result_recorded
):
    """Given an interrupted effect, when resumed, then ledger evidence determines recovery."""

    class InterruptedStore(store_proxy):
        async def complete_tool_call(self, **kwargs):
            result = await super().complete_tool_call(**kwargs)
            if result_recorded:
                raise asyncio.CancelledError
            return result

    store = InterruptedStore(make_store())
    effects = []

    async def write(arguments):
        history = await store.read_history(session_id="session")
        assert isinstance(history[-1].event, ToolAssignmentEvent)
        effects.append(arguments.value)
        if not result_recorded:
            raise asyncio.CancelledError
        return 7

    extensions = (tool_extension(handler=write),)
    first_provider = MockModelProvider([model_result(tool=True)])
    runtime, _ = await make_runtime(first_provider, extensions=extensions, store=store)
    await runtime.submit_message(session_id="session", content="Write")
    with pytest.raises(asyncio.CancelledError):
        await runtime.run(session_id="session")
    assert effects == ["a"]
    provider = MockModelProvider([model_result()])
    resumed, _ = await make_runtime(provider, extensions=extensions)
    await resumed.run(session_id="session")
    if not result_recorded:
        blocked = await resumed.restore(session_id="session")
        assert blocked.active_call.blocked
        assert blocked.active_call.result is None
        assert provider.requests == []
        await resumed.run(session_id="session")
        assert effects == ["a"] and provider.requests == []
        await resumed.confirm_outcome(
            session_id="session",
            call_id=blocked.active_call.request.call_id,
            outcome="succeeded",
            result=7,
        )
        await resumed.run(session_id="session")
    finished = await resumed.restore(session_id="session")
    completed_tool = next(call for call in finished.calls.values() if call.request.kind == "tool")
    assert completed_tool.tool_result.result == 7
    assert effects == ["a"] and len(provider.requests) == 1
    assert finished.active_call is None


@pytest.mark.spec("RUN-004", "EXT-004")
@pytest.mark.terms("Unresolved outcome", "Outcome confirmation")
@pytest.mark.diagram(
    "harness-domain-call-state-machine:uncertain",
    "harness-domain-call-state-machine:confirmation",
    "harness-runtime-execution-recovery:uncertain-result",
    "harness-runtime-execution-recovery:confirmed-wait",
    "harness-domain-model:confirmation",
    "harness-call-progress:confirmation",
    "harness-call-progress:uncertain",
    "harness-session-progress:suspend",
    "harness-extensions-api-composition:result",
)
@pytest.mark.parametrize("source", ["unknown-tool", "truncated-model"])
@pytest.mark.parametrize("outcome", ["succeeded", "failed"])
async def test_uncertain_results_require_explicit_final_confirmation(make_runtime, source, outcome):
    """Given uncertainty, when ordinary runs repeat, then only explicit confirmation can finish."""
    tool = source == "unknown-tool"
    provider = MockModelProvider(
        [model_result(tool=True), model_result()] if tool else [model_result(stop_reason="length")]
    )
    extensions = (tool_extension(),) if tool else ()
    after_calls = []

    class AfterProbe:
        id = "after-probe"
        version = "1"
        phases = ("after",)
        binding: ClassVar[dict[str, object]] = {}

        async def intercept(self, context):
            after_calls.append(context.request.call_id)
            return Continue()

    hook = CallContributions(interceptors=(AfterProbe(),))
    extensions += (
        Extension(
            id="after-probe",
            version="1",
            model_call=CallContributions() if tool else hook,
            tool_call=hook if tool else CallContributions(),
        ),
    )
    runtime, _ = await make_runtime(provider, extensions=extensions)
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    if tool:
        waiting = (await runtime.restore(session_id="session")).active_call.pending_assignment
        await runtime.submit_tool_result(
            session_id="session",
            call_id=waiting.call_id,
            assignment_id=waiting.event_id,
            outcome="unknown",
            result="Uncertain",
        )
        await runtime.run(session_id="session")
    blocked = await runtime.restore(session_id="session")
    operation_id = blocked.active_call.request.call_id
    assert blocked.active_call.blocked and blocked.active_call.result is None
    assert after_calls == []
    count = len(provider.requests)
    await runtime.run(session_id="session")
    assert len(provider.requests) == count
    await runtime.confirm_outcome(
        session_id="session",
        call_id=operation_id,
        outcome=outcome,
        result=7 if tool else "Confirmed complete",
    )
    with pytest.raises(ValueError):
        await runtime.confirm_outcome(
            session_id="session", call_id=operation_id, outcome="failed", result="Rewrite"
        )
    await runtime.run(session_id="session")
    assert (await runtime.restore(session_id="session")).calls[operation_id].outcome == outcome
    assert after_calls == []


@pytest.mark.spec("RUN-004")
@pytest.mark.terms("Outcome confirmation")
@pytest.mark.diagram(
    "harness-domain-model:confirmation",
    "harness-domain-call-state-machine:confirmation",
    "harness-call-progress:confirmation",
    "harness-call-progress:after",
)
async def test_confirmation_cannot_replace_a_known_received_result(make_runtime):
    """Given known staged output, when confirming a replacement, then reject the rewrite."""

    class UnavailableSettlement:
        id = "settlement"
        version = "1"
        phases = ("after",)

        @property
        def binding(self):
            return {}

        async def intercept(self, context):
            raise RuntimeError("Settlement unavailable")

    extension = Extension(
        id="settlement",
        version="1",
        model_call=CallContributions(interceptors=(UnavailableSettlement(),)),
    )
    runtime, _ = await make_runtime(MockModelProvider([model_result()]), extensions=(extension,))
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(RuntimeError, match="Settlement unavailable"):
        await runtime.run(session_id="session")
    blocked = await runtime.restore(session_id="session")
    operation_id = blocked.active_call.request.call_id
    for outcome, result in (("succeeded", "different"), ("failed", "done")):
        with pytest.raises(ValueError):
            await runtime.confirm_outcome(
                session_id="session", call_id=operation_id, outcome=outcome, result=result
            )
    assert (await runtime.restore(session_id="session")).history == blocked.history
    await runtime.confirm_outcome(
        session_id="session", call_id=operation_id, outcome="succeeded", result="done"
    )
    assert (await runtime.restore(session_id="session")).calls[
        operation_id
    ].model_result.content == "done"


@pytest.mark.spec("RUN-005")
@pytest.mark.diagram(
    "harness-runtime-execution-recovery:lease", "harness-runtime-execution-recovery:release"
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
@pytest.mark.diagram("harness-runtime-execution-recovery:claim")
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
    """Given a one-operation bound, when runs repeat, then work advances without duplication."""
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
    assert (await runtime.restore(session_id="session")).tool_proposals()
    await runtime.run(session_id="session")
    assert effects == ["a"] and len(provider.requests) == 1
    assert (await runtime.restore(session_id="session")).model_pending
    await runtime.run(session_id="session")
    assert len(provider.requests) == 2 and effects == ["a"]
    finished = await runtime.restore(session_id="session")
    assert len(finished.calls) == 3 and finished.next_request() is None


@pytest.mark.spec("RUN-007")
@pytest.mark.diagram(
    "harness-domain-call-state-machine:tool-failure",
    "harness-runtime-execution-recovery:receipt",
    "harness-call-progress:expiry",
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
    dispatch = (await runtime.restore(session_id="session")).active_call.pending_assignment
    reply = dict(
        session_id="session",
        call_id=dispatch.call_id,
        assignment_id=dispatch.event_id,
        result=7,
    )
    if arrives_late:
        storage_clock.current = expires
        with pytest.raises(ValueError):
            await runtime.submit_tool_result(**reply)
    else:
        accepted = await runtime.submit_tool_result(**reply)
        assert accepted.created and accepted.item.received_at == storage_clock.current
        duplicate = await runtime.submit_tool_result(**reply)
        assert not duplicate.created and duplicate.item == accepted.item
        with pytest.raises(ValueError):
            await runtime.submit_tool_result(**reply | {"result": 8})
    storage_clock.current = expires + timedelta(seconds=1)
    resumed, _ = await make_runtime(MockModelProvider([model_result()]), extensions=extensions)
    await resumed.run(session_id="session")
    session = await resumed.restore(session_id="session")
    result = session.calls[dispatch.call_id].tool_result
    assert result.outcome == ("failed" if arrives_late else "succeeded")
    if not arrives_late:
        assert result.result == 7
        assert not (await resumed.submit_tool_result(**reply)).created


@pytest.mark.spec("RUN-007")
@pytest.mark.diagram("harness-runtime-execution-recovery:receipt", "harness-call-progress:receipt")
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
    dispatch = (await runtime.restore(session_id="session")).active_call.pending_assignment
    fields = dict(
        session_id="session",
        call_id=dispatch.call_id,
        assignment_id=dispatch.event_id,
        result=7,
    )
    changed = {
        "wrong-receipt": {"assignment_id": "wrong"},
        "wrong-call": {"call_id": "wrong"},
        "wrong-schema": {"result": "not integer"},
    }[fault]
    with pytest.raises(LookupError if fault == "wrong-receipt" else ValueError):
        await runtime.submit_tool_result(**fields | changed)
    assert await store.read_response(session_id="session", assignment_id=dispatch.event_id) is None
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
    original_time = storage_clock.current
    expires = original_time + timedelta(seconds=10)
    runtime, store = await make_runtime(
        MockModelProvider([model_result(tool=True)]),
        extensions=(tool_extension(expires_at=expires),),
    )
    await runtime.submit_message(session_id="session", content="Write")
    await runtime.run(session_id="session")
    dispatch = (await runtime.restore(session_id="session")).active_call.pending_assignment
    forged = ToolReceipt(
        session_id="session",
        call_id=dispatch.call_id,
        assignment_id=dispatch.event_id,
        outcome="succeeded",
        result=7,
        received_at=original_time if arrives_late else expires + timedelta(days=1),
    )
    if arrives_late:
        storage_clock.current = expires
        with pytest.raises(ValueError):
            await store.enqueue(session_id="session", item=forged)
        assert (
            await store.read_response(session_id="session", assignment_id=dispatch.event_id) is None
        )
    else:
        accepted = await store.enqueue(session_id="session", item=forged)
        assert accepted.item.received_at == original_time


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


@pytest.mark.spec("RUN-003", "RUN-005")
@pytest.mark.diagram("harness-runtime-execution-recovery:interrupted-model")
async def test_interrupted_model_without_staged_output_can_resume_the_same_call(make_runtime):
    """Given an interrupted model without output, when resumed, then reuse the original request."""

    class InterruptedProvider:
        async def complete(self, context):
            raise asyncio.CancelledError

    runtime, _ = await make_runtime(InterruptedProvider())
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(asyncio.CancelledError):
        await runtime.run(session_id="session")
    suspended = await runtime.restore(session_id="session")
    original = suspended.active_call.request
    provider = MockModelProvider([model_result()])
    resumed, _ = await make_runtime(provider)
    await resumed.run(session_id="session")
    finished = await resumed.restore(session_id="session")
    assert len(finished.calls) == 1
    assert finished.calls[original.call_id].request == original
    assert finished.calls[original.call_id].outcome == "succeeded"
    assert len(provider.requests) == 1


@pytest.mark.spec("RUN-004")
@pytest.mark.terms("Unresolved outcome")
@pytest.mark.diagram("harness-runtime-execution-recovery:staged-uncertainty")
@pytest.mark.parametrize("source", ["truncated-model", "unknown-tool"])
async def test_uncertain_output_survives_interruption_before_the_confirmation_wait(
    make_runtime, make_store, store_proxy, source
):
    """Given accepted uncertainty without a wait, when restarted, then block without reexecution."""

    class InterruptedStore(store_proxy):
        async def stage_result(self, **kwargs):
            await super().stage_result(**kwargs)
            raise asyncio.CancelledError

    tool = source == "unknown-tool"
    provider = MockModelProvider(
        [model_result(tool=True)] if tool else [model_result(stop_reason="length")]
    )
    extensions = (tool_extension(),) if tool else ()
    runtime, _ = await make_runtime(
        provider,
        extensions=extensions,
        store=None if tool else InterruptedStore(make_store()),
    )
    await runtime.submit_message(session_id="session", content="Work")
    if tool:
        await runtime.run(session_id="session")
        dispatch = (await runtime.restore(session_id="session")).active_call.pending_assignment
        await runtime.submit_tool_result(
            session_id="session",
            call_id=dispatch.call_id,
            assignment_id=dispatch.event_id,
            outcome="unknown",
            result="Uncertain",
        )
    else:
        with pytest.raises(asyncio.CancelledError):
            await runtime.run(session_id="session")
    before = await runtime.restore(session_id="session")
    request = before.active_call.request
    assert not before.active_call.blocked and before.active_call.result is None
    replacement = MockModelProvider([])
    resumed, _ = await make_runtime(replacement, extensions=extensions)
    await resumed.run(session_id="session")
    blocked = await resumed.restore(session_id="session")
    assert blocked.active_call.request == request
    assert blocked.active_call.blocked and blocked.active_call.result is None
    await resumed.run(session_id="session")
    assert (await resumed.restore(session_id="session")).history == blocked.history
    assert replacement.requests == [] and len(provider.requests) == 1


@pytest.mark.spec("RUN-003", "RUN-005", "RUN-007", "POL-001")
@pytest.mark.diagram(
    "harness-runtime-execution-recovery:unassigned",
    "harness-runtime-execution-recovery:unclaimed",
    "harness-runtime-execution-recovery:external-pending",
)
@pytest.mark.parametrize("phase", ["unassigned", "unclaimed", "external"])
async def test_recovery_distinguishes_unstarted_work_from_an_external_pending_assignment(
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
            assignment = any(isinstance(event, ToolAssignmentEvent) for event in kwargs["events"])
            if assignment and phase == "unassigned":
                raise asyncio.CancelledError
            result = await super().append(**kwargs)
            if assignment and phase == "unclaimed":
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
    assert not before.active_call.blocked
    assert effects == []
    provider = MockModelProvider([model_result()])
    resumed, _ = await make_runtime(provider, extensions=extensions)
    await resumed.run(session_id="session")
    if phase == "external":
        pending = await resumed.restore(session_id="session")
        assert pending.history == before.history
        assert provider.requests == [] and effects == []
        assignment = pending.active_call.pending_assignment
        await resumed.submit_tool_result(
            session_id="session",
            call_id=call_id,
            assignment_id=assignment.event_id,
            result=7,
        )
        await resumed.run(session_id="session")
    finished = await resumed.restore(session_id="session")
    assert finished.calls[call_id].tool_result.result == 7
    assert effects == ([] if phase == "external" else ["a"])
    assert len(before_calls) == (2 if phase == "unassigned" else 1)
    assert len([event for event in finished.history if isinstance(event, ToolAssignmentEvent)]) == 1
    assert len(initial.requests) == len(provider.requests) == 1


@pytest.mark.spec("CAL-003", "DEP-003", "RUN-003", "RUN-006", "EXT-005")
@pytest.mark.terms("Child Call", "Tool assignment", "Waiting for prerequisites")
@pytest.mark.mechanism("PipelineWrapper", "CallContext")
@pytest.mark.diagram(
    "harness-call-progress:consumer-wait",
    "harness-domain-call-state-machine:consumer-wait",
    "harness-runtime-execution-recovery:consumer-wait",
    "harness-runtime-execution-recovery:consumer-continuation",
)
async def test_tool_consumer_child_wait_survives_restart_without_reassignment_or_reauthorization(
    make_runtime,
):
    """Given an assigned consumer waiting on a child, when resumed, then the effect runs once."""
    effects = []
    assignments = []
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
        assignments.append(context.assignment.event_id)
        if not context.children:
            child = ModelCallRequestEvent(session_id=context.session_id, prompt="Inspect first")
            return Wait(
                children=(ChildCallRequest(key="inspect", request=child),),
                dependencies=(child.event_id,),
            )
        assert len(context.children) == 1 and context.children[0].finished
        assert context.children[0].model_result.content == "Inspected"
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
    assert effects == [] and len(assignments) == len(before_calls) == 1
    suspended = await runtime.restore(session_id="session")
    parent = next(call for call in suspended.calls.values() if call.request.kind == "tool")
    assert parent.dependency_wait is not None
    provider = MockModelProvider(
        [
            ModelResponse(session_id="template", call_id="template", content="Inspected"),
            model_result(),
        ]
    )
    resumed, _ = await make_runtime(provider, extensions=extensions)
    for _ in range(3):
        await resumed.run(session_id="session")
    finished = await resumed.restore(session_id="session")
    assert effects == ["a"] and len(before_calls) == 1
    assert assignments == [assignments[0], assignments[0]]
    assert len([event for event in finished.history if isinstance(event, ToolAssignmentEvent)]) == 1
    assert finished.calls[parent.request.call_id].tool_result.result == 7
    assert finished.active_call is None


@pytest.mark.spec("RUN-003", "RUN-004", "EXT-005")
async def test_wrapper_failure_cannot_discard_known_effect_evidence(make_runtime, altered):
    """Given a known effect and invalid wrapper output, when confirming, then preserve evidence."""
    effects = []

    async def write(arguments):
        effects.append(arguments.value)
        return 7

    async def substitute(context, call_next):
        receipt = await call_next(context)
        return altered(receipt, {"session_id": "foreign"})

    extensions = (
        tool_extension(handler=write),
        Extension(id="wrapper", version="1", tool_call=CallContributions(wrappers=(substitute,))),
    )
    runtime, _ = await make_runtime(
        MockModelProvider([model_result(tool=True), model_result()]), extensions=extensions
    )
    await runtime.submit_message(session_id="session", content="Write")
    with pytest.raises(ValueError):
        await runtime.run(session_id="session")
    call = (await runtime.restore(session_id="session")).active_call
    assert call.blocked and effects == ["a"]
    with pytest.raises(ValueError):
        await runtime.confirm_outcome(
            session_id="session", call_id=call.request.call_id, outcome="succeeded", result=8
        )
    await runtime.confirm_outcome(
        session_id="session", call_id=call.request.call_id, outcome="succeeded", result=7
    )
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
    result = next(
        call.tool_result for call in session.calls.values() if call.request.kind == "tool"
    )
    assert result.outcome == ("failed" if late else "succeeded")
    if not late:
        assert result.received_at == expires - timedelta(seconds=1)
    assert effects == ["a"] and session.active_call is None


@pytest.mark.spec("DEP-003", "RUN-003", "RUN-004")
async def test_old_consumer_wait_cannot_authorize_reexecution_after_a_new_interruption(
    make_runtime,
):
    """Given an interrupted resumed effect, when recovered, then earlier waits are already spent."""
    effects = []
    visits = []

    async def write(arguments):
        effects.append(arguments.value)
        raise asyncio.CancelledError

    async def inspect_first(context, call_next):
        visits.append(context.assignment.event_id)
        if not context.children:
            child = ModelCallRequestEvent(session_id=context.session_id, prompt="Inspect")
            return Wait(
                children=(ChildCallRequest(key="inspect", request=child),),
                dependencies=(child.event_id,),
            )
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
    with pytest.raises(asyncio.CancelledError):
        await resumed.run(session_id="session")
    final_provider = MockModelProvider([])
    recovered, _ = await make_runtime(final_provider, extensions=extensions)
    await recovered.run(session_id="session")
    assert (await recovered.restore(session_id="session")).active_call.blocked
    assert effects == ["a"] and len(visits) == 2 and final_provider.requests == []


@pytest.mark.spec("RUN-003", "RUN-007")
@pytest.mark.diagram(
    "harness-runtime-execution-recovery:receipt", "harness-runtime-execution-recovery:claim"
)
@pytest.mark.parametrize("race", ["expiry", "claim", "uncertain"])
async def test_receipt_arriving_after_a_read_miss_prevents_expiry_or_execution(
    make_runtime, make_store, store_proxy, storage_clock, race
):
    """Given a concurrent receipt, when expiring or claiming, then accepted evidence wins."""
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
                assignment = next(
                    entry.event
                    for entry in history
                    if isinstance(entry.event, ToolAssignmentEvent)
                    and entry.event.event_id == kwargs["assignment_id"]
                )
                if race == "uncertain":
                    request = next(
                        entry.event
                        for entry in history
                        if isinstance(entry.event, ToolCallRequestEvent)
                        and entry.event.call_id == assignment.call_id
                    )
                    await self.store.claim_tool_call(
                        session_id=kwargs["session_id"], request=request, owner=self.owner
                    )
                await self.store.enqueue(
                    session_id=kwargs["session_id"],
                    item=ToolReceipt(
                        session_id=kwargs["session_id"],
                        call_id=assignment.call_id,
                        assignment_id=assignment.event_id,
                        result=7,
                    ),
                )
                if race in {"expiry", "uncertain"}:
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
    assert tool.outcome == "succeeded" and tool.tool_result.result == 7
    assert effects == [] and session.active_call is None


@pytest.mark.spec("RUN-002", "RUN-007")
@pytest.mark.diagram(
    "harness-runtime-execution-recovery:receipt", "harness-runtime-execution-recovery:finalize"
)
async def test_final_acknowledgement_cannot_rewrite_the_authoritative_receipt_time(
    make_store, tool_session, storage_clock, altered
):
    """Given a receipt, when acknowledging a changed timestamp, then reject all writes."""
    session, request, assignment = tool_session
    store = make_store()
    await store.initialize()
    await store.create_session(event=session.history[0])
    assert await store.acquire_run(session_id="session", owner="worker", lease_seconds=60)
    events = (*session.history[1:], assignment)
    await store.append(
        session_id="session",
        owner="worker",
        lease_seconds=60,
        expected_next_index=1,
        events=events,
    )
    session = session.accept(assignment)
    staged = await store.stage_result(
        session_id="session",
        owner="worker",
        lease_seconds=60,
        response=ToolReceipt(
            session_id="session",
            call_id=request.call_id,
            assignment_id=assignment.event_id,
            result=7,
        ),
    )
    final = session.accept_receipt(staged.response).calls[request.call_id].tool_result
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
            assignment_id=call.assignment.event_id,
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
    assert tool.outcome == "succeeded" and tool.tool_result.result == 7
    assert visits == ["a"] and session.active_call is None
