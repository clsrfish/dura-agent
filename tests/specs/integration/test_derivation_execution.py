"""Runtime derivation contracts using real execution and durable storage."""

import asyncio
from dataclasses import dataclass
from typing import ClassVar

import pytest

from duraagent.harness.domain import (
    ModelCallRequestEvent,
    SessionChoices,
    ToolCallRequestEvent,
    ToolProposal,
    ToolResponse,
)
from duraagent.harness.extensions.api import (
    BoundTool,
    CallContributions,
    Extension,
    ToolDefinition,
)
from duraagent.harness.runtime import Await, Continue, ModelResponse
from duraagent.harness.testing import MockModelProvider


@pytest.mark.spec("POL-001", "DEP-003")
def test_await_requires_at_least_one_derived_request():
    """Given a processing decision, when no work is proposed, then it cannot suspend progress."""
    with pytest.raises(ValueError):
        Await(calls=())


@pytest.mark.spec("POL-001", "POL-002", "DEP-003", "DEP-004", "SES-004", "ARC-001")
@pytest.mark.architecture("Runtime")
@pytest.mark.terms("Policy")
@pytest.mark.diagram(
    "harness/domain/model.class:policy",
    "harness/execution/call-execution.activity:derive",
    "harness/execution/call-execution.activity:policy",
    "harness/execution/call-execution.activity:final",
    "harness/execution/execution-recovery.activity:derived-continuation",
)
async def test_before_reentry_keeps_results_local_and_preserves_partial_registration(make_runtime):
    """Given two processing points, when restarted, then each resumes with only its own results."""
    from duraagent.harness.domain import ResumeRequestedEvent

    visits = []

    class Check:
        version = "1"
        phases = ("before",)
        binding: ClassVar[dict] = {}

        def __init__(self, identity):
            self.id = identity

        async def intercept(self, context):
            if context.request.prompt is not None:
                return Continue()
            visits.append((self.id, tuple(call.request.origin.point for call in context.derived)))
            assert all(call.request.origin.point == self.id for call in context.derived)
            for key in ("first", "second"):
                found = next(
                    (call for call in context.derived if call.request.origin.key == key), None
                )
                if found is None:
                    return Await(
                        calls=(
                            context.derive(
                                ModelCallRequestEvent(
                                    session_id=context.session_id, prompt=f"{self.id}/{key}"
                                ),
                                key=key,
                            ),
                        )
                    )
                assert found.result is not None
            return Continue(events=(context.event("checked", self.id),))

    extension = Extension(
        id="checks",
        version="1",
        model_call=CallContributions(interceptors=(Check("alpha"), Check("beta"))),
    )
    initial = MockModelProvider([])
    runtime, _ = await make_runtime(
        initial, extensions=(extension,), config=SessionChoices(max_operations_per_run=1)
    )
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    suspended = await runtime.restore(session_id="session")
    assert len(suspended.calls) == 2 and initial.requests == []
    assert not any(
        type(event).__name__ == "PrerequisitesRequiredEvent" for event in suspended.history
    )
    provider = MockModelProvider(
        [
            ModelResponse(session_id="template", call_id="template", content=content)
            for content in ("alpha/first", "alpha/second", "beta/first", "beta/second", "done")
        ]
    )
    resumed, _ = await make_runtime(provider, extensions=(extension,))
    for _ in range(16):
        await resumed.submit_event(ResumeRequestedEvent(session_id="session"))
        await resumed.run(session_id="session")
        if all(
            call.finished for call in (await resumed.restore(session_id="session")).calls.values()
        ):
            break
    finished = await resumed.restore(session_id="session")
    assert finished.active_call is None
    assert len(finished.calls) == 5
    assert len(provider.requests) == 5
    assert {request.prompt for request in provider.requests[:-1]} == {
        "alpha/first",
        "alpha/second",
        "beta/first",
        "beta/second",
    }
    assert visits.count(("alpha", ())) == 1
    assert visits.count(("beta", ())) == 1


@pytest.mark.spec("DEP-003", "DEP-004", "RUN-003")
@pytest.mark.diagram("harness/execution/session-execution.activity:suspend")
async def test_derived_request_commit_survives_lost_ack_without_a_companion_wait(
    make_runtime, make_store, store_proxy
):
    """Given an accepted derived request, when its acknowledgement is lost, then resume one Call."""

    class Interrupt(store_proxy):
        async def append(self, **kwargs):
            result = await super().append(**kwargs)
            if any(
                isinstance(event, ModelCallRequestEvent) and event.origin is not None
                for event in kwargs["events"]
            ):
                raise asyncio.CancelledError
            return result

    class Check:
        id = "check"
        version = "1"
        phases = ("before",)
        binding: ClassVar[dict] = {}

        async def intercept(self, context):
            if context.request.prompt is not None or context.derived:
                return Continue()
            return Await(
                calls=(
                    context.derive(
                        ModelCallRequestEvent(session_id=context.session_id, prompt="Inspect"),
                        key="inspect",
                    ),
                )
            )

    extension = Extension(
        id="check", version="1", model_call=CallContributions(interceptors=(Check(),))
    )
    runtime, _ = await make_runtime(
        MockModelProvider([]), extensions=(extension,), store=Interrupt(make_store())
    )
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(asyncio.CancelledError):
        await runtime.run(session_id="session")
    persisted = await runtime.restore(session_id="session")
    assert len(persisted.calls) == 2
    source = next(call for call in persisted.calls.values() if call.request.origin is None)
    assert source.waiting and source.result is None
    provider = MockModelProvider(
        [
            ModelResponse(session_id="template", call_id="template", content="inspected"),
            ModelResponse(session_id="template", call_id="template", content="done"),
        ]
    )
    resumed, _ = await make_runtime(provider, extensions=(extension,))
    await resumed.run(session_id="session")
    finished = await resumed.restore(session_id="session")
    assert len(finished.calls) == 2 and finished.active_call is None
    assert len(provider.requests) == 2


@pytest.mark.spec("DEP-002", "DEP-003", "MOD-001", "POL-001", "RUN-002", "RUN-003", "EXT-005")
@pytest.mark.terms("Derivation", "Waiting for derived calls")
@pytest.mark.diagram(
    "harness/domain/session-progress.activity:return",
    "harness/domain/session-progress.activity:proposals",
    "harness/execution/execution-recovery.activity:staged-result",
    "harness/execution/call-execution.activity:consumer-wait",
)
@pytest.mark.parametrize("point", ["before", "execution"])
async def test_local_model_tool_results_resume_the_same_point_after_staging_interruption(
    make_runtime, make_store, store_proxy, point
):
    """Given local Model/Tool work, when staging is interrupted, then resume only its recipient."""
    effects = []
    before_visits = []
    received = []

    @dataclass(frozen=True)
    class NoArguments:
        pass

    async def lookup(arguments):
        effects.append("lookup")
        return "local value"

    def check(context):
        if not context.derived:
            return Await(
                calls=(
                    context.derive(
                        ModelCallRequestEvent(session_id=context.session_id, prompt="Inspect"),
                        key="inspect",
                    ),
                )
            )
        assert len(context.derived) == 2
        assert all(call.finished for call in context.derived)
        received.append(tuple(call.request.call_id for call in context.derived))
        return Continue()

    class Check:
        id = "check"
        version = "1"
        phases = ("before",)
        binding: ClassVar[dict] = {}

        async def intercept(self, context):
            if context.request.origin is not None:
                return Continue()
            before_visits.append(context.request.call_id)
            return check(context) if point == "before" else Continue()

    async def invoke(context, call_next):
        if context.request.origin is None and point == "execution":
            decision = check(context)
            if isinstance(decision, Await):
                return decision
        return await call_next(context)

    extension = Extension(
        id="checks",
        version="1",
        tools=(
            BoundTool(
                definition=ToolDefinition(name="lookup"),
                arguments_type=NoArguments,
                handler=lookup,
            ),
        ),
        model_call=CallContributions(interceptors=(Check(),), wrappers=(invoke,)),
    )

    class Interrupt(store_proxy):
        async def stage_result(self, **kwargs):
            staged = await super().stage_result(**kwargs)
            if isinstance(kwargs["response"], ToolResponse):
                raise asyncio.CancelledError
            return staged

    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(ToolProposal(proposal_id="lookup", name="lookup", arguments={}),),
            )
        ]
    )
    runtime, _ = await make_runtime(
        provider, extensions=(extension,), store=Interrupt(make_store())
    )
    admission = await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(asyncio.CancelledError):
        await runtime.run(session_id="session")
    suspended = await runtime.restore(session_id="session")
    source, model, tool = suspended.calls.values()
    assert source.waiting and source.status == ("before" if point == "before" else "executing")
    assert isinstance(model.request, ModelCallRequestEvent) and model.finished
    assert isinstance(tool.request, ToolCallRequestEvent) and tool.result is None
    recipient = (
        source.request.call_id,
        source.status,
        "check" if point == "before" else "checks:model_call:wrap:0",
    )
    assert model.recipient == tool.recipient == recipient
    assert effects == ["lookup"] and received == []
    assert len(provider.requests) == 1 and provider.requests[0].prompt == "Inspect"

    resumed_provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content="done")]
    )
    resumed, _ = await make_runtime(resumed_provider, extensions=(extension,))
    await resumed.run(session_id="session")
    finished = await resumed.restore(session_id="session")
    assert tuple(finished.calls) == tuple(suspended.calls)
    assert finished.next_request() is None and all(
        call.finished for call in finished.calls.values()
    )
    assert effects == ["lookup"]
    assert received == [(model.request.call_id, tool.request.call_id)]
    assert len(before_visits) == (2 if point == "before" else 1)
    for call in (model, tool):
        recovered = finished.calls[call.request.call_id]
        assert recovered.recipient == recipient
        assert recovered.execution_id == call.execution_id
    if point == "execution":
        assert finished.calls[source.request.call_id].execution_id == source.execution_id
    assert len(resumed_provider.requests) == 1
    assert resumed_provider.requests[0].prompt is None
    assert resumed_provider.requests[0].events == (admission.item,)
