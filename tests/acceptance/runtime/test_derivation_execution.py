"""Derived work resumes through real execution and durable storage."""

import asyncio
from dataclasses import dataclass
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
    ToolResponse,
    ToolResultEvent,
)
from duraagent.harness.extensions.api import (
    BoundTool,
    CallContributions,
    Extension,
    ToolDefinition,
)
from duraagent.harness.runtime import Await, Continue, ModelResponse
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider

pytestmark = pytest.mark.acceptance


@pytest.mark.requirement("EXT-008", "DEP-003")
def test_await_requires_at_least_one_derived_request():
    """Given a processing decision, when no work is proposed, then it cannot suspend progress."""
    with pytest.raises(ValueError):
        Await(calls=())


@pytest.mark.requirement("EXT-008", "EXT-009", "DEP-003", "DEP-004", "SES-004", "ARC-001")
@pytest.mark.architecture("Runtime")
@pytest.mark.mechanism("Interceptor")
@pytest.mark.diagram(
    "harness/extensions/contracts.class:interception",
    "harness/execution/call-execution.activity:derive",
    "harness/execution/call-execution.activity:before",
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

        async def intercept(self, session, call_id, point, *, report=None):
            call = session.call(call_id)
            if call.request.prompt is not None:
                return Continue()
            received = call.received(point.point)
            visits.append((self.id, tuple(work.request.origin.point for work in received)))
            assert all(work.request.origin.point == self.id for work in received)
            for key in ("first", "second"):
                found = next((work for work in received if work.request.origin.key == key), None)
                if found is None:
                    return Await(
                        calls=(
                            session.derive_call(
                                call_id,
                                ModelCallRequestEvent(
                                    session_id=session.session_id, prompt=f"{self.id}/{key}"
                                ),
                                point=point.point,
                                key=key,
                            ),
                        )
                    )
                assert found.result is not None
            return Continue(
                events=(
                    ContributedEvent(
                        session_id=session.session_id,
                        call_id=call_id,
                        origin_id=point.origin_id,
                        origin_version=point.origin_version,
                        hook=point.hook,
                        phase=point.phase,
                        name="checked",
                        value=self.id,
                    ),
                )
            )

    extension = Extension(
        id="checks",
        version="1",
        model_call=CallContributions(interceptors=(Check("alpha"), Check("beta"))),
    )
    initial = MockModelProvider([])
    runtime, _ = await make_runtime(
        initial,
        extensions=(extension,),
        config=SessionChoices(model=MOCK_MODEL, max_operations_per_run=1),
    )
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    suspended = await runtime.restore(session_id="session")
    assert len(suspended.calls) == 2 and initial.requests == []
    source = next(call for call in suspended.calls.values() if call.request.origin is None)
    assert source.waiting and source.start is None and source.result is None
    assert len(source.received("alpha")) == 1
    assert source.received("alpha")[0].request.prompt == "alpha/first"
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
        if (await resumed.restore(session_id="session")).quiescent:
            break
    finished = await resumed.restore(session_id="session")
    assert finished.active_call is None
    assert finished.calls == {}
    assert sum(isinstance(event, ModelCallRequestEvent) for event in finished.history) == 5
    assert len(provider.requests) == 5
    assert {request.prompt for request in provider.requests[:-1]} == {
        "alpha/first",
        "alpha/second",
        "beta/first",
        "beta/second",
    }
    assert visits.count(("alpha", ())) == 1
    assert visits.count(("beta", ())) == 1


@pytest.mark.requirement("DEP-003", "DEP-004", "RUN-003")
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
    assert finished.calls == {} and finished.quiescent
    assert sum(isinstance(event, ModelCallRequestEvent) for event in finished.history) == 2
    assert len(provider.requests) == 2


@pytest.mark.requirement(
    "DEP-002", "DEP-003", "MOD-001", "EXT-008", "RUN-002", "RUN-003", "EXT-005"
)
@pytest.mark.terms("Derivation", "Waiting for derived calls")
@pytest.mark.diagram(
    "harness/domain/session-progress.activity:session",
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

    async def lookup(arguments, *, session_id, call_id):
        effects.append("lookup")
        return "local value"

    def check(session, call_id, execution_point):
        work = session.call(call_id).received(execution_point.point)
        if not work:
            return Await(
                calls=(
                    session.derive_call(
                        call_id,
                        ModelCallRequestEvent(session_id=session.session_id, prompt="Inspect"),
                        point=execution_point.point,
                        key="inspect",
                    ),
                )
            )
        assert len(work) == 2
        assert all(call.finished for call in work)
        received.append(tuple(call.request.call_id for call in work))
        return Continue()

    class Check:
        id = "check"
        version = "1"
        phases = ("before",)
        binding: ClassVar[dict] = {}

        async def intercept(self, session, call_id, execution_point, *, report=None):
            if session.call(call_id).request.origin is not None:
                return Continue()
            before_visits.append(call_id)
            return check(session, call_id, execution_point) if point == "before" else Continue()

    async def invoke(session, call_id, execution_point, call_next):
        if session.call(call_id).request.origin is None and point == "execution":
            decision = check(session, call_id, execution_point)
            if isinstance(decision, Await):
                return decision
        return await call_next()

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
                tool_calls=(ModelToolCall(tool_call_id="lookup", name="lookup", arguments={}),),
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
    assert finished.calls == {} and finished.quiescent
    assert finished.next_request() is None
    assert finished.history[: len(suspended.history)] == suspended.history
    assert effects == ["lookup"]
    assert received == [(model.request.call_id, tool.request.call_id)]
    assert len(before_visits) == (2 if point == "before" else 1)
    for call in (source, model, tool):
        starts = [
            event
            for event in finished.history
            if isinstance(event, CallStartedEvent) and event.call_id == call.request.call_id
        ]
        assert len(starts) == 1
        if call.start is not None:
            assert starts == [call.start]
    assert {
        event.call_id
        for event in finished.history
        if isinstance(event, ModelResultEvent | ToolResultEvent)
    } == set(suspended.calls)
    assert len(resumed_provider.requests) == 1
    assert resumed_provider.requests[0].prompt is None
    assert resumed_provider.requests[0].events == (admission.item,)
