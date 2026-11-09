"""Runtime derivation contracts using real execution and durable storage."""

from typing import ClassVar

import pytest

from duraagent.harness.domain import ModelCallRequestEvent, SessionChoices
from duraagent.harness.extensions.api import CallContributions, Extension
from duraagent.harness.runtime import Continue, ModelResponse
from duraagent.harness.testing import MockModelProvider


@pytest.mark.spec("POL-001", "DEP-003")
def test_await_requires_at_least_one_derived_request():
    """Given a processing decision, when no work is proposed, then it cannot suspend progress."""
    from duraagent.harness.runtime import Await

    with pytest.raises(ValueError):
        Await(calls=())


@pytest.mark.spec("POL-001", "POL-002", "DEP-003", "DEP-004", "SES-004", "ARC-001")
@pytest.mark.architecture("Runtime")
@pytest.mark.terms("Policy")
@pytest.mark.diagram(
    "harness-domain-model:policy",
    "harness-call-progress:derive",
    "harness-call-progress:policy",
    "harness-call-progress:final",
    "harness-runtime-execution-recovery:derive",
    "harness-runtime-execution-recovery:continue",
    "harness-runtime-execution-recovery:derived-continuation",
)
async def test_before_reentry_keeps_results_local_and_preserves_partial_registration(make_runtime):
    """Given two processing points, when restarted, then each resumes with only its own results."""
    from duraagent.harness.domain import ResumeRequestedEvent
    from duraagent.harness.runtime import Await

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
@pytest.mark.diagram("harness-session-progress:suspend")
async def test_derived_request_commit_survives_lost_ack_without_a_companion_wait(
    make_runtime, make_store, store_proxy
):
    """Given an accepted derived request, when its acknowledgement is lost, then resume one Call."""
    from duraagent.harness.runtime import Await

    class Interrupt(store_proxy):
        async def append(self, **kwargs):
            result = await super().append(**kwargs)
            if any(
                isinstance(event, ModelCallRequestEvent) and event.origin is not None
                for event in kwargs["events"]
            ):
                raise RuntimeError("derived request persisted")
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
    with pytest.raises(RuntimeError, match="derived request persisted"):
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
