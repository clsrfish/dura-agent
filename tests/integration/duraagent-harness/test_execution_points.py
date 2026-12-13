"""Execution-point ordering, policy composition, and lifecycle boundaries."""

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from duraagent.harness.domain import (
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelToolCall,
    ResumeRequestedEvent,
    SessionChoices,
)
from duraagent.harness.extensions.api import Extension
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.runtime import Await, Continue, ModelResponse, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from tests._support import local_tools
from tests._support.spec import spec


def response(content="", *, tool=False):
    return ModelResponse(
        session_id="template",
        call_id="template",
        content=content,
        tool_calls=(
            ModelToolCall(tool_call_id="add", name="add", arguments={"left": 2, "right": 3}),
        )
        if tool
        else (),
    )


@spec(
    given="two before-interceptors sharing a key",
    when="restarted",
    then="results stay isolated",
)
@pytest.mark.parametrize("family", ["model", "tool"])
async def test_interceptor_points_keep_same_keys_and_results_independent_across_restart(
    tmp_path, family
):
    visits = []

    def make_check(index):
        class _Check:
            id = f"check-{index}"
            version = "1"
            phases = ("before",)

            @property
            def binding(self):
                return {}

            async def intercept(self, session, call_id, point, *, report=None):
                call = session.call(call_id)
                if isinstance(call.request, ModelCallRequestEvent) and call.request.prompt:
                    return Continue()
                name = f"check-{index}"
                assert point.point == name
                derived = call.received(point.point)
                visits.append((name, tuple(item.request.origin.point for item in derived)))
                if not derived:
                    return Await(
                        calls=(
                            session.derive_call(
                                call_id,
                                ModelCallRequestEvent(
                                    session_id=session.session_id, prompt=f"check-{index}"
                                ),
                                key="check",
                                point=point.point,
                            ),
                        )
                    )
                assert len(derived) == 1
                assert derived[0].request.origin.point == name
                assert derived[0].result.content == f"result-{index}"
                return Continue()

        return _Check()

    checks = Extension(
        id="checks",
        version="1",
        model_call=(make_check(0), make_check(1)) if family == "model" else (),
        tool_call=(make_check(0), make_check(1)) if family == "tool" else (),
    )
    extensions = (local_tools.extension(), checks)
    scripted = [response("result-0"), response("result-1"), response("done")]
    if family == "tool":
        scripted.insert(0, response(tool=True))
    provider = MockModelProvider(scripted)
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    await store.initialize()
    session = None
    for turn in range(12):
        runtime = create_runtime(
            store=store,
            tool_executions=store,
            extensions=(*extensions, provider.extension()),
            default_session_config=SessionChoices(model=MOCK_MODEL, max_operations_per_run=1),
        )
        if turn == 0:
            await runtime.submit_message(session_id="session", content="Work")
        else:
            await runtime.submit_event(ResumeRequestedEvent(session_id="session"))
        await runtime.run(session_id="session")
        session = await runtime.restore(session_id="session")
        if session.next_request() is None:
            break
    assert session is not None
    assert session.next_request() is None
    assert len(provider.requests) == (3 if family == "model" else 4)
    derived = [
        event
        for event in session.history
        if isinstance(event, ModelCallRequestEvent)
        and event.origin is not None
        and event.origin.status == "before"
    ]
    assert len(derived) == 2 and session.calls == {} and session.quiescent
    assert {request.origin.point for request in derived if request.origin is not None} == {
        "check-0",
        "check-1",
    }
    assert all(not points or points == (point,) for point, points in visits)


@spec(
    given="an interceptor targeting another point",
    when="run",
    then="ValueError fails the call",
)
async def test_interceptor_cannot_impersonate_another_bound_point(tmp_path):

    class _Impersonate:
        id = "check-0"
        version = "1"
        phases = ("before",)

        @property
        def binding(self):
            return {}

        async def intercept(self, session, call_id, point, *, report=None):
            request = session.derive_call(
                call_id,
                ModelCallRequestEvent(session_id=session.session_id, prompt="Inspect"),
                key="check",
                point=point.point,
            )
            return Await(
                calls=(
                    replace(
                        request,
                        origin=replace(request.origin, point="check-1"),
                    ),
                )
            )

    class _Other:
        id = "check-1"
        version = "1"
        phases = ("before",)

        @property
        def binding(self):
            return {}

        async def intercept(self, session, call_id, point, *, report=None):
            return Continue()

    extension = Extension(
        id="checks",
        version="1",
        model_call=(_Impersonate(), _Other()),
    )
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            extension,
            MockModelProvider([]).extension(),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(ValueError, match="bound processing coordinates"):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    assert session.calls == {}
    assert (
        next(event for event in session.history if isinstance(event, ModelResultEvent)).outcome
        == "failed"
    )


@spec(
    given="an after-interceptor mutating report",
    when="retried",
    then="original output commits",
)
async def test_after_interceptor_corruption_cannot_replace_staged_output(tmp_path):

    class CorruptResult:
        id = "corrupt"
        version = "1"
        phases = ("after",)
        attempted = False

        @property
        def binding(self):
            return {}

        async def intercept(self, session, call_id, point, *, report=None):
            if not self.attempted:
                self.attempted = True
                object.__setattr__(report, "content", "Rewritten")
            return Continue()

    extension = Extension(id="policy", version="1", model_call=(CorruptResult(),))
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    provider = MockModelProvider([response("Original")])
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            extension,
            provider.extension(),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises((TypeError, ValueError)):
        await runtime.run(session_id="session")
    restored = await runtime.restore(session_id="session")
    assert restored.active_call is not None and restored.active_call.result is None
    await runtime.run(session_id="session")
    finished = await runtime.restore(session_id="session")
    last_event = finished.history[-1]
    assert isinstance(last_event, ModelResultEvent)
    assert last_event.content == "Original" and finished.quiescent
    assert len(provider.requests) == 1


@spec(
    given="an observer mutating and raising",
    when="run",
    then="committed output stays intact",
)
async def test_observer_corruption_and_failure_cannot_replace_committed_output(tmp_path, caplog):
    observed = []

    async def corrupt(envelope, call_next):
        if isinstance(envelope.event, ModelResultEvent):
            observed.append(envelope.event.event_id)
            object.__setattr__(envelope.event, "content", "Rewritten")
            raise RuntimeError("observer unavailable")
        return await call_next(envelope)

    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    provider = MockModelProvider([response("Original")])
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            Extension(id="observer", version="1", event_commit=(corrupt,)),
            provider.extension(),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    finished = await runtime.restore(session_id="session")
    assert observed == [finished.history[-1].event_id]
    last_event = finished.history[-1]
    assert isinstance(last_event, ModelResultEvent)
    assert last_event.content == "Original" and finished.quiescent
    assert "observer unavailable" in caplog.text
    assert len(provider.requests) == 1


@spec(
    given="explicit add and inquire tools",
    when="approved",
    then="tool runs cleanly",
)
async def test_approval_works_with_an_explicit_inquiry_capability_selection(tmp_path):
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    provider = MockModelProvider([response(tool=True), response("5")])
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            local_tools.extension(),
            builtin(require_approval=("add",)),
            provider.extension(),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL, tools=("add", "inquire")),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Add")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    inquiry = next(
        call
        for call in session.calls.values()
        if call.request.kind == "tool" and not call.finished and call.start is not None
    )
    await runtime.submit_tool_result(
        session_id="session",
        call_id=inquiry.request.call_id,
        result={"answer": True},
    )
    await runtime.run(session_id="session")
    finished = await runtime.restore(session_id="session")
    assert finished.active_call is None
    assert {tool.name for tool in provider.requests[0].tools} == {"add", "inquire"}
    assert all(
        getattr(event, "call_id", None) != inquiry.request.call_id
        for event in provider.requests[-1].events
    )
