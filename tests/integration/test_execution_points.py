from dataclasses import replace
from datetime import UTC, datetime

import pytest

from duraagent.harness.domain import (
    ModelCallRequestEvent,
    ResumeRequestedEvent,
    SessionChoices,
    ToolProposal,
)
from duraagent.harness.extensions.api import CallContributions, Extension
from duraagent.harness.extensions.arithmetic import arithmetic
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.runtime import Await, ModelResponse, create_runtime
from duraagent.harness.testing import MockModelProvider
from duraagent.services.infrastructure.storage.sqlite import SqliteStore


def response(content="", *, tool=False):
    return ModelResponse(
        session_id="template",
        call_id="template",
        content=content,
        tool_calls=(ToolProposal(proposal_id="add", name="add", arguments={"left": 2, "right": 3}),)
        if tool
        else (),
    )


@pytest.mark.parametrize("family", ["model", "tool"])
async def test_wrapper_points_keep_same_keys_and_results_independent_across_restart(
    tmp_path, family
):
    visits = []

    def wrapper(index):
        async def execute(context, call_next):
            if isinstance(context.request, ModelCallRequestEvent) and context.request.prompt:
                return await call_next(context)
            point = f"checks:{family}_call:wrap:{index}"
            assert context.point == point
            visits.append((point, tuple(call.request.origin.point for call in context.derived)))
            if not context.derived:
                return Await(
                    calls=(
                        context.derive(
                            ModelCallRequestEvent(
                                session_id=context.session_id, prompt=f"check-{index}"
                            ),
                            key="check",
                        ),
                    )
                )
            assert len(context.derived) == 1
            assert context.derived[0].request.origin.point == point
            assert context.derived[0].result.content == f"result-{index}"
            return await call_next(context)

        return execute

    checks = Extension(
        id="checks",
        version="1",
        **{f"{family}_call": CallContributions(wrappers=(wrapper(0), wrapper(1)))},
    )
    extensions = (arithmetic(), checks)
    scripted = [response("result-0"), response("result-1"), response("done")]
    if family == "tool":
        scripted.insert(0, response(tool=True))
    provider = MockModelProvider(scripted)
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    await store.initialize()
    for turn in range(12):
        runtime = create_runtime(
            store=store,
            tool_executions=store,
            provider=provider,
            extensions=extensions,
            default_session_config=SessionChoices(max_operations_per_run=1),
        )
        if turn == 0:
            await runtime.submit_message(session_id="session", content="Work")
        else:
            await runtime.submit_event(ResumeRequestedEvent(session_id="session"))
        await runtime.run(session_id="session")
        session = await runtime.restore(session_id="session")
        if session.next_request() is None:
            break
    assert session.next_request() is None
    assert len(provider.requests) == (3 if family == "model" else 4)
    derived = [
        call
        for call in session.calls.values()
        if call.request.origin is not None and call.request.origin.status == "executing"
    ]
    assert len(derived) == 2 and all(call.finished for call in derived)
    assert {call.request.origin.point for call in derived} == {
        f"checks:{family}_call:wrap:0",
        f"checks:{family}_call:wrap:1",
    }
    assert all(not points or points == (point,) for point, points in visits)


async def test_wrapper_cannot_impersonate_another_bound_point(tmp_path):
    async def impersonate(context, call_next):
        request = context.derive(
            ModelCallRequestEvent(session_id=context.session_id, prompt="Inspect"),
            key="check",
        )
        return Await(
            calls=(
                replace(
                    request,
                    origin=replace(request.origin, point="checks:model_call:wrap:1"),
                ),
            )
        )

    async def next_wrapper(context, call_next):
        return await call_next(context)

    extension = Extension(
        id="checks",
        version="1",
        model_call=CallContributions(wrappers=(impersonate, next_wrapper)),
    )
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=MockModelProvider([]),
        extensions=(extension,),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(ValueError, match="bound processing point"):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    assert len(session.calls) == 1
    assert next(iter(session.calls.values())).outcome == "failed"


async def test_approval_works_with_an_explicit_inquiry_capability_selection(tmp_path):
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    provider = MockModelProvider([response(tool=True), response("5")])
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(arithmetic(), builtin(require_approval=("add",))),
        default_session_config=SessionChoices(tools=("add", "inquire")),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Add")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    inquiry = next(call for call in session.calls.values() if call.pending_assignment is not None)
    await runtime.submit_tool_result(
        session_id="session",
        call_id=inquiry.request.call_id,
        assignment_id=inquiry.assignment.event_id,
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
