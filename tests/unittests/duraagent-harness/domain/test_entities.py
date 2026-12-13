"""Domain entity lifecycle and identity invariants."""

from contextlib import suppress
from dataclasses import replace

import pytest

from duraagent.harness.domain import (
    CallStartedEvent,
    ModelCallRequestEvent,
    Session,
    ToolResultEvent,
)
from duraagent.harness.runtime import ToolResultSpec
from tests._support.spec import spec


@spec(
    given="a started Call",
    when="a result is accepted",
    then="and only then it is completed",
)
@pytest.mark.contract
def test_completed_status_requires_a_final_result(policy_session, finish_model):
    from duraagent.harness.domain import CallStartedEvent

    session, source = policy_session
    request = session.derive_call(
        source.call_id,
        ModelCallRequestEvent(session_id="session", prompt="Inspect"),
        point="policy",
        key="inspect",
    )
    session = session.accept(request)
    assert session.calls[request.call_id].status == "before"
    session = session.accept(CallStartedEvent(session_id="session", call_id=request.call_id))
    assert session.calls[request.call_id].status == "executing"
    assert session.calls[request.call_id].result is None
    result = finish_model(request)
    session = Session.replay(session.accept(result).history)
    assert session.calls[request.call_id].status == "completed"
    assert session.calls[request.call_id].result == result
    with pytest.raises(ValueError):
        session.accept(finish_model(request))


@spec(
    given="an unstarted model Call",
    when="success is claimed",
    then="require a start fact",
)
@pytest.mark.contract
def test_success_cannot_skip_model_execution_start(make_session, finish_model):
    request = ModelCallRequestEvent(session_id="session")
    session = make_session(request)
    with pytest.raises(ValueError):
        session.accept(finish_model(request))
    assert session.call(request.call_id).status == "before"


@spec(
    given="either family",
    when="execution begins",
    then="the same start fact drives its state",
)
@pytest.mark.contract
@pytest.mark.parametrize("kind", ["model", "tool"])
def test_call_families_share_request_start_result_lifecycle(
    kind, policy_session, tool_session, finish_model, receipt_time
):
    if kind == "model":
        session, source = policy_session
        request = session.derive_call(
            source.call_id,
            ModelCallRequestEvent(session_id="session", prompt="Inspect"),
            point="policy",
            key="inspect",
        )
        session = session.accept(request)
        start = CallStartedEvent(session_id="session", call_id=request.call_id)
        response = finish_model(request)
    else:
        session, request, start = tool_session
        response = ToolResultEvent(
            session_id="session",
            call_id=request.call_id,
            received_at=receipt_time,
            result=7,
        )
    before = session.call(request.call_id)
    assert before.request == request and before.request.kind == kind
    history = session.history
    with suppress(AttributeError, TypeError):
        before.request = replace(request, call_id="changed-view")
    assert session.history == history
    before = session.call(request.call_id)
    assert before.request == request
    assert before.status == "before" and before.start is None and before.result is None
    running = session.accept(start)
    call = running.call(request.call_id)
    assert call.start == start
    assert call.status == "executing" and call.request.call_id == start.call_id
    assert call.request == request and call.result is None
    with pytest.raises(ValueError):
        running.accept(
            replace(
                start,
                event_id="second-start",
            )
        )
    completed = running.accept(response)
    final = completed.call(request.call_id)
    assert final.request.kind == kind
    assert final.status == "completed" and final.start == start and final.result == response
    assert before.status == "before" and call.status == "executing"
    assert Session.replay(completed.history).call(request.call_id).request == request
    assert Session.replay(completed.history).calls == completed.calls


@spec(
    given="a Model request",
    when="tool-only constraints are supplied",
    then="reject atomically",
)
@pytest.mark.contract
def test_model_start_cannot_carry_tool_result_constraints(make_session):
    request = ModelCallRequestEvent(session_id="session")
    session = make_session(request)
    with pytest.raises(ValueError):
        session.accept(
            CallStartedEvent(
                session_id="session", call_id=request.call_id, result_spec=ToolResultSpec()
            )
        )
    assert session.call(request.call_id).status == "before"


@spec(
    given="no delivery",
    when="finalizing a tool",
    then="only definitive failure is allowed",
)
@pytest.mark.contract
def test_undispatched_tool_can_fail_but_cannot_claim_success(tool_session):
    session, request, _ = tool_session
    with pytest.raises(ValueError):
        session.accept(
            ToolResultEvent(
                session_id="session",
                call_id=request.call_id,
                outcome="succeeded",
                result=1,
            )
        )
    failed = session.accept(
        ToolResultEvent(
            session_id="session",
            call_id=request.call_id,
            outcome="failed",
            result="denied",
        )
    )
    assert failed.calls[request.call_id].outcome == "failed"


@spec(
    given="a finished tool",
    when="another result arrives",
    then="the original outcome stays final",
)
@pytest.mark.contract
@pytest.mark.parametrize("outcome", ["succeeded", "failed"])
def test_finished_tool_retains_its_original_outcome(tool_session, receipt_time, outcome):
    session, request, dispatch = tool_session
    result = ToolResultEvent(
        session_id="session",
        call_id=request.call_id,
        received_at=receipt_time,
        outcome=outcome,
        result=7 if outcome == "succeeded" else "Rejected",
    )
    finished = session.accept(dispatch, result)
    with pytest.raises(ValueError):
        finished.accept(replace(result, event_id="another", result=8))
    assert finished.calls[request.call_id].result == result
    assert finished.calls[request.call_id].start == dispatch
