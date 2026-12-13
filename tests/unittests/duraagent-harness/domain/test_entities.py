"""Domain entity lifecycle and identity invariants."""

from contextlib import suppress
from dataclasses import replace
from datetime import timedelta

import pytest

from duraagent.harness.domain import (
    CallStartedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    Session,
    ToolResponse,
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
    given="recorded tool input",
    when="a public view is edited",
    then="the original work is intact",
)
@pytest.mark.contract
@pytest.mark.parametrize("view", ["call", "model-result"])
def test_tool_input_views_cannot_rewrite_committed_work(tool_session, view):
    session, request, _ = tool_session
    before = session.history
    if view == "call":
        arguments = session.calls[request.call_id].request.arguments
    else:
        arguments = session.call(request.origin.call_id).result.tool_calls[0].arguments
    with suppress(TypeError):
        arguments["key"] = "changed"
    assert session.history == before
    assert session.calls[request.call_id].request.arguments == {"key": "a"}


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
    given="a requested Call",
    when="a result belongs elsewhere",
    then="no state advances",
)
@pytest.mark.contract
@pytest.mark.parametrize("kind", ["model", "tool"])
@pytest.mark.parametrize("fault", ["family"])
def test_call_rejects_foreign_identity_or_call_family(
    make_session, start_model, finish_model, tool_session, kind, fault
):
    if kind == "model":
        request = ModelCallRequestEvent(session_id="session")
        session = make_session(request, start_model(request))
        _result = finish_model(request)
        wrong_family = ToolResultEvent(
            session_id="session", call_id=request.call_id, outcome="failed", result="no"
        )
    else:
        session, request, _ = tool_session
        _result = ToolResultEvent(
            session_id="session", call_id=request.call_id, outcome="failed", result="no"
        )
        wrong_family = ModelResultEvent(
            session_id="session", call_id=request.call_id, content="wrong family"
        )
    invalid = wrong_family
    before = session.history
    with pytest.raises(ValueError):
        session.accept(invalid)
    assert session.history == before and (not session.calls[request.call_id].finished)


@spec(
    given="a Tool request",
    when="its start is invalid or repeated",
    then="reject",
)
@pytest.mark.contract
@pytest.mark.parametrize("fault", ["missing-spec", "duplicate"])
def test_tool_start_requires_its_result_spec_and_cannot_repeat(tool_session, fault):
    session, request, dispatch = tool_session
    if fault == "duplicate":
        session = session.accept(dispatch)
        changes = {"event_id": "duplicate"}
    elif fault == "missing-spec":
        changes = {"result_spec": None}
    else:
        changes = {"result_spec": {"result_schema": {}}}
    before = session.history
    with pytest.raises(ValueError):
        session.accept(replace(dispatch, **changes))
    assert session.history == before
    assert session.calls[request.call_id].request.arguments == {"key": "a"}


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
    given="an executor failure",
    when="admitted",
    then="start and receipt constraints still apply",
)
@pytest.mark.contract
@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("timing", ["timely", "late"])
def test_failed_executor_responses_require_a_start_and_authoritative_time(
    tool_session, receipt_time, started, timing
):
    session, request, start = tool_session
    start = replace(start, result_spec=replace(start.result_spec, expires_at=receipt_time))
    if started:
        session = session.accept(start)
    report = ToolResponse(
        session_id="session",
        call_id=request.call_id,
        outcome="failed",
        result="Executor refused",
        received_at={"timely": receipt_time - timedelta(seconds=1), "late": receipt_time}[timing],
    )
    if started and timing == "timely":
        finished = session.accept(report.final_result())
        assert finished.call(request.call_id).result.result == report.result
    else:
        with pytest.raises(ValueError):
            session.accept(report.final_result())
        assert session.call(request.call_id).result is None


@spec(
    given="delivery constraints",
    when="a receipt violates them",
    then="the Call remains pending",
)
@pytest.mark.contract
@pytest.mark.parametrize("fault", ["schema", "late"])
def test_invalid_receipt_cannot_finish_a_dispatched_tool(tool_session, receipt_time, fault):
    session, request, dispatch = tool_session
    dispatch = replace(dispatch, result_spec=replace(dispatch.result_spec, expires_at=receipt_time))
    session = session.accept(dispatch)
    result = ToolResponse(
        session_id="session",
        call_id=request.call_id,
        received_at=receipt_time - timedelta(seconds=1),
        outcome="succeeded",
        result=7,
    )
    changes = {
        "receipt": {"call_id": "another"},
        "event-id": {"call_id": dispatch.event_id},
        "schema": {"result": "not an integer"},
        "missing-time": {"received_at": None},
        "late": {"received_at": receipt_time},
        "unknown": {"outcome": "unknown"},
    }
    with pytest.raises(ValueError):
        session.accept(replace(result, **changes[fault]).final_result())
    assert session.calls[request.call_id].start == dispatch
    assert session.calls[request.call_id].result is None
    with pytest.raises(ValueError):
        session.accept(result)
    finished = session.accept(result.final_result())
    final = finished.calls[request.call_id].result
    assert final in finished.history
    assert final.result == result.result and final.outcome == result.outcome
    assert final.call_id == request.call_id
    assert finished.call(final.call_id).request.origin == request.origin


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


@spec(
    given="invalid process coordinates",
    when="proposing facts",
    then="reject the entire batch",
)
@pytest.mark.contract
@pytest.mark.parametrize("fault", ["unstarted", "wrong-cause", "missing-failure", "duplicate"])
def test_process_facts_cannot_invent_execution_or_retry_intent(
    make_session, start_model, finish_model, receipt_time, fault
):
    from duraagent.harness.domain import CallAttemptFailedEvent, CallRetryScheduledEvent

    request = ModelCallRequestEvent(session_id="session")
    session = make_session(request)
    if fault != "unstarted":
        session = session.accept(start_model(request))
    failure = CallAttemptFailedEvent(
        session_id="session", call_id=request.call_id, reason="Connection lost"
    )
    retry = CallRetryScheduledEvent(
        session_id="session",
        call_id=request.call_id,
        causation_id=request.event_id if fault == "wrong-cause" else failure.event_id,
        retry_at=receipt_time,
    )
    if fault == "duplicate":
        session = session.accept(failure, retry)
        candidate = CallRetryScheduledEvent(
            session_id="session",
            call_id=request.call_id,
            causation_id=failure.event_id,
            retry_at=receipt_time,
        )
        batch = (candidate,)
    elif fault == "missing-failure":
        batch = (retry,)
    else:
        batch = (failure, retry)
    history = session.history
    with pytest.raises(ValueError):
        session.accept(*batch)
    assert session.history == history
