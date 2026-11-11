from contextlib import suppress
from dataclasses import replace
from datetime import timedelta
from urllib import request as urllib_request

import pytest

from duraagent.harness.domain import (
    CallStartedEvent,
    ModelCall,
    ModelCallRequestEvent,
    ModelResultEvent,
    Session,
    ToolCall,
    ToolResponse,
    ToolResultEvent,
)
from duraagent.harness.runtime import ToolResultSpec


@pytest.mark.spec("CAL-001")
@pytest.mark.terms("Call", "Call request")
@pytest.mark.diagram(
    "harness/domain/model.class:calls",
    "harness/domain/records.class:request",
    "harness/domain/call.state:request",
    "harness/execution/call-execution.activity:select",
    "harness/domain/session-progress.activity:select",
)
def test_call_requires_a_committed_request_and_only_one_root_can_be_active(make_session):
    """Given an unfinished root, when another root is proposed, then it cannot become active."""
    request = ModelCallRequestEvent(session_id="session")
    empty = make_session()
    with pytest.raises(ValueError):
        empty.call(request.call_id)
    session = empty.accept(request)
    assert empty.calls == {}
    assert isinstance(session.call(request.call_id), ModelCall)
    with pytest.raises(ValueError):
        session.accept(ModelCallRequestEvent(session_id="session"))
    assert session.active_call.request == request
    assert len(session.calls) == 1


@pytest.mark.spec("CAL-001")
@pytest.mark.parametrize("kind", ["model", "tool"])
@pytest.mark.parametrize("fault", ["session", "request", "family"])
def test_call_rejects_foreign_identity_or_call_family(
    make_session, start_model, finish_model, tool_session, kind, fault, altered
):
    """Given a requested Call, when a result belongs elsewhere, then no state advances."""
    if kind == "model":
        request = ModelCallRequestEvent(session_id="session")
        session = make_session(request, start_model(request))
        result = finish_model(request)
        wrong_family = ToolResultEvent(
            session_id="session", call_id=request.call_id, outcome="failed", result="no"
        )
    else:
        session, request, _ = tool_session
        result = ToolResultEvent(
            session_id="session",
            call_id=request.call_id,
            outcome="failed",
            result="no",
        )
        wrong_family = ModelResultEvent(
            session_id="session", call_id=request.call_id, content="wrong family"
        )
    invalid = (
        wrong_family
        if fault == "family"
        else altered(
            result,
            {"session_id" if fault == "session" else "call_id": "foreign"},
        )
    )
    before = session.history
    with pytest.raises(ValueError):
        session.accept(invalid)
    assert session.history == before and (not session.calls[request.call_id].finished)


@pytest.mark.spec("CAL-001")
@pytest.mark.terms("Final result")
@pytest.mark.diagram(
    "harness/domain/records.class:final",
    "harness/domain/call.state:final",
)
@pytest.mark.parametrize("outcome", ["succeeded", "failed"])
def test_a_finished_call_cannot_be_finished_again_or_reopened(
    make_session, start_model, finish_model, outcome
):
    """Given a final outcome, when a second result arrives, then history stays final."""
    request = ModelCallRequestEvent(session_id="session")
    result = finish_model(request, outcome=outcome)
    session = make_session(request, start_model(request), result)
    attempted = (finish_model(request, content="replacement"),)
    for event in attempted:
        with pytest.raises(ValueError):
            session.accept(event)
    assert session.history[-1] == result
    assert session.calls == {} and session.quiescent
    assert session.active_call is None


@pytest.mark.spec("CAL-002")
@pytest.mark.terms("Call", "Call request", "Model tool call", "Tool Call")
@pytest.mark.diagram(
    "harness/domain/records.class:request", "harness/domain/records.class:proposal"
)
@pytest.mark.parametrize("change", [{"name": "write"}, {"arguments": {"key": "b"}}])
def test_model_proposed_tool_input_cannot_be_replaced(tool_session, change, altered):
    """Given a model proposal, when requesting different work under its ID, then reject."""
    requested_session, request, _ = tool_session
    before_request = Session.replay(requested_session.history[:-1])
    with pytest.raises(ValueError):
        before_request.accept(altered(request, change))
    assert before_request.call(request.origin.call_id).result.tool_calls[0].arguments == {
        "key": "a"
    }


@pytest.mark.spec("CAL-002", "CAL-003")
@pytest.mark.terms("Call start")
@pytest.mark.diagram(
    "harness/domain/records.class:start",
    "harness/domain/call.state:start",
    "harness/execution/call-execution.activity:delivery",
)
@pytest.mark.parametrize("fault", ["missing-spec", "invalid-spec", "duplicate"])
def test_tool_start_requires_its_result_spec_and_cannot_repeat(tool_session, fault, altered):
    """Given a Tool request, when its start is invalid or repeated, then reject."""
    session, request, dispatch = tool_session
    if fault == "duplicate":
        session = session.accept(dispatch)
        invalid = altered(dispatch, {"event_id": "duplicate"})
    elif fault == "missing-spec":
        invalid = altered(dispatch, {"result_spec": None})
    else:
        invalid = altered(dispatch, {"result_spec": {"result_schema": {}}})
    before = session.history
    with pytest.raises(ValueError):
        session.accept(invalid)
    assert session.history == before
    assert session.calls[request.call_id].request.arguments == {"key": "a"}


@pytest.mark.spec("CAL-001", "CAL-002", "CAL-003", "CAL-004", "CAL-005", "RUN-010")
@pytest.mark.terms("Call", "Call start", "Model Call", "Tool Call")
@pytest.mark.diagram("harness/domain/records.class:start", "harness/domain/call.state:start")
@pytest.mark.parametrize("kind", ["model", "tool"])
def test_call_families_share_request_start_result_lifecycle(
    kind, policy_session, tool_session, finish_model, receipt_time
):
    """Given either family, when execution begins, then the same start fact drives its state."""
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
    family = ModelCall if kind == "model" else ToolCall
    assert isinstance(before, family) and before.request == request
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
    with pytest.raises(ValueError, match="only start once"):
        running.accept(
            replace(
                start,
                event_id="second-start",
            )
        )
    completed = running.accept(response)
    final = completed.call(request.call_id)
    assert isinstance(final, family)
    assert final.status == "completed" and final.start == start and final.result == response
    assert before.status == "before" and call.status == "executing"
    assert isinstance(Session.replay(completed.history).call(request.call_id), family)
    assert Session.replay(completed.history).calls == completed.calls


@pytest.mark.spec("CAL-001", "CAL-003")
@pytest.mark.terms("Call start")
def test_model_start_cannot_carry_tool_result_constraints(make_session):
    """Given a Model request, when tool-only constraints are supplied, then reject atomically."""
    request = ModelCallRequestEvent(session_id="session")
    session = make_session(request)
    with pytest.raises(ValueError, match="Model execution cannot carry"):
        session.accept(
            CallStartedEvent(
                session_id="session", call_id=request.call_id, result_spec=ToolResultSpec()
            )
        )
    assert session.call(request.call_id).status == "before"


@pytest.mark.spec("CAL-003", "RUN-010", "SES-002")
@pytest.mark.terms("Call start")
def test_call_identity_cannot_be_shared_by_distinct_calls(make_session, finish_model):
    """Given a completed execution, when another Call reuses its identity, then reject."""
    first = ModelCallRequestEvent(session_id="session")
    start = CallStartedEvent(session_id="session", call_id=first.call_id)
    session = make_session(first, start, finish_model(first))
    second = ModelCallRequestEvent(session_id="session", call_id=first.call_id)
    with pytest.raises(ValueError, match="Call identity"):
        session.accept(second)
    assert first in session.history and session.calls == {}


@pytest.mark.spec("CAL-003")
@pytest.mark.terms("Tool Call")
@pytest.mark.diagram("harness/execution/call-execution.activity:delivery")
def test_undispatched_tool_can_fail_but_cannot_claim_success(tool_session):
    """Given no delivery, when finalizing a tool, then only definitive failure is allowed."""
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


@pytest.mark.spec("CAL-003", "CAL-004")
@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("timing", ["missing", "timely", "late"])
def test_failed_executor_responses_require_a_start_and_authoritative_time(
    tool_session, receipt_time, started, timing
):
    """Given an executor failure, when admitted, then start and receipt constraints still apply."""
    session, request, start = tool_session
    start = replace(start, result_spec=replace(start.result_spec, expires_at=receipt_time))
    if started:
        session = session.accept(start)
    report = ToolResponse(
        session_id="session",
        call_id=request.call_id,
        outcome="failed",
        result="Executor refused",
        received_at={
            "missing": None,
            "timely": receipt_time - timedelta(seconds=1),
            "late": receipt_time,
        }[timing],
    )
    if started and timing == "timely":
        finished = session.accept(report.final_result())
        assert finished.call(request.call_id).result.result == report.result
    else:
        with pytest.raises(ValueError):
            session.accept(report.final_result())
        assert session.call(request.call_id).result is None


@pytest.mark.spec("CAL-003", "CAL-004")
@pytest.mark.terms("Tool response")
@pytest.mark.diagram(
    "harness/domain/records.class:start",
    "harness/domain/call.state:final",
    "harness/execution/call-execution.activity:receipt",
    "harness/execution/call-execution.activity:pending",
)
@pytest.mark.parametrize(
    "fault", ["receipt", "event-id", "schema", "missing-time", "late", "unknown"]
)
def test_invalid_receipt_cannot_finish_a_dispatched_tool(
    tool_session, receipt_time, fault, altered
):
    """Given delivery constraints, when a receipt violates them, then the Call remains pending."""
    session, request, dispatch = tool_session
    dispatch = altered(
        dispatch, {"result_spec": altered(dispatch.result_spec, {"expires_at": receipt_time})}
    )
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
        session.accept(altered(result, changes[fault]).final_result())
    assert session.calls[request.call_id].start == dispatch
    assert session.calls[request.call_id].result is None
    with pytest.raises(ValueError):
        session.accept(result)
    finished = session.accept(result.final_result())
    final = finished.calls[request.call_id].result
    assert isinstance(final, ToolResultEvent) and not isinstance(result, ToolResultEvent)
    assert final.result == result.result and final.outcome == result.outcome
    assert final.call_id == request.call_id
    assert finished.call(final.call_id).request.origin == request.origin


@pytest.mark.spec("CAL-001", "CAL-004")
@pytest.mark.terms("Final result")
@pytest.mark.diagram(
    "harness/domain/records.class:final",
    "harness/domain/call.state:final",
)
@pytest.mark.parametrize("outcome", ["succeeded", "failed"])
def test_finished_tool_retains_its_original_outcome(tool_session, receipt_time, outcome, altered):
    """Given a finished tool, when another result arrives, then the original outcome stays final."""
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
        finished.accept(altered(result, {"event_id": "another", "result": 8}))
    assert finished.calls[request.call_id].result == result
    assert finished.calls[request.call_id].start == dispatch


@pytest.mark.spec("CAL-001", "CAL-002", "CAL-004")
@pytest.mark.terms("Model tool call", "Call request", "Tool Call")
@pytest.mark.diagram(
    "harness/domain/records.class:proposal", "harness/domain/records.class:request"
)
def test_model_tool_call_requires_an_accepted_request_before_execution(tool_session):
    """Given a model suggestion, when accepted, then request and start stay distinct."""
    requested, request, dispatch = tool_session
    proposed = Session.replay(requested.history[:-1])
    assert request.call_id not in proposed.calls
    assert (
        proposed.call(request.origin.call_id).result.tool_calls[0].tool_call_id
        == request.origin.key
    )
    assert proposed.next_request().origin == request.origin
    assert request.call_id not in proposed.calls
    accepted = proposed.accept(request)
    call = accepted.calls[request.call_id]
    assert call.request == request
    assert call.start is None and call.result is None
    assigned = accepted.accept(dispatch).calls[request.call_id]
    assert assigned.start == dispatch and assigned.result is None


@pytest.mark.spec("CAL-003", "SES-004")
@pytest.mark.parametrize("external", [False, True])
def test_receipt_schema_validation_uses_only_local_resources(
    tool_session, receipt_time, altered, monkeypatch, external
):
    """Given schema references, when validating receipts, then use only local resources."""

    def network_forbidden(*args, **kwargs):
        raise AssertionError("Domain validation must not retrieve remote resources")

    monkeypatch.setattr(urllib_request, "urlopen", network_forbidden)
    session, request, start = tool_session
    schema = (
        {"$ref": "https://example.invalid/schema"}
        if external
        else {"$defs": {"value": {"type": "integer"}}, "$ref": "#/$defs/value"}
    )
    start = altered(start, {"result_spec": altered(start.result_spec, {"result_schema": schema})})
    session = session.accept(start)
    receipt = ToolResponse(
        session_id="session",
        call_id=request.call_id,
        received_at=receipt_time,
        result=7,
    )
    if external:
        with pytest.raises(ValueError, match="unavailable resource"):
            session.accept(receipt.final_result())
        assert not session.calls[request.call_id].finished
    else:
        finished = session.accept(receipt.final_result())
        assert finished.calls[request.call_id].result.result == 7
        assert Session.replay(finished.history).calls == finished.calls
