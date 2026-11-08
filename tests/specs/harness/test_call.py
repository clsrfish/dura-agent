from datetime import timedelta
from urllib import request as urllib_request

import pytest

from duraagent.harness.domain import (
    Call,
    ModelCallRequestEvent,
    ModelResultEvent,
    OutcomeConfirmation,
    OutcomeUnresolvedEvent,
    PrerequisitesRequiredEvent,
    Session,
    ToolReceipt,
    ToolResultEvent,
)


@pytest.mark.spec("CAL-001")
@pytest.mark.terms("Call", "Call request")
@pytest.mark.diagram(
    "harness-domain-model:calls",
    "harness-domain-model:request",
    "harness-domain-call-state-machine:request",
    "harness-call-progress:select",
    "harness-session-progress:select",
    "harness-session-progress:progress",
)
def test_call_requires_a_committed_request_and_only_one_root_can_be_active(make_session):
    """Given an unfinished root, when another root is proposed, then it cannot become active."""
    request = ModelCallRequestEvent(session_id="session")
    with pytest.raises(ValueError):
        Call(request, ())
    session = make_session(request)
    with pytest.raises(ValueError):
        session.accept(ModelCallRequestEvent(session_id="session"))
    assert session.active_call.request == request
    assert len(session.calls) == 1


@pytest.mark.spec("CAL-001")
@pytest.mark.parametrize("kind", ["model", "tool"])
@pytest.mark.parametrize("fault", ["session", "request", "family"])
def test_lifecycle_rejects_foreign_identity_or_call_family(
    make_session, finish_model, tool_session, kind, fault, altered
):
    """Given a requested Call, when a result belongs elsewhere, then no state advances."""
    if kind == "model":
        request = ModelCallRequestEvent(session_id="session")
        session = make_session(request)
        result = finish_model(request)
        wrong_family = ToolResultEvent(
            session_id="session", call_id=request.call_id, outcome="failed", result="no"
        )
    else:
        session, request, _ = tool_session
        result = ToolResultEvent(
            session_id="session",
            call_id=request.call_id,
            model_call_id=request.model_call_id,
            proposal_id=request.proposal_id,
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
    "harness-domain-model:final",
    "harness-domain-call-state-machine:final",
    "harness-domain-call-state-machine:model-success",
)
@pytest.mark.parametrize("outcome", ["succeeded", "failed"])
def test_a_finished_call_cannot_be_finished_again_or_reopened(make_session, finish_model, outcome):
    """Given a final outcome, when a second result or wait arrives, then history stays final."""
    request = ModelCallRequestEvent(session_id="session")
    result = finish_model(request, outcome=outcome)
    session = make_session(request, result)
    attempted = (
        finish_model(request, content="replacement"),
        OutcomeUnresolvedEvent(
            session_id="session",
            call_id=request.call_id,
            reason="reopen",
        ),
    )
    for event in attempted:
        with pytest.raises(ValueError):
            session.accept(event)
    assert session.calls[request.call_id].result == result
    assert session.calls[request.call_id].finished
    assert session.active_call is None


@pytest.mark.spec("CAL-002")
@pytest.mark.terms("Call", "Call request", "Tool proposal", "Tool Call")
@pytest.mark.diagram("harness-domain-model:request", "harness-domain-model:proposal")
@pytest.mark.parametrize("change", [{"name": "write"}, {"arguments": {"key": "b"}}])
def test_model_proposed_tool_input_cannot_be_replaced(tool_session, change, altered):
    """Given a model proposal, when requesting different work under its ID, then reject."""
    requested_session, request, _ = tool_session
    before_request = Session.replay(requested_session.history[:-1])
    with pytest.raises(ValueError):
        before_request.accept(altered(request, change))
    assert before_request.tool_proposals()[0].arguments == {"key": "a"}


@pytest.mark.spec("CAL-002", "CAL-003")
@pytest.mark.terms("Tool assignment")
@pytest.mark.diagram(
    "harness-domain-model:assignment",
    "harness-domain-call-state-machine:assign",
    "harness-call-progress:assignment",
)
@pytest.mark.parametrize("fault", ["input", "name", "duplicate"])
def test_dispatch_must_deliver_the_original_tool_call_once(tool_session, fault, altered):
    """Given a tool request, when dispatch is substituted or repeated, then reject."""
    session, request, dispatch = tool_session
    if fault == "duplicate":
        session = session.accept(dispatch)
        invalid = altered(dispatch, {"event_id": "duplicate"})
    elif fault == "name":
        invalid = altered(dispatch, {"tool_name": "write"})
    else:
        invalid = altered(dispatch, {"terms": altered(dispatch.terms, {"arguments": {"key": "b"}})})
    before = session.history
    with pytest.raises(ValueError):
        session.accept(invalid)
    assert session.history == before
    assert session.calls[request.call_id].request.arguments == {"key": "a"}


@pytest.mark.spec("CAL-003")
@pytest.mark.terms("Tool Call")
@pytest.mark.diagram("harness-domain-call-state-machine:execution-failure")
def test_undispatched_tool_can_fail_but_cannot_claim_success(tool_session):
    """Given no delivery, when finalizing a tool, then only definitive failure is allowed."""
    session, request, _ = tool_session
    with pytest.raises(ValueError):
        session.accept(
            ToolResultEvent(
                session_id="session",
                call_id=request.call_id,
                model_call_id=request.model_call_id,
                proposal_id=request.proposal_id,
                outcome="succeeded",
                result=1,
            )
        )
    failed = session.accept(
        ToolResultEvent(
            session_id="session",
            call_id=request.call_id,
            model_call_id=request.model_call_id,
            proposal_id=request.proposal_id,
            outcome="failed",
            result="denied",
        )
    )
    assert failed.calls[request.call_id].outcome == "failed"


@pytest.mark.spec("CAL-003", "CAL-004")
@pytest.mark.terms("Tool receipt")
@pytest.mark.diagram(
    "harness-domain-model:assignment",
    "harness-domain-call-state-machine:tool-success",
    "harness-call-progress:receipt",
    "harness-call-progress:pending",
)
@pytest.mark.parametrize("fault", ["receipt", "schema", "missing-time", "late", "unknown"])
def test_invalid_receipt_cannot_finish_a_dispatched_tool(
    tool_session, receipt_time, fault, altered
):
    """Given delivery constraints, when a receipt violates them, then the Call remains pending."""
    session, request, dispatch = tool_session
    dispatch = altered(dispatch, {"terms": altered(dispatch.terms, {"expires_at": receipt_time})})
    session = session.accept(dispatch)
    result = ToolReceipt(
        session_id="session",
        call_id=request.call_id,
        assignment_id=dispatch.event_id,
        received_at=receipt_time - timedelta(seconds=1),
        outcome="succeeded",
        result=7,
    )
    changes = {
        "receipt": {"assignment_id": "another"},
        "schema": {"result": "not an integer"},
        "missing-time": {"received_at": None},
        "late": {"received_at": receipt_time},
        "unknown": {"outcome": "unknown"},
    }
    with pytest.raises(ValueError):
        session.accept_receipt(altered(result, changes[fault]))
    assert session.calls[request.call_id].pending_assignment == dispatch
    assert session.calls[request.call_id].result is None
    with pytest.raises(ValueError):
        session.accept(result)
    finished = session.accept_receipt(result)
    final = finished.calls[request.call_id].tool_result
    assert isinstance(final, ToolResultEvent) and not isinstance(result, ToolResultEvent)
    assert final.result == result.result and final.outcome == result.outcome
    assert (final.model_call_id, final.proposal_id) == (request.model_call_id, request.proposal_id)


@pytest.mark.spec("CAL-001", "CAL-004")
@pytest.mark.terms("Final result")
@pytest.mark.diagram(
    "harness-domain-model:final",
    "harness-domain-call-state-machine:tool-failure",
    "harness-domain-call-state-machine:final",
)
@pytest.mark.parametrize("outcome", ["succeeded", "failed"])
def test_finished_tool_retains_its_original_outcome(tool_session, receipt_time, outcome, altered):
    """Given a finished tool, when another result arrives, then the original outcome stays final."""
    session, request, dispatch = tool_session
    result = ToolResultEvent(
        session_id="session",
        call_id=request.call_id,
        model_call_id=request.model_call_id,
        proposal_id=request.proposal_id,
        assignment_id=dispatch.event_id,
        received_at=receipt_time,
        outcome=outcome,
        result=7 if outcome == "succeeded" else "Rejected",
    )
    finished = session.accept(dispatch, result)
    with pytest.raises(ValueError):
        finished.accept(altered(result, {"event_id": "another", "result": 8}))
    assert finished.calls[request.call_id].result == result
    assert finished.calls[request.call_id].pending_assignment is None


@pytest.mark.spec("RUN-004", "DEP-003", "CAL-004")
@pytest.mark.terms("Unresolved outcome", "Waiting for prerequisites")
@pytest.mark.diagram(
    "harness-call-progress:confirmation", "harness-domain-call-state-machine:uncertain"
)
def test_unresolved_outcome_is_not_a_prerequisite_and_cannot_resume_execution(
    make_session, finish_model
):
    """Given an unresolved outcome, when unrelated Events arrive, then execution stays blocked."""
    request = ModelCallRequestEvent(session_id="session")
    session = make_session(request)
    unresolved = OutcomeUnresolvedEvent(
        session_id="session",
        call_id=request.call_id,
        reason="Output cannot be finalized",
    )
    blocked = session.accept(unresolved)
    assert blocked.calls[request.call_id].blocked
    assert blocked.calls[request.call_id].dependency_wait is None
    assert blocked.calls[request.call_id].dependencies == ()
    assert blocked.calls[request.call_id].result is None
    restored = Session.replay(blocked.history)
    assert restored.calls[request.call_id].blocked
    with pytest.raises(ValueError):
        restored.accept(finish_model(request, content="Not an authorized confirmation"))
    completed = restored.confirm(
        OutcomeConfirmation(
            session_id="session", call_id=request.call_id, outcome="succeeded", result="Confirmed"
        )
    )
    assert completed.calls[request.call_id].model_result.content == "Confirmed"
    assert (
        Session.replay(completed.history).calls[request.call_id].result
        == completed.calls[request.call_id].result
    )


@pytest.mark.spec("CAL-002", "CAL-003", "DEP-003")
@pytest.mark.terms("Tool assignment", "Child Call", "Waiting for prerequisites")
@pytest.mark.diagram(
    "harness-domain-call-state-machine:consumer-wait", "harness-domain-call-state-machine:assign"
)
@pytest.mark.parametrize("already_assigned", [False, True])
@pytest.mark.parametrize("child_outcome", ["succeeded", "failed"])
def test_child_completion_resumes_the_existing_tool_assignment_without_reassignment(
    tool_session, finish_model, receipt_time, already_assigned, child_outcome, altered
):
    """Given child work, when it completes, then assignment resumes without repeating delivery."""
    session, parent, dispatch = tool_session
    if already_assigned:
        session = session.accept(dispatch)
    child = ModelCallRequestEvent(
        session_id="session",
        parent_request_id=parent.event_id,
        child_key="inspect",
        prompt="Inspect",
    )
    session = session.accept(child)
    if not already_assigned:
        with pytest.raises(ValueError):
            session.accept(dispatch)
    session = session.accept(
        PrerequisitesRequiredEvent(
            session_id="session", call_id=parent.call_id, dependencies=(child.event_id,)
        )
    )
    receipt = ToolReceipt(
        session_id="session",
        call_id=parent.call_id,
        assignment_id=dispatch.event_id,
        received_at=receipt_time,
        outcome="succeeded",
        result=7,
    )
    assert session.calls[parent.call_id].dependency_wait is not None
    assert session.calls[parent.call_id].pending_assignment is None
    with pytest.raises(ValueError):
        session.accept_receipt(receipt)
    session = session.accept(finish_model(child, outcome=child_outcome))
    assert session.calls[parent.call_id].dependency_wait is None
    assert session.calls[parent.call_id].pending_assignment == (
        dispatch if already_assigned else None
    )
    if already_assigned:
        with pytest.raises(ValueError):
            session.accept(altered(dispatch, {"event_id": "repeat"}))
    else:
        session = session.accept(dispatch)
    finished = session.accept_receipt(receipt)
    assert finished.calls[parent.call_id].outcome == "succeeded"
    assert finished.calls[parent.call_id].assignment == dispatch
    assert finished.calls[child.call_id].outcome == child_outcome


@pytest.mark.spec("CAL-001", "CAL-002", "CAL-004")
@pytest.mark.terms("Tool proposal", "Call request", "Tool Call")
@pytest.mark.diagram("harness-domain-model:proposal", "harness-domain-model:request")
def test_tool_proposal_establishes_neither_a_call_nor_an_assignment_until_accepted(tool_session):
    """Given a model suggestion, when accepted, then request and assignment stay distinct."""
    requested, request, dispatch = tool_session
    proposed = Session.replay(requested.history[:-1])
    assert request.call_id not in proposed.calls
    assert proposed.tool_proposals()[0].proposal_id == request.proposal_id
    assert proposed.next_request().proposal_id == request.proposal_id
    assert proposed.next_request().model_call_id == request.model_call_id
    assert request.call_id not in proposed.calls
    accepted = proposed.accept(request)
    call = accepted.calls[request.call_id]
    assert call.request == request
    assert call.assignment is None and call.result is None
    assigned = accepted.accept(dispatch).calls[request.call_id]
    assert assigned.assignment == dispatch and assigned.result is None


@pytest.mark.spec("CAL-003", "RUN-004")
@pytest.mark.terms("Outcome confirmation")
@pytest.mark.diagram(
    "harness-domain-model:confirmation", "harness-domain-call-state-machine:confirmation"
)
def test_confirmation_cannot_claim_success_for_unassigned_tool_work(tool_session):
    """Given unassigned tool work, when confirming an outcome, then success remains forbidden."""
    session, request, _ = tool_session
    blocked = session.accept(
        OutcomeUnresolvedEvent(
            session_id="session", call_id=request.call_id, reason="Cannot safely finalize"
        )
    )
    with pytest.raises(ValueError):
        blocked.confirm(
            OutcomeConfirmation(
                session_id="session", call_id=request.call_id, outcome="succeeded", result=7
            )
        )
    failed = blocked.confirm(
        OutcomeConfirmation(
            session_id="session", call_id=request.call_id, outcome="failed", result="Not executed"
        )
    )
    assert failed.calls[request.call_id].outcome == "failed"


@pytest.mark.spec("CAL-003", "SES-004")
@pytest.mark.parametrize("external", [False, True])
def test_receipt_schema_validation_uses_only_local_resources(
    tool_session, receipt_time, altered, monkeypatch, external
):
    """Given schema references, when validating receipts, then use only local resources."""

    def network_forbidden(*args, **kwargs):
        raise AssertionError("Domain validation must not retrieve remote resources")

    monkeypatch.setattr(urllib_request, "urlopen", network_forbidden)
    session, request, assignment = tool_session
    schema = (
        {"$ref": "https://example.invalid/schema"}
        if external
        else {"$defs": {"value": {"type": "integer"}}, "$ref": "#/$defs/value"}
    )
    assignment = altered(
        assignment, {"terms": altered(assignment.terms, {"result_schema": schema})}
    )
    session = session.accept(assignment)
    receipt = ToolReceipt(
        session_id="session",
        call_id=request.call_id,
        assignment_id=assignment.event_id,
        received_at=receipt_time,
        result=7,
    )
    if external:
        with pytest.raises(ValueError, match="unavailable resource"):
            session.accept_receipt(receipt)
        assert not session.calls[request.call_id].finished
    else:
        finished = session.accept_receipt(receipt)
        assert finished.calls[request.call_id].tool_result.result == 7
        assert Session.replay(finished.history).calls == finished.calls
