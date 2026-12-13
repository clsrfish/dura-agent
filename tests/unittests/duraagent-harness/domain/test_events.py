"""Domain event schema, immutability, and payload validation rules."""

from dataclasses import replace
from datetime import timedelta

import pytest

from duraagent.harness.domain import (
    Event,
    ExternalInputEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelToolCall,
    Session,
    SessionCreatedEvent,
    ToolResponse,
)
from tests._support.spec import spec


@spec(
    given="an invalid source or position",
    when="accepting a request",
    then="reject it",
)
@pytest.mark.contract
@pytest.mark.parametrize("fault", ["self"])
def test_invalid_derivation_cannot_enter_history(policy_session, fault):
    from duraagent.harness.domain import CallOrigin

    session, _source = policy_session
    with pytest.raises(ValueError):
        request = ModelCallRequestEvent(
            session_id="session",
            call_id="derived",
            prompt="Check",
            origin=CallOrigin(call_id="derived", status="before", point="policy", key="check"),
        )
        session.accept(request)
    assert len(session.calls) == 1


@spec(
    given="nonfinite creation metadata",
    when="opening a Session",
    then="reject the input",
)
@pytest.mark.contract
@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
def test_creation_rejects_nonfinite_metadata(number):
    with pytest.raises(ValueError):
        Session.replay(
            (SessionCreatedEvent(session_id="session", metadata={"nested": [0, number]}),)
        )


@spec(
    given="nonfinite input",
    when="submitting it",
    then="reject it without changing accepted work",
)
@pytest.mark.contract
@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("kind", ["extension"])
def test_invalid_candidate_payload_cannot_advance_a_session(
    policy_session, start_model, number, kind
):
    session, request = policy_session
    before = session.history
    with pytest.raises(ValueError):
        event = ExternalInputEvent(
            session_id="session",
            source="extension",
            name="observation",
            value={"nested": [0, number]},
        )
        session.accept(event)
    assert session.history == before
    assert session.calls[request.call_id].result is None
    assert Session.replay(before).history == before


@spec(
    given="incomplete success output",
    when="submitted",
    then="work stays pending for valid output",
)
@pytest.mark.contract
def test_invalid_model_outcome_cannot_finish_work(make_session, start_model, finish_model):
    request = ModelCallRequestEvent(session_id="session")
    session = make_session(request, start_model(request))
    before = session.history
    with pytest.raises(ValueError):
        session.accept(ModelResultEvent(session_id="session", call_id=request.call_id))
    assert session.history == before
    assert session.calls[request.call_id].result is None
    final = finish_model(request)
    completed = session.accept(final)
    assert completed.history == (*before, final)
    assert completed.quiescent


@spec(
    given="a Tool request",
    when="its start is invalid or repeated",
    then="reject",
)
@pytest.mark.contract
@pytest.mark.parametrize("fault", ["invalid-spec"])
def test_tool_start_requires_its_result_spec_and_cannot_repeat(tool_session, fault):
    session, request, dispatch = tool_session
    changes = {"result_spec": {"result_schema": {}}}
    before = session.history
    with pytest.raises(ValueError):
        session.accept(replace(dispatch, **changes))
    assert session.history == before
    assert session.calls[request.call_id].request.arguments == {"key": "a"}


@spec(
    given="delivery constraints",
    when="a receipt violates them",
    then="the Call remains pending",
)
@pytest.mark.contract
@pytest.mark.parametrize("fault", ["unknown"])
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
    given="a result candidate",
    when="an identity is absent",
    then="construction fails",
)
@pytest.mark.contract
@pytest.mark.parametrize("field", ["session_id", "event_id", "call_id"])
@pytest.mark.parametrize("value", [None, ""])
def test_call_event_requires_its_business_identity(field, value):
    fields = dict(session_id="s", event_id="event", call_id="call", content="done")
    fields[field] = value
    with pytest.raises(ValueError):
        ModelResultEvent(**fields)


@spec(
    given="nonfinite nested data",
    when="proposed for persistence",
    then="it is rejected",
)
@pytest.mark.contract
@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("location", ["extension"])
def test_nonfinite_json_is_rejected_before_it_can_become_a_event(number, location):
    with pytest.raises(ValueError):
        ExternalInputEvent(
            session_id="s",
            source="extension",
            name="observation",
            value={"nested": [number]},
        )


@spec(
    given="a model outcome",
    when="success and failure conflict",
    then="it is rejected",
)
@pytest.mark.contract
@pytest.mark.parametrize(
    "fields",
    [
        {"outcome": "succeeded"},
        {"outcome": "succeeded", "content": "done", "error": "failed"},
        {"outcome": "failed"},
        {"outcome": "failed", "error": "failed", "content": "done"},
        {"outcome": "unknown", "content": "maybe"},
    ],
)
def test_model_outcomes_cannot_express_contradictory_events(fields):
    with pytest.raises(ValueError):
        ModelResultEvent(session_id="s", call_id="call", **fields)


@spec(
    given="a tool proposal",
    when="text is empty",
    then="successful output remains valid",
)
@pytest.mark.contract
def test_successful_model_output_may_request_tools_without_text():
    request = ModelCallRequestEvent(session_id="s")
    result = ModelResultEvent(
        session_id="s",
        call_id=request.call_id,
        content="",
        tool_calls=(ModelToolCall(tool_call_id="read", name="read", arguments={}),),
    )
    assert result.outcome == "succeeded"
    assert result.content == ""
    assert result.tool_calls[0].tool_call_id == "read"


@spec(
    given="duplicate identities in one response",
    when="proposing a Final result",
    then="reject it",
)
@pytest.mark.contract
def test_one_model_response_cannot_reuse_a_tool_call_identity():
    proposals = (
        ModelToolCall(tool_call_id="same", name="read", arguments={"key": "a"}),
        ModelToolCall(tool_call_id="same", name="read", arguments={"key": "b"}),
    )
    with pytest.raises(ValueError):
        ModelResultEvent(session_id="session", call_id="model", content="", tool_calls=proposals)


@spec(
    given="malformed or unknown process data",
    when="accepted",
    then="fail rather than ignore it",
)
@pytest.mark.contract
@pytest.mark.parametrize("fault", ["blank-reason", "naive-time"])
def test_process_records_require_defined_meaning_and_valid_values(
    make_session, start_model, receipt_time, fault
):
    from duraagent.harness.domain import CallAttemptFailedEvent, CallRetryScheduledEvent

    request = ModelCallRequestEvent(session_id="session")
    session = make_session(request, start_model(request))
    with pytest.raises(ValueError):
        if fault == "blank-reason":
            session.accept(
                CallAttemptFailedEvent(session_id="session", call_id=request.call_id, reason=" ")
            )
        elif fault == "naive-time":
            session.accept(
                CallRetryScheduledEvent(
                    session_id="session",
                    call_id=request.call_id,
                    causation_id=request.event_id,
                    retry_at=receipt_time.replace(tzinfo=None),
                )
            )
        else:
            session.accept(Event(session_id="session"))


@spec(
    given="malformed external input",
    when="constructing its event",
    then="reject it explicitly",
)
@pytest.mark.contract
@pytest.mark.parametrize("fault", ["source", "name", "payload"])
def test_external_input_requires_named_source_and_persistable_payload(fault):
    from duraagent.harness.domain import ExternalInputEvent

    fields = dict(session_id="session", source="builder", name="done", value={"code": 0})
    fields[{"source": "source", "name": "name", "payload": "value"}[fault]] = (
        float("nan") if fault == "payload" else ""
    )
    with pytest.raises(ValueError):
        ExternalInputEvent(**fields)


@spec(
    given="CallStartedEvent overrides or CallReportTransformedEvent payloads",
    when="constructed",
    then="enforce call-family and payload validation rules",
)
@pytest.mark.contract
def test_call_started_overrides_and_report_transformed_event_validate_family_and_payload(
    make_session, start_model, receipt_time
):
    from duraagent.harness.domain import (
        CallReportTransformedEvent,
        CallStartedEvent,
        ModelSettings,
        ToolCallRequestEvent,
        ToolResponse,
    )
    from duraagent.harness.runtime import ModelResponse, ToolResultSpec

    model_req = ModelCallRequestEvent(session_id="session")
    tool_req = ToolCallRequestEvent(session_id="session", name="read", arguments={"k": "v"})
    with pytest.raises(ValueError):
        CallStartedEvent(
            session_id="session",
            call_id=model_req.call_id,
            arguments={"k": float("nan")},
        )
    with pytest.raises(ValueError):
        make_session(model_req).accept(
            CallStartedEvent(
                session_id="session",
                call_id=model_req.call_id,
                arguments={"k": "v"},
            )
        )
    with pytest.raises(ValueError):
        make_session(tool_req).accept(
            CallStartedEvent(
                session_id="session",
                call_id=tool_req.call_id,
                result_spec=ToolResultSpec(),
                model=ModelSettings(name="mock/vendor/other"),
            )
        )
    with pytest.raises(ValueError):
        CallReportTransformedEvent(
            session_id="session",
            call_id=model_req.call_id,
            origin_id="policy",
            origin_version="1",
            hook="model_call",
            report=ToolResponse(
                session_id="session",
                call_id=model_req.call_id,
                result="wrong-family",
                received_at=receipt_time,
            ),
        )
    transformed = CallReportTransformedEvent(
        session_id="session",
        call_id=model_req.call_id,
        origin_id="policy",
        origin_version="1",
        hook="model_call",
        report=ModelResponse(session_id="session", call_id=model_req.call_id, content="redacted"),
    )
    assert transformed.phase == "after" and transformed.report.content == "redacted"
