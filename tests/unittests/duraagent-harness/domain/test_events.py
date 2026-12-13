"""Domain event schema, immutability, and payload validation rules."""

from dataclasses import replace
from typing import Any

import pytest

from duraagent.harness.domain import (
    ExternalInputEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelToolCall,
    Session,
    SessionCreatedEvent,
)
from tests._support.spec import spec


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
    given="a result candidate",
    when="an identity is absent",
    then="construction fails",
)
@pytest.mark.contract
@pytest.mark.parametrize("field", ["session_id", "event_id", "call_id"])
@pytest.mark.parametrize("value", [None, ""])
def test_call_event_requires_its_business_identity(field, value):
    fields: dict[str, Any] = dict(session_id="s", event_id="event", call_id="call", content="done")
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
    given="malformed external input",
    when="constructing its event",
    then="reject it explicitly",
)
@pytest.mark.contract
@pytest.mark.parametrize("fault", ["source", "name", "payload"])
def test_external_input_requires_named_source_and_persistable_payload(fault):
    from duraagent.harness.domain import ExternalInputEvent

    fields: dict[str, Any] = dict(
        session_id="session", source="builder", name="done", value={"code": 0}
    )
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
    assert isinstance(transformed.report, ModelResponse)
    assert transformed.phase == "after" and transformed.report.content == "redacted"
