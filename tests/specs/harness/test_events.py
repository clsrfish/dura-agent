import json

import pytest

from duraagent.harness.codec import decode_event, encode_event
from duraagent.harness.domain import (
    ContributedEvent,
    Event,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelToolCall,
    ToolResponse,
    UserInputEvent,
)


@pytest.mark.spec("EVT-001")
def test_event_roundtrip_preserves_owner_identity_and_distinct_causal_roles():
    """Given an owned event, when serialized alone, then every causal role survives."""
    event = UserInputEvent(
        session_id="s",
        event_id="message",
        content="work",
        causation_id="cause",
        correlation_id="interaction",
    )
    restored = decode_event(encode_event(event))
    assert isinstance(restored, Event)
    encoded = json.loads(encode_event(event))
    assert encoded["version"] == 1
    assert encoded["record"]["type"] == "UserInputEvent"
    assert encoded["record"]["fields"]["event_id"] == "message"
    assert {
        "session_id",
        "event_id",
        "causation_id",
        "correlation_id",
        "content",
    } <= set(encoded["record"]["fields"])
    assert restored == event
    assert (restored.causation_id, restored.correlation_id) == (
        "cause",
        "interaction",
    )


@pytest.mark.spec("EVT-001", "DEP-002", "SES-004")
def test_derived_request_codec_preserves_immutable_processing_coordinates(policy_session):
    """Given derived work, when encoded and replayed, then retain its exact source coordinates."""
    from duraagent.harness.domain import Session

    session, source = policy_session
    request = session.calls[source.call_id].derive(
        ModelCallRequestEvent(session_id="session", prompt="Inspect"),
        point="policy",
        key="inspect",
    )
    restored = decode_event(encode_event(request))
    assert restored == request and restored.origin == request.origin
    replayed = Session.replay(session.accept(restored).history)
    assert replayed.calls[source.call_id].waiting
    assert replayed.calls[request.call_id].request.origin == request.origin


@pytest.mark.spec("EVT-001")
@pytest.mark.parametrize("version", [0, 2, 3, True, "1", None])
def test_event_encoding_requires_its_declared_format_version(version):
    """Given an unsupported encoding version, when decoding, then reject without migration."""
    data = json.loads(encode_event(UserInputEvent(session_id="s", content="work")))
    data["version"] = version
    with pytest.raises(ValueError, match="Unsupported Event encoding"):
        decode_event(json.dumps(data))


@pytest.mark.spec("EVT-001")
@pytest.mark.parametrize("field", ["session_id", "event_id", "call_id"])
@pytest.mark.parametrize("value", [None, ""])
def test_call_event_requires_its_business_identity(field, value):
    """Given a result candidate, when an identity is absent, then construction fails."""
    fields = dict(session_id="s", event_id="event", call_id="call", content="done")
    fields[field] = value
    with pytest.raises(ValueError):
        ModelResultEvent(**fields)


@pytest.mark.spec("EVT-002")
@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("location", ["proposal", "extension", "receipt"])
def test_nonfinite_json_is_rejected_before_it_can_become_a_event(number, location):
    """Given nonfinite nested data, when proposed for persistence, then it is rejected."""
    with pytest.raises(ValueError):
        if location == "proposal":
            ModelToolCall(tool_call_id="tool", name="read", arguments={"nested": [number]})
        elif location == "extension":
            ContributedEvent(
                session_id="s",
                call_id="call",
                origin_id="policy",
                origin_version="1",
                hook="model_call",
                phase="before",
                name="observation",
                value={"nested": [number]},
            )
        else:
            ToolResponse(
                session_id="s",
                call_id="tool",
                outcome="succeeded",
                result=[number],
            )


@pytest.mark.spec("EVT-002")
def test_model_cannot_propose_an_unidentifiable_tool_call():
    """Given model output, when a proposed tool lacks identity, then output is invalid."""
    with pytest.raises(ValueError):
        ModelToolCall(tool_call_id="", name="read", arguments={})


@pytest.mark.spec("CAL-004")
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
    """Given a model outcome, when success and failure conflict, then it is rejected."""
    with pytest.raises(ValueError):
        ModelResultEvent(session_id="s", call_id="call", **fields)


@pytest.mark.spec("CAL-004")
@pytest.mark.terms("Model Call")
@pytest.mark.diagram("harness/domain/records.class:proposal")
def test_successful_model_output_may_request_tools_without_text():
    """Given a tool proposal, when text is empty, then successful output remains valid."""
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


@pytest.mark.spec("CAL-002", "CAL-004")
@pytest.mark.terms("Model tool call")
@pytest.mark.diagram("harness/domain/records.class:proposal")
def test_one_model_response_cannot_reuse_a_tool_call_identity():
    """Given duplicate identities in one response, when proposing a Final result, then reject it."""
    proposals = (
        ModelToolCall(tool_call_id="same", name="read", arguments={"key": "a"}),
        ModelToolCall(tool_call_id="same", name="read", arguments={"key": "b"}),
    )
    with pytest.raises(ValueError):
        ModelResultEvent(session_id="session", call_id="model", content="", tool_calls=proposals)


@pytest.mark.spec("EVT-004", "SES-002", "SES-004", "MOD-001")
@pytest.mark.terms("Event", "Call attempt failure")
@pytest.mark.diagram("harness/domain/records.class:process", "harness/domain/call.state:process")
def test_attempt_failure_extends_history_without_completing_or_polluting_input(
    make_session, start_model
):
    """Given a request failure, when recorded, then preserve executing work and model input."""
    from duraagent.harness.domain import CallAttemptFailedEvent, Session
    from duraagent.harness.runtime import prepare_model_input

    message = UserInputEvent(session_id="session", content="Work")
    request = ModelCallRequestEvent(session_id="session")
    start = start_model(request)
    session = make_session(message, request, start)
    prepared = prepare_model_input(request, session, ())
    failure = CallAttemptFailedEvent(
        session_id="session", call_id=request.call_id, reason="Model request timed out"
    )
    advanced = session.accept(failure)
    assert decode_event(encode_event(failure)) == failure
    assert advanced.history == (*session.history, failure)
    assert advanced.version == session.version + 1 == len(advanced.history)
    call = advanced.call(request.call_id)
    assert call.status == "executing" and call.result is None
    assert call.request == request and call.start == start
    assert call.attempt_failure == failure and call.retry is None
    assert session.call(request.call_id).attempt_failure is None
    assert prepare_model_input(request, advanced, ()) == prepared
    replayed = Session.replay(advanced.history)
    assert replayed.version == advanced.version and replayed.calls == advanced.calls


@pytest.mark.spec("EVT-005", "SES-004")
@pytest.mark.terms("Retry arrangement")
@pytest.mark.diagram(
    "harness/domain/records.class:process",
    "harness/domain/call.state:process",
    "harness/execution/execution-recovery.activity:retry",
)
def test_retry_arrangement_replays_without_policy_or_lifecycle_changes(
    make_session, start_model, receipt_time
):
    """Given retry intent, when replayed, then retain its time and identity without execution."""
    from duraagent.harness.domain import CallAttemptFailedEvent, CallRetryScheduledEvent, Session

    request = ModelCallRequestEvent(session_id="session")
    session = make_session(request, start_model(request))
    failure = CallAttemptFailedEvent(
        session_id="session", call_id=request.call_id, reason="Connection lost"
    )
    retry = CallRetryScheduledEvent(
        session_id="session",
        call_id=request.call_id,
        causation_id=failure.event_id,
        retry_at=receipt_time,
    )
    arranged = session.accept(failure, retry)
    replayed = Session.replay(decode_event(encode_event(event)) for event in arranged.history)
    assert replayed.calls == arranged.calls and replayed.history == arranged.history
    call = replayed.call(request.call_id)
    assert call.retry == retry and call.attempt_failure == failure
    assert call.start == session.call(request.call_id).start and call.result is None
    assert call.status == "executing" and not replayed.quiescent
    repeated_failure = CallAttemptFailedEvent(
        session_id="session", call_id=request.call_id, reason="Connection lost again"
    )
    failed_again = replayed.accept(repeated_failure)
    assert failed_again.call(request.call_id).retry is None
    assert failed_again.call(request.call_id).attempt_failure == repeated_failure
    assert retry in failed_again.history


@pytest.mark.spec("EVT-004", "EVT-005", "SES-002")
@pytest.mark.parametrize(
    "fault",
    ["unstarted", "completed", "unknown-call", "wrong-cause", "missing-failure", "duplicate"],
)
def test_process_facts_cannot_invent_execution_or_retry_intent(
    make_session, start_model, finish_model, receipt_time, fault
):
    """Given invalid process coordinates, when proposing facts, then reject the entire batch."""
    from duraagent.harness.domain import CallAttemptFailedEvent, CallRetryScheduledEvent

    request = ModelCallRequestEvent(session_id="session")
    session = make_session(request)
    if fault != "unstarted":
        session = session.accept(start_model(request))
    if fault == "completed":
        session = session.accept(finish_model(request))
    failure = CallAttemptFailedEvent(
        session_id="session",
        call_id="missing" if fault == "unknown-call" else request.call_id,
        reason="Connection lost",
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


@pytest.mark.spec("EVT-004", "EVT-005")
@pytest.mark.parametrize("fault", ["blank-reason", "naive-time", "unknown-event"])
def test_process_records_require_defined_meaning_and_valid_values(
    make_session, start_model, receipt_time, fault
):
    """Given malformed or unknown process data, when accepted, then fail rather than ignore it."""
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
