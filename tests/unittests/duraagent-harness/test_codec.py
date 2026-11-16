"""Tests for codec.py."""

import json
from dataclasses import replace

import pytest

from duraagent.harness.codec import decode_event, encode_event
from duraagent.harness.domain import (
    ModelCallRequestEvent,
    ModelReportedEvent,
    ModelResponseMetadata,
    Session,
    ToolResponse,
    UserInputEvent,
)
from duraagent.harness.runtime import ModelResponse


@pytest.fixture
def make_input_event():
    def create(kind, *, event_id="input"):
        if kind == "user":
            return UserInputEvent(session_id="session", event_id=event_id, content="Work")
        if kind == "resume":
            from duraagent.harness.domain import ResumeRequestedEvent

            return ResumeRequestedEvent(session_id="session", event_id=event_id)
        if kind == "model":
            from duraagent.harness.domain import ModelReportedEvent

            return ModelReportedEvent(
                session_id="session",
                event_id=event_id,
                report=ModelResponse(session_id="session", call_id="model", content="done"),
            )
        if kind == "tool":
            from duraagent.harness.domain import ToolReportedEvent

            return ToolReportedEvent(
                session_id="session",
                event_id=event_id,
                report=ToolResponse(
                    session_id="session",
                    call_id="tool",
                    result=7,
                ),
            )
        from duraagent.harness.domain import ExternalInputEvent

        assert kind == "external"
        return ExternalInputEvent(
            session_id="session",
            event_id=event_id,
            source="build-system",
            name="build.finished",
            value={"result": "passed"},
        )

    return create


@pytest.mark.contract
@pytest.mark.requirement("EVT-001")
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
    assert restored == event
    assert (
        restored.session_id,
        restored.event_id,
        restored.content,
        restored.causation_id,
        restored.correlation_id,
    ) == (
        "s",
        "message",
        "work",
        "cause",
        "interaction",
    )


@pytest.mark.contract
@pytest.mark.requirement("EVT-001", "DEP-002", "SES-004")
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


@pytest.mark.contract
@pytest.mark.requirement("EVT-001")
@pytest.mark.parametrize("version", [0, 2, 3, True, "1", None])
def test_event_encoding_requires_its_declared_format_version(version):
    """Given an unsupported encoding version, when decoding, then reject without migration."""
    data = json.loads(encode_event(UserInputEvent(session_id="s", content="work")))
    data["version"] = version
    with pytest.raises(ValueError):
        decode_event(json.dumps(data))


@pytest.mark.contract
@pytest.mark.requirement("EVT-001", "EVT-003")
@pytest.mark.terms("Event", "Input event")
@pytest.mark.diagram("harness/runtime/session-activation.sequence:admission")
@pytest.mark.parametrize("kind", ["user", "resume", "model", "tool", "external"])
def test_all_inputs_are_identified_serializable_events(make_input_event, kind):
    """Given any input kind, when serialized, then preserve its event identity and payload."""
    event = make_input_event(kind)
    assert event.session_id == "session" and event.event_id == "input"
    restored = decode_event(encode_event(event))
    assert restored == event
    assert restored.session_id == "session" and restored.event_id == "input"


@pytest.mark.contract
@pytest.mark.terms("Model response metadata")
@pytest.mark.requirement("MOD-004")
@pytest.mark.diagram("harness/domain/records.class:metadata")
def test_metadata_survives_report_codec_final_result_and_session_replay(make_session, start_model):
    """Given actual metadata, when persisted and replayed, then preserve values including zero."""
    metadata = ModelResponseMetadata(
        response_id="response", model="actual-model", input_tokens=0, output_tokens=8
    )
    response = ModelResponse(
        session_id="session", call_id="model", content="done", stop_reason="stop", metadata=metadata
    )
    request = ModelCallRequestEvent(session_id="session", call_id="model")
    session = make_session(request, start_model(request))
    event = ModelReportedEvent(session_id="session", report=response)
    recovered = decode_event(encode_event(event))
    assert recovered.report.metadata == metadata
    final = decode_event(encode_event(recovered.report.final_result()))
    assert final.metadata == metadata and final.stop_reason == "stop"
    replayed = Session.replay(session.accept(final).history)
    assert replayed.history[-1].metadata == metadata
    assert replace(response, metadata=ModelResponseMetadata()).metadata.input_tokens is None
    payload = json.loads(encode_event(event))
    payload["record"]["fields"]["report"]["fields"]["metadata"]["fields"]["output_tokens"] = True
    with pytest.raises(ValueError):
        decode_event(json.dumps(payload))
