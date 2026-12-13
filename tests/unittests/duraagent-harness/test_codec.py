"""Event and content-block codec serialization and backward compatibility."""

import json
from dataclasses import replace

import pytest

from duraagent.harness.codec import decode_event, decode_report, encode_event, encode_report
from duraagent.harness.domain import (
    ModelCallRequestEvent,
    ModelResponseMetadata,
    ModelResultEvent,
    Session,
    UserInputEvent,
)
from duraagent.harness.runtime import ModelResponse
from tests._support.spec import spec


@pytest.fixture
def make_input_event():
    def create(kind, *, event_id="input"):
        if kind == "user":
            return UserInputEvent(session_id="session", event_id=event_id, content="Work")
        if kind == "resume":
            from duraagent.harness.domain import ResumeRequestedEvent

            return ResumeRequestedEvent(session_id="session", event_id=event_id)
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


@spec(
    given="an owned event",
    when="serialized alone",
    then="every causal role survives",
)
@pytest.mark.contract
def test_event_roundtrip_preserves_owner_identity_and_distinct_causal_roles():
    event = UserInputEvent(
        session_id="s",
        event_id="message",
        content="work",
        causation_id="cause",
        correlation_id="interaction",
    )
    restored = decode_event(encode_event(event))
    assert restored == event
    assert isinstance(restored, UserInputEvent)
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


@spec(
    given="derived work",
    when="encoded and replayed",
    then="retain its exact source coordinates",
)
@pytest.mark.contract
def test_derived_request_codec_preserves_immutable_processing_coordinates(policy_session):
    from duraagent.harness.domain import Session

    session, source = policy_session
    request = session.calls[source.call_id].derive(
        ModelCallRequestEvent(session_id="session", prompt="Inspect"),
        point="policy",
        key="inspect",
    )
    restored = decode_event(encode_event(request))
    assert isinstance(restored, ModelCallRequestEvent)
    assert restored == request and restored.origin == request.origin
    replayed = Session.replay(session.accept(restored).history)
    assert replayed.calls[source.call_id].waiting
    assert replayed.calls[request.call_id].request.origin == request.origin


@spec(
    given="an unsupported encoding version",
    when="decoding",
    then="reject without migration",
)
@pytest.mark.contract
@pytest.mark.parametrize("version", [0, 2, 3, True, "1", None])
def test_event_encoding_requires_its_declared_format_version(version):
    data = json.loads(encode_event(UserInputEvent(session_id="s", content="work")))
    data["version"] = version
    with pytest.raises(ValueError):
        decode_event(json.dumps(data))


@spec(
    given="any input kind",
    when="serialized",
    then="preserve its event identity and payload",
)
@pytest.mark.contract
@pytest.mark.parametrize("kind", ["user", "resume", "external"])
def test_all_inputs_are_identified_serializable_events(make_input_event, kind):
    event = make_input_event(kind)
    assert event.session_id == "session" and event.event_id == "input"
    restored = decode_event(encode_event(event))
    assert restored == event
    assert restored.session_id == "session" and restored.event_id == "input"


@spec(
    given="actual metadata",
    when="persisted and replayed",
    then="preserve values including zero",
)
@pytest.mark.contract
def test_metadata_survives_report_codec_final_result_and_session_replay(make_session, start_model):
    metadata = ModelResponseMetadata(
        response_id="response", model="actual-model", input_tokens=0, output_tokens=8
    )
    response = ModelResponse(
        session_id="session", call_id="model", content="done", stop_reason="stop", metadata=metadata
    )
    request = ModelCallRequestEvent(session_id="session", call_id="model")
    session = make_session(request, start_model(request))
    recovered = decode_report(encode_report(response))
    assert isinstance(recovered, ModelResponse)
    assert recovered.metadata == metadata
    final = decode_event(encode_event(recovered.final_result()))
    assert isinstance(final, ModelResultEvent)
    assert final.metadata == metadata and final.stop_reason == "stop"
    replayed = Session.replay(session.accept(final).history)
    last_event = replayed.history[-1]
    assert isinstance(last_event, ModelResultEvent)
    assert last_event.metadata == metadata
    assert replace(response, metadata=ModelResponseMetadata()).metadata.input_tokens is None
    payload = json.loads(encode_report(response))
    payload["record"]["fields"]["metadata"]["fields"]["output_tokens"] = True
    with pytest.raises(ValueError):
        decode_report(json.dumps(payload))


@spec(
    given="UserInputEvent instances with and without content blocks",
    when="encoded and decoded",
    then="round-trip blocks cleanly and preserve legacy decode compatibility",
)
@pytest.mark.contract
def test_user_input_content_blocks_roundtrip_and_backwards_compatibility():
    from duraagent.harness.domain import ContentBlock

    blocks = (
        ContentBlock(type="file", name="notes.txt", media_type="text/plain", text="hello"),
        ContentBlock(type="image", name="shot.png", media_type="image/png", data="AAAA"),
    )
    event = UserInputEvent(
        session_id="s", event_id="m1", content="See attached", content_blocks=blocks
    )
    restored = decode_event(encode_event(event))
    assert restored == event
    assert isinstance(restored, UserInputEvent)
    assert restored.content_blocks == blocks

    # Legacy UserInputEvent JSON without content_blocks still decodes cleanly.
    plain_event = UserInputEvent(session_id="s", event_id="m0", content="plain")
    legacy = json.loads(encode_event(plain_event))
    legacy["record"]["fields"].pop("content_blocks", None)
    decoded_legacy = decode_event(json.dumps(legacy))
    assert isinstance(decoded_legacy, UserInputEvent)
    assert decoded_legacy.content == "plain"
    assert decoded_legacy.content_blocks == ()

    with pytest.raises(ValueError, match="image/\\*"):
        ContentBlock(type="image", media_type="text/plain", data="AAAA")
    with pytest.raises(ValueError, match="requires text or base64 data"):
        ContentBlock(type="file", name="empty.txt", media_type="text/plain")
