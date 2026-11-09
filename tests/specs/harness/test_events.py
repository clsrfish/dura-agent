import json

import pytest

from duraagent.harness.codec import decode_event, encode_event
from duraagent.harness.domain import (
    ContributedEvent,
    Event,
    ModelCallRequestEvent,
    ModelResultEvent,
    ToolProposal,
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
            ToolProposal(proposal_id="tool", name="read", arguments={"nested": [number]})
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
                execution_id="start",
                outcome="succeeded",
                result=[number],
            )


@pytest.mark.spec("EVT-002")
def test_model_cannot_propose_an_unidentifiable_tool_call():
    """Given model output, when a proposed tool lacks identity, then output is invalid."""
    with pytest.raises(ValueError):
        ToolProposal(proposal_id="", name="read", arguments={})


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
        tool_calls=(ToolProposal(proposal_id="read", name="read", arguments={}),),
    )
    assert result.outcome == "succeeded"
    assert result.content == ""
    assert result.tool_calls[0].proposal_id == "read"


@pytest.mark.spec("CAL-002", "CAL-004")
@pytest.mark.terms("Tool proposal")
@pytest.mark.diagram("harness/domain/records.class:proposal")
def test_one_model_response_cannot_reuse_a_proposal_identity():
    """Given duplicate identities in one response, when proposing a Final result, then reject it."""
    proposals = (
        ToolProposal(proposal_id="same", name="read", arguments={"key": "a"}),
        ToolProposal(proposal_id="same", name="read", arguments={"key": "b"}),
    )
    with pytest.raises(ValueError):
        ModelResultEvent(session_id="session", call_id="model", content="", tool_calls=proposals)
