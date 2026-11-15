import json
from dataclasses import replace

import pytest

from duraagent.harness.codec import decode_event, encode_event
from duraagent.harness.domain import (
    ModelCallRequestEvent,
    ModelReportedEvent,
    ModelResponseMetadata,
    Session,
)
from duraagent.harness.runtime import ModelResponse

pytestmark = pytest.mark.acceptance


@pytest.mark.parametrize("name", ["input_tokens", "output_tokens"])
@pytest.mark.parametrize("value", [True, -1, 1.5, "4", float("inf")])
@pytest.mark.requirement("MOD-004")
def test_usage_is_strictly_nonnegative_integer(name, value):
    """Given malformed reported usage, when constructed, then reject without coercion."""
    with pytest.raises(ValueError):
        ModelResponseMetadata(**{name: value})


@pytest.mark.parametrize("name", ["response_id", "model"])
@pytest.mark.parametrize("value", ["", " ", 5, False])
@pytest.mark.requirement("MOD-004")
def test_response_identity_is_nonblank_reported_text(name, value):
    """Given malformed response identity, when constructed, then reject it."""
    with pytest.raises(ValueError):
        ModelResponseMetadata(**{name: value})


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
