"""Behavioral tests for telemetry GenAI input message projection of domain events."""

import json
from datetime import UTC, datetime

from opentelemetry.trace import SpanKind

from duraagent.harness.domain import ExternalInputEvent, SessionChoices
from duraagent.harness.extensions.builtin.telemetry import TelemetryConfig, telemetry
from duraagent.harness.runtime import ModelResponse, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.testing import create_store
from tests._support.spec import spec
from tests._support.telemetry_sdk import observed as observed


@spec(
    given="an ExternalInputEvent admitted to a session with telemetry content capture enabled",
    when="the Runtime completes a model call",
    then="gen_ai.input.messages contains the projected external input payload",
)
async def test_input_content_projects_external_input_event(tmp_path, observed):
    _, spans, _, _ = observed
    store = create_store(location=tmp_path / "mapping", now=lambda: datetime.now(UTC))
    await store.initialize()
    provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content="ok")]
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            provider.extension(),
            telemetry(TelemetryConfig(enabled=True, capture_content="SPAN_ONLY")),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.create_session(session_id="session")
    await runtime.submit_event(
        event=ExternalInputEvent(
            session_id="session",
            source="timer",
            name="tick",
            value={"attempt": 1},
        )
    )
    await runtime.run(session_id="session")

    client_spans = [span for span in spans if span.kind == SpanKind.CLIENT]
    assert len(client_spans) == 1
    raw_messages = client_spans[0].attributes["gen_ai.input.messages"]
    messages = json.loads(raw_messages) if isinstance(raw_messages, str) else raw_messages
    assert isinstance(messages, (list, tuple)) and len(messages) == 1
    message = messages[0]
    assert isinstance(message, dict) and message["role"] == "user"
    parts = message["parts"]
    assert isinstance(parts, (list, tuple)) and len(parts) == 1
    part = parts[0]
    assert isinstance(part, dict) and part["type"] == "text"
    assert isinstance(part["content"], str)
    assert json.loads(part["content"]) == {
        "source": "timer",
        "name": "tick",
        "value": {"attempt": 1},
    }
