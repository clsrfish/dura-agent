import json

from duraagent.harness.domain import ExternalInputEvent
from duraagent.harness.extensions.builtin.telemetry._mapping import input_content
from duraagent.harness.runtime import ModelInput


def test_input_content_projects_external_input_event():
    external = ExternalInputEvent(
        session_id="session",
        source="timer",
        name="tick",
        value={"attempt": 1},
    )
    attributes = input_content(ModelInput(events=(external,)))
    messages = attributes["gen_ai.input.messages"]
    assert isinstance(messages, list) and len(messages) == 1
    message = messages[0]
    assert isinstance(message, dict) and message["role"] == "user"
    parts = message["parts"]
    assert isinstance(parts, list) and len(parts) == 1
    part = parts[0]
    assert isinstance(part, dict) and part["type"] == "text"
    assert isinstance(part["content"], str)
    assert json.loads(part["content"]) == {
        "source": "timer",
        "name": "tick",
        "value": {"attempt": 1},
    }
