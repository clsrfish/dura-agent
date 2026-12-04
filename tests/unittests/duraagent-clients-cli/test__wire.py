import pytest
from jsonschema import Draft202012Validator, ValidationError

from duraagent.clients.cli._wire import (
    INPUT_RECEIPT_SCHEMA,
    RUNTIME_OBSERVATION_ITEM_SCHEMA,
    SESSION_SCHEMA,
    SESSION_SUMMARY_SCHEMA,
)
from tests._support.cli_resources import snapshot as snapshot


def test_resources_and_admission_receipts_have_distinct_wire_contracts(snapshot):
    receipt = {"session_id": "session", "event_id": "input", "created": True}
    summary = {
        "session_id": "session",
        "model": "mock/vendor/model",
        "metadata": {},
        "execution_state": "idle",
        "waiting_call_count": 0,
        "pending_input_count": 0,
        "last_wake_source": None,
        "needs_attention": False,
        "can_resume": False,
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
    }
    Draft202012Validator(SESSION_SCHEMA).validate(snapshot)
    Draft202012Validator(INPUT_RECEIPT_SCHEMA).validate(receipt)
    Draft202012Validator(SESSION_SUMMARY_SCHEMA).validate(summary)
    with pytest.raises(ValidationError):
        Draft202012Validator(SESSION_SCHEMA).validate(receipt)
    with pytest.raises(ValidationError):
        Draft202012Validator(INPUT_RECEIPT_SCHEMA).validate(snapshot)
    with pytest.raises(ValidationError):
        Draft202012Validator(SESSION_SUMMARY_SCHEMA).validate(snapshot)
    for extra in ("state", "latest_model_result", "admission"):
        with pytest.raises(ValidationError):
            Draft202012Validator(SESSION_SCHEMA).validate({**snapshot, extra: None})


def test_runtime_observation_item_wire_schema():
    valid = {
        "kind": "session_created",
        "session_id": "s1",
        "summary": {
            "session_id": "s1",
            "model": "mock/vendor/model",
            "metadata": {},
            "execution_state": "idle",
            "waiting_call_count": 0,
            "pending_input_count": 0,
            "last_wake_source": "external:email/received",
            "needs_attention": False,
            "can_resume": False,
            "created_at": "2026-01-01T00:00:00+00:00",
            "updated_at": "2026-01-01T00:00:00+00:00",
        },
        "timestamp": "2026-01-01T00:00:00+00:00",
    }
    Draft202012Validator(RUNTIME_OBSERVATION_ITEM_SCHEMA).validate(valid)
    for bad in (
        {**valid, "kind": "unknown"},
        {**valid, "session_id": "   "},
        {**valid, "timestamp": ""},
        {**valid, "extra": True},
    ):
        with pytest.raises(ValidationError):
            Draft202012Validator(RUNTIME_OBSERVATION_ITEM_SCHEMA).validate(bad)
