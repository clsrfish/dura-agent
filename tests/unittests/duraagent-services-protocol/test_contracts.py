from duraagent.services.protocol import (
    CreateSessionInput,
    RequestError,
    SessionExecutionState,
    SessionSummary,
    UpdateSessionMetadataInput,
)


def test_error_data_is_detached_and_has_a_stable_code():
    error = RequestError(code="invalid_request", message="Invalid value")
    view = error.as_dict()
    view["message"] = "Changed by caller"
    assert error.message == "Invalid value"
    assert str(error) == "[invalid_request] Invalid value"


def test_session_summary_and_metadata_contracts_are_plain_mappings():
    state: SessionExecutionState = "waiting"
    create_input: CreateSessionInput = {
        "session_id": "s1",
        "model": "mock/vendor/model",
        "metadata": {"parent_id": "root", "tags": ["a"]},
    }
    update_input: UpdateSessionMetadataInput = {
        "session_id": "s1",
        "metadata": {"parent_id": None, "label": "updated"},
        "event_id": "evt-1",
    }
    summary: SessionSummary = {
        "session_id": "s1",
        "model": "mock/vendor/model",
        "metadata": {"tags": ["a"], "label": "updated"},
        "execution_state": state,
        "waiting_call_count": 1,
        "pending_input_count": 0,
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:01:00+00:00",
    }
    assert create_input["metadata"] == {"parent_id": "root", "tags": ["a"]}
    assert update_input["event_id"] == "evt-1"
    assert summary["execution_state"] == "waiting"
