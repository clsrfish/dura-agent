"""Transport-independent Service protocol input, output, and error contracts."""

from duraagent.services.protocol import (
    CreateSessionInput,
    RequestError,
    RuntimeObservationItem,
    RuntimeObservationKind,
    SessionExecutionState,
    SessionSummary,
    SubmitExternalEventInput,
    UpdateSessionMetadataInput,
)
from tests._support.spec import spec


@spec(
    given="a RequestError",
    when="its dict view is mutated",
    then="the error stays unchanged",
)
def test_error_data_is_detached_and_has_a_stable_code():
    error = RequestError(code="invalid_request", message="Invalid value")
    view = error.as_dict()
    view["message"] = "Changed by caller"
    assert error.message == "Invalid value"
    assert str(error) == "[invalid_request] Invalid value"


@spec(
    given="session input and summary mappings",
    when="created",
    then="all contract fields match",
)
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
    external_input: SubmitExternalEventInput = {
        "session_id": "s1",
        "source": "email",
        "name": "received",
        "value": {"subject": "hello"},
        "event_id": "ext-1",
        "causation_id": "cause-1",
        "correlation_id": "corr-1",
    }
    summary: SessionSummary = {
        "session_id": "s1",
        "model": "mock/vendor/model",
        "metadata": {"tags": ["a"], "label": "updated"},
        "execution_state": state,
        "waiting_call_count": 1,
        "pending_input_count": 0,
        "last_wake_source": "external:email/received",
        "needs_attention": True,
        "can_resume": False,
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:01:00+00:00",
    }
    assert create_input["metadata"] == {"parent_id": "root", "tags": ["a"]}
    assert update_input["event_id"] == "evt-1"
    assert external_input["source"] == "email"
    assert summary["execution_state"] == "waiting"
    assert summary["last_wake_source"] == "external:email/received"
    assert summary["needs_attention"] is True


@spec(
    given="a RuntimeObservationItem mapping",
    when="created",
    then="kind and summary fields match",
)
def test_runtime_observation_contract_is_a_plain_mapping():
    kind: RuntimeObservationKind = "session_state_changed"
    summary: SessionSummary = {
        "session_id": "s1",
        "model": "mock/vendor/model",
        "metadata": {},
        "execution_state": "running",
        "waiting_call_count": 0,
        "pending_input_count": 1,
        "last_wake_source": "user",
        "needs_attention": False,
        "can_resume": False,
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:01:00+00:00",
    }
    item: RuntimeObservationItem = {
        "kind": kind,
        "session_id": "s1",
        "summary": summary,
        "timestamp": "2026-01-01T00:01:00+00:00",
    }
    assert item["kind"] == "session_state_changed"
    assert item["summary"]["execution_state"] == "running"
