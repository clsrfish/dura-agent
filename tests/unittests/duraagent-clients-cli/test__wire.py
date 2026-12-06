from typing import get_args

import pytest
from jsonschema import Draft202012Validator, ValidationError

from duraagent.clients.cli import _wire
from duraagent.clients.cli._wire import (
    INPUT_RECEIPT_SCHEMA,
    RUNTIME_OBSERVATION_ITEM_SCHEMA,
    SESSION_SCHEMA,
    SESSION_SUMMARY_SCHEMA,
)
from duraagent.services.protocol import contracts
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


def test_wire_schemas_match_services_protocol_contracts():
    """Keep CLI wire JSON schemas reconciled with duraagent.services.protocol TypedDicts."""
    pairs = [
        (contracts.ModelResource, _wire.MODEL_SCHEMA),
        (contracts.SessionSummary, _wire.SESSION_SUMMARY_SCHEMA),
        (contracts.HistoryItem, _wire.HISTORY_ITEM_SCHEMA),
        (contracts.InputReceipt, _wire.INPUT_RECEIPT_SCHEMA),
        (contracts.CancelSessionResult, _wire.CANCEL_SESSION_RESULT_SCHEMA),
        (contracts.SessionUsageMetrics, _wire.SESSION_USAGE_SCHEMA),
        (contracts.SessionResource, _wire.SESSION_SCHEMA),
        (contracts.SessionConfiguration, _wire.SESSION_SCHEMA["properties"]["config"]),
        (
            contracts.ModelConfiguration,
            _wire.SESSION_SCHEMA["properties"]["config"]["properties"]["model"],
        ),
        (contracts.InputReference, _wire.SESSION_SCHEMA["properties"]["pending_inputs"]["items"]),
        (contracts.CallResource, _wire.SESSION_SCHEMA["properties"]["calls"]["items"]),
        (contracts.EphemeralUpdateItem, _wire.EPHEMERAL_UPDATE_SCHEMA),
        (contracts.RuntimeObservationItem, _wire.RUNTIME_OBSERVATION_ITEM_SCHEMA),
        (contracts.TriggerResource, _wire.TRIGGER_SCHEMA),
        (contracts.DeleteTriggerResult, _wire.DELETE_TRIGGER_SCHEMA),
        (contracts.ExtensionActionResource, _wire.EXTENSION_ACTION_SCHEMA),
        (contracts.ExtensionResource, _wire.EXTENSION_SCHEMA),
        (contracts.UpdateExtensionResult, _wire.UPDATE_EXTENSION_RESULT_SCHEMA),
        (contracts.InvokeExtensionActionResult, _wire.INVOKE_EXTENSION_ACTION_RESULT_SCHEMA),
        (contracts.PendingInputUpdatedResult, _wire.PENDING_INPUT_UPDATED_SCHEMA),
        (contracts.PendingInputDeletedResult, _wire.PENDING_INPUT_DELETED_SCHEMA),
    ]
    for typed_dict, schema in pairs:
        expected_fields = set(typed_dict.__annotations__)
        actual_fields = set(schema["properties"])
        assert actual_fields == expected_fields, (
            f"{typed_dict.__name__} field drift: "
            f"missing={expected_fields - actual_fields}, extra={actual_fields - expected_fields}"
        )
        assert set(schema["required"]) == set(typed_dict.__required_keys__), (
            f"{typed_dict.__name__} required-key drift: "
            f"schema={set(schema['required'])}, contract={set(typed_dict.__required_keys__)}"
        )

    enum_pairs = [
        (contracts.EphemeralKind, _wire.EPHEMERAL_UPDATE_SCHEMA["properties"]["kind"]["enum"]),
        (
            contracts.SessionExecutionState,
            _wire.SESSION_SUMMARY_SCHEMA["properties"]["execution_state"]["enum"],
        ),
        (
            contracts.InboxDisposition,
            _wire.SESSION_SCHEMA["properties"]["pending_inputs"]["items"]["properties"][
                "disposition"
            ]["enum"],
        ),
        (
            contracts.RuntimeObservationKind,
            _wire.RUNTIME_OBSERVATION_ITEM_SCHEMA["properties"]["kind"]["enum"],
        ),
        (contracts.ExtensionStatus, _wire.EXTENSION_SCHEMA["properties"]["status"]["enum"]),
        (
            contracts.ExtensionReloadPolicy,
            _wire.EXTENSION_SCHEMA["properties"]["reload_policy"]["enum"],
        ),
        (contracts.TriggerKind, _wire.TRIGGER_SCHEMA["properties"]["kind"]["enum"]),
        (contracts.TriggerStatus, _wire.TRIGGER_SCHEMA["properties"]["status"]["enum"]),
        (contracts.MisfirePolicy, _wire.TRIGGER_SCHEMA["properties"]["misfire_policy"]["enum"]),
    ]
    for alias, wire_enum in enum_pairs:
        expected = set(get_args(alias.__value__))
        assert set(wire_enum) == expected, f"{alias.__name__} enum drift: {wire_enum} != {expected}"
