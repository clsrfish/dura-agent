"""Tests for _wire.py."""

import pytest
from jsonschema import Draft202012Validator, ValidationError

from duraagent.clients.cli._wire import (
    INPUT_RECEIPT_SCHEMA,
    SESSION_SCHEMA,
)
from tests._support.cli_resources import snapshot as snapshot


def test_resources_and_admission_receipts_have_distinct_wire_contracts(snapshot):
    receipt = {"session_id": "session", "event_id": "input", "created": True}
    Draft202012Validator(SESSION_SCHEMA).validate(snapshot)
    Draft202012Validator(INPUT_RECEIPT_SCHEMA).validate(receipt)
    with pytest.raises(ValidationError):
        Draft202012Validator(SESSION_SCHEMA).validate(receipt)
    with pytest.raises(ValidationError):
        Draft202012Validator(INPUT_RECEIPT_SCHEMA).validate(snapshot)
    for extra in ("state", "latest_model_result", "admission"):
        with pytest.raises(ValidationError):
            Draft202012Validator(SESSION_SCHEMA).validate({**snapshot, extra: None})
