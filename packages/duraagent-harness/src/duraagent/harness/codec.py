"""Versioned JSON encoding for domain records, independent of persistence envelopes."""

import json
from dataclasses import fields, is_dataclass
from datetime import datetime

from duraagent.harness.domain import events, value_objects
from duraagent.harness.domain._validation import finite_json, revalidated
from duraagent.harness.domain.events import Event
from duraagent.harness.domain.value_objects import ModelResponse, ToolResponse

_TYPES = {
    value.__name__: value
    for module in (events, value_objects)
    for value in vars(module).values()
    if isinstance(value, type) and is_dataclass(value)
}


def _encode(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "type": type(value).__name__,
            "fields": {field.name: _encode(getattr(value, field.name)) for field in fields(value)},
        }
    if isinstance(value, datetime):
        return {"datetime": value.isoformat()}
    if isinstance(value, tuple):
        return {"tuple": [_encode(item) for item in value]}
    if isinstance(value, dict):
        return {"object": {key: _encode(item) for key, item in value.items()}}
    if isinstance(value, list):
        return [_encode(item) for item in value]
    finite_json(value)
    return value


def _decode(value: object) -> object:
    if isinstance(value, list):
        return [_decode(item) for item in value]
    if not isinstance(value, dict):
        finite_json(value)
        return value
    if set(value) == {"object"} and isinstance(value["object"], dict):
        return {key: _decode(item) for key, item in value["object"].items()}
    if set(value) == {"tuple"} and isinstance(value["tuple"], list):
        return tuple(_decode(item) for item in value["tuple"])
    if set(value) == {"datetime"} and isinstance(value["datetime"], str):
        return datetime.fromisoformat(value["datetime"])
    if set(value) == {"type", "fields"} and isinstance(value["fields"], dict):
        record_type = _TYPES.get(value["type"])
        if record_type is not None:
            try:
                return record_type(**{key: _decode(item) for key, item in value["fields"].items()})
            except TypeError as error:
                raise ValueError("Malformed record fields") from error
    raise ValueError("Unknown serialized value")


def encode_event(event: Event) -> str:
    if not isinstance(event, Event):
        raise ValueError("Only Event records have an Event encoding")
    return json.dumps({"version": 1, "record": _encode(revalidated(event))}, allow_nan=False)


def decode_event(serialized: str) -> Event:
    data = json.loads(serialized)
    if (
        not isinstance(data, dict)
        or set(data) != {"version", "record"}
        or type(data["version"]) is not int
        or data["version"] != 1
    ):
        raise ValueError("Unsupported Event encoding")
    record = _decode(data["record"])
    if not isinstance(record, Event):
        raise ValueError("Encoding does not contain an Event")
    return record


def encode_report(report: ModelResponse | ToolResponse) -> str:
    if not isinstance(report, ModelResponse | ToolResponse):
        raise ValueError("Only ModelResponse or ToolResponse records have a report encoding")
    return json.dumps({"version": 1, "record": _encode(revalidated(report))}, allow_nan=False)


def decode_report(serialized: str) -> ModelResponse | ToolResponse:
    data = json.loads(serialized)
    if (
        not isinstance(data, dict)
        or set(data) != {"version", "record"}
        or type(data["version"]) is not int
        or data["version"] != 1
    ):
        raise ValueError("Unsupported report encoding")
    record = _decode(data["record"])
    if not isinstance(record, ModelResponse | ToolResponse):
        raise ValueError("Encoding does not contain a report")
    return record
