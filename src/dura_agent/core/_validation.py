"""Shared value validation, without interaction or execution policy."""

import json
from datetime import datetime

from jsonschema import exceptions, validators
from pydantic import JsonValue
from referencing import Registry
from referencing.exceptions import Unresolvable


def validate_schema(schema: dict[str, JsonValue]) -> dict[str, JsonValue]:
    try:
        json.dumps(schema, allow_nan=False)
        validators.validator_for(schema).check_schema(schema)
    except (ValueError, exceptions.SchemaError) as error:
        raise ValueError(f"invalid input schema: {error}") from error
    return schema


def validate_value(schema: dict[str, JsonValue], value: JsonValue) -> None:
    validate_schema(schema)
    try:
        json.dumps(value, allow_nan=False)
        validators.validator_for(schema)(
            schema,
            registry=Registry(),
            format_checker=validators.Draft202012Validator.FORMAT_CHECKER,
        ).validate(value)
    except (ValueError, exceptions.ValidationError, Unresolvable) as error:
        raise ValueError(f"response does not satisfy input schema: {error}") from error


def validate_actor(actor_id: str) -> str:
    if not actor_id.strip():
        raise ValueError("actor_id must be a nonempty identifier")
    return actor_id


def validate_receipt(
    *,
    actor_id: str,
    allowed_actors: tuple[str, ...],
    expires_at: datetime | None,
    received_at: datetime,
) -> None:
    validate_actor(actor_id)
    if received_at.tzinfo is None or received_at.utcoffset() is None:
        raise ValueError("response receipt time must be timezone-aware")
    if allowed_actors and actor_id not in allowed_actors:
        raise ValueError("actor is not allowed to answer this request")
    if expires_at is not None and expires_at <= received_at:
        raise ValueError("request has expired")
