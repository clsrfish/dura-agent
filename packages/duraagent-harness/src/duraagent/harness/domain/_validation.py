from copy import deepcopy
from dataclasses import fields, is_dataclass
from datetime import datetime
from math import isfinite
from typing import overload

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from referencing import Registry
from referencing.exceptions import Unresolvable

type Json = bool | int | float | str | list[Json] | dict[str, Json] | None

VALID_SESSION_MODES = ("foreground", "background")
DEFAULT_SESSION_MODE = "foreground"


def valid_session_mode(value: object) -> str:
    if not isinstance(value, str) or value not in VALID_SESSION_MODES:
        raise ValueError("Session mode must be 'foreground' or 'background'")
    return value


def nonblank(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")


def finite_json(value: object) -> None:
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and isfinite(value):
        return
    if isinstance(value, list):
        for item in value:
            finite_json(item)
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for item in value.values():
            finite_json(item)
        return
    raise ValueError("Expected a finite JSON value")


def json_equal(left: object, right: object) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            json_equal(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list | tuple) and isinstance(right, list | tuple):
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if is_dataclass(left) and is_dataclass(right):
        return all(
            json_equal(getattr(left, field.name), getattr(right, field.name))
            for field in fields(left)
        )
    return left == right


def valid_schema(schema: dict[str, Json]) -> None:
    finite_json(schema)
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as error:
        raise ValueError(f"Invalid response schema: {error.message}") from error


def matches_schema(value: Json, schema: dict[str, Json]) -> None:
    finite_json(value)
    valid_schema(schema)
    try:
        Draft202012Validator(schema, registry=Registry()).validate(value)
    except ValidationError as error:
        raise ValueError(f"Response violates its result schema: {error.message}") from error
    except Unresolvable as error:
        raise ValueError("Response schema references an unavailable resource") from error


def aware_time(value: datetime | None) -> None:
    if value is not None and (
        not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None
    ):
        raise ValueError("Timestamps must be timezone aware")


@overload
def revalidated[T](value: tuple[T, ...]) -> tuple[T, ...]: ...


@overload
def revalidated[T](value: T) -> T: ...


def revalidated(value: object) -> object:
    """Reconstruct nested values so copied or tampered candidates cannot bypass validation."""
    if is_dataclass(value) and not isinstance(value, type):
        return type(value)(
            **{field.name: revalidated(getattr(value, field.name)) for field in fields(value)}
        )
    if isinstance(value, tuple):
        return tuple(revalidated(item) for item in value)
    return deepcopy(value)
