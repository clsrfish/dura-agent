"""Serializable human interaction contracts, independent of interceptor plugins."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from jsonschema import exceptions, validators
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)
from referencing import Registry


def validate_schema(schema: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Check a JSON Schema without retrieving external resources."""
    try:
        json.dumps(schema, allow_nan=False)
        validators.validator_for(schema).check_schema(schema)
    except (ValueError, exceptions.SchemaError) as error:
        raise ValueError(f"invalid input schema: {error}") from error
    return schema


class InputRequest(BaseModel):
    """Durable request shared by approval interceptors and input tools.

    Their execution entry points remain separate.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1)
    kind: Literal["approval", "input"]
    prompt: str
    input_schema: dict[str, JsonValue]
    allowed_actors: tuple[str, ...] = ()
    expires_at: AwareDatetime | None = None

    @field_validator("allowed_actors")
    @classmethod
    def validate_actors(cls, actors: tuple[str, ...]) -> tuple[str, ...]:
        if any(not actor.strip() for actor in actors):
            raise ValueError("allowed actors must be nonempty identifiers")
        return actors

    @field_validator("input_schema")
    @classmethod
    def check_schema(cls, schema: dict[str, JsonValue]) -> dict[str, JsonValue]:
        return validate_schema(schema)

    @model_validator(mode="after")
    def require_approval_actors(self) -> InputRequest:
        if self.kind == "approval" and not self.allowed_actors:
            raise ValueError("approval requests require allowed actors")
        return self


class InputResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str = Field(min_length=1)
    actor_id: str = Field(min_length=1)
    value: JsonValue

    @field_validator("actor_id")
    @classmethod
    def check_actor(cls, actor_id: str) -> str:
        if not actor_id.strip():
            raise ValueError("actor_id must be a nonempty identifier")
        return actor_id

    @field_validator("value")
    @classmethod
    def check_json(cls, value: JsonValue) -> JsonValue:
        json.dumps(value, allow_nan=False)
        return value


def validate_response(
    request: InputRequest, response: InputResponse, *, now: datetime | None = None
) -> None:
    """Validate before commit; replay must use persisted receipt time to preserve acceptance.

    Callers authenticate actors; this function only checks who may answer. An empty
    allowlist permits any actor for ordinary input, but approvals require an explicit
    allowlist. Schema validation does not load external references.
    """
    evaluated_at = datetime.now(UTC) if now is None else now
    if evaluated_at.tzinfo is None or evaluated_at.utcoffset() is None:
        raise ValueError("response receipt time must be timezone-aware")
    if response.request_id != request.request_id:
        raise ValueError("response request_id does not match the pending request")
    if not response.actor_id.strip():
        raise ValueError("actor_id must be a nonempty identifier")
    if request.kind == "approval" and not request.allowed_actors:
        raise ValueError("approval requests require allowed actors")
    if request.allowed_actors and response.actor_id not in request.allowed_actors:
        raise ValueError("actor is not allowed to answer this request")
    if request.expires_at is not None and request.expires_at <= evaluated_at:
        raise ValueError("input request has expired")
    validate_schema(request.input_schema)
    try:
        json.dumps(response.value, allow_nan=False)
        validator = validators.validator_for(request.input_schema)(
            request.input_schema,
            registry=Registry(),
            format_checker=validators.Draft202012Validator.FORMAT_CHECKER,
        )
        validator.validate(response.value)
    except Exception as error:
        # Unresolved references also fail closed: never resume an unverifiable reply.
        raise ValueError(f"response does not satisfy input schema: {error}") from error
