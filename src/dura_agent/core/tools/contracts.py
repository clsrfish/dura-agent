"""Tool definitions, requested actions and result constraints."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Literal
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue, field_validator

from dura_agent.core._validation import validate_receipt, validate_schema, validate_value

type ToolOutcome = Literal["succeeded", "failed", "unknown"]


class ToolDispatch(BaseModel):
    """An authorized tool request and its answer constraints.

    The executor owns the payload's meaning. A successful answer must satisfy
    the declared schema and arrive before the deadline.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1)
    arguments: dict[str, JsonValue]
    result_schema: dict[str, JsonValue] = Field(default_factory=dict)
    expires_at: AwareDatetime | None = None

    _schema = field_validator("result_schema")(validate_schema)

    @field_validator("arguments")
    @classmethod
    def validate_arguments(cls, arguments: dict[str, JsonValue]) -> dict[str, JsonValue]:
        json.dumps(arguments, allow_nan=False)
        return arguments

    def validate_result(
        self,
        value: JsonValue,
        *,
        received_at: datetime,
        outcome: ToolOutcome = "succeeded",
    ) -> None:
        validate_receipt(expires_at=self.expires_at, received_at=received_at)
        # Failure details need not satisfy the successful answer's schema.
        validate_value(self.result_schema if outcome == "succeeded" else {}, value)


class ToolCall(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_call_id: str
    name: str
    arguments: dict[str, JsonValue]


class ToolDefinition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str
    input_schema: dict[str, JsonValue]
    version: str = Field(default="1", min_length=1)
    binding: dict[str, JsonValue] = Field(default_factory=dict)
