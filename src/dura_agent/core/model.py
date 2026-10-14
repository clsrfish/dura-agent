"""Model settings, messages, requests, responses and the Provider contract."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator

from dura_agent.core.tools.contracts import ToolCall, ToolDefinition, ToolOutcome


class UserModelMessage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Literal["user"] = "user"
    content: str


class SystemModelMessage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Literal["system"] = "system"
    content: str


class AssistantModelMessage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Literal["assistant"] = "assistant"
    content: str
    tool_calls: tuple[ToolCall, ...] = ()


class ToolModelMessage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Literal["tool"] = "tool"
    tool_call_id: str
    outcome: ToolOutcome
    result: JsonValue


ModelMessage = Annotated[
    SystemModelMessage | UserModelMessage | AssistantModelMessage | ToolModelMessage,
    Field(discriminator="role"),
]


class ModelSettings(BaseModel):
    """Persisted model selection; providers validate support for requested settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    provider: str | None = Field(default=None, min_length=1)
    reasoning_effort: str | None = Field(default=None, min_length=1)
    # Model capacity, not an output token limit; it does not enable truncation or compression.
    context_window_tokens: int | None = Field(default=None, gt=0, strict=True)

    @field_validator("name", "provider", "reasoning_effort")
    @classmethod
    def nonblank_names(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("model settings must not be blank")
        return value


class ModelRequest(BaseModel):
    """Complete Provider input rebuilt from bounded history, Session settings and tool catalog.

    No separate request snapshot is stored; fingerprint verifies that recovery
    reconstructs the same input that passed interception.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    messages: tuple[ModelMessage, ...]
    tools: tuple[ToolDefinition, ...] = ()
    model: ModelSettings | None = None

    @property
    def fingerprint(self) -> str:
        payload = self.model_dump(mode="json")
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(encoded.encode()).hexdigest()

    @model_validator(mode="after")
    def validate_conversation(self) -> Self:
        if len({tool.name for tool in self.tools}) != len(self.tools):
            raise ValueError("model request has duplicate tool definitions")
        known: set[str] = set()
        pending: set[str] = set()
        for message in self.messages:
            if isinstance(message, ToolModelMessage):
                if message.tool_call_id not in pending:
                    raise ValueError("model request contains an unmatched tool result")
                pending.remove(message.tool_call_id)
            else:
                if pending:
                    raise ValueError("model request interrupts pending tool results")
                if isinstance(message, AssistantModelMessage):
                    for call in message.tool_calls:
                        if call.tool_call_id in known:
                            raise ValueError("model request contains duplicate tool calls")
                        known.add(call.tool_call_id)
                        pending.add(call.tool_call_id)
        if pending:
            raise ValueError("model request has missing tool results")
        return self


class ModelResponse(BaseModel):
    """Provider output, not a committed fact; Runtime converts it to events for history."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    stop_reason: str | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    response_model: str | None = None
    response_id: str | None = None


class ModelProvider(Protocol):
    async def complete(self, request: ModelRequest) -> ModelResponse:
        """Honor the requested model/settings or explicitly reject unsupported settings."""
        ...
