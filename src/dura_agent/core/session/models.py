"""Session configuration and execution bindings."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

from dura_agent.core.tools.contracts import ToolDefinition

type SessionId = str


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


class AgentSessionConfig(BaseModel):
    """Configuration fixed at Session creation, not replaced by new defaults on restore."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_operations_per_run: int = Field(gt=0)
    system_prompt: str | None = None
    model: ModelSettings | None = None


class InterceptorBinding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    hook: Literal["model_call", "tool_call"]
    id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    config: dict[str, JsonValue] = Field(default_factory=dict)
    phases: tuple[Literal["before", "after"], ...]

    @field_validator("id", "version")
    @classmethod
    def nonblank_identity(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("interceptor identity must not be blank")
        return value


class ExtensionBinding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    version: str
    config: dict[str, JsonValue] = Field(default_factory=dict)
    points: tuple[Literal["tools", "model_call", "tool_call", "run"], ...]


class SessionBinding(BaseModel):
    """Execution requirements, separate from application metadata.

    Equality is the single rule for both worker selection and restoration.
    Extensions explicitly excluded from binding do not constrain durable execution.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    profile_name: str | None = None
    config: AgentSessionConfig | None = None
    tools: tuple[ToolDefinition, ...] = ()
    interceptors: tuple[InterceptorBinding, ...] = ()
    extensions: tuple[ExtensionBinding, ...] = ()

    def canonical_json(self) -> str:
        """Use exact JSON equality for both in-memory checks and indexed storage queries."""
        return json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False
        )

    def matches(self, other: SessionBinding) -> bool:
        return self.canonical_json() == other.canonical_json()

    def interceptor_version(
        self,
        *,
        hook: Literal["model_call", "tool_call"],
        source_id: str,
        phase: Literal["before", "after"],
    ) -> str:
        matches = [item for item in self.interceptors if item.hook == hook and item.id == source_id]
        if len(matches) != 1:
            raise ValueError(f"interceptor source must have one binding for {hook}: {source_id}")
        binding = matches[0]
        if phase not in binding.phases:
            raise ValueError(f"interceptor source does not support {phase}: {source_id}")
        return binding.version
