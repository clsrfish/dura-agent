from __future__ import annotations

from datetime import UTC, datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, field_validator

from dura_agent.core.interaction import InputRequest, validate_schema
from dura_agent.core.tools import ToolDefinition, ToolExecutionError


class InputConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    allowed_actors: list[str] = Field(default_factory=list)
    timeout_seconds: int | None = Field(default=None, gt=0)

    @field_validator("allowed_actors")
    @classmethod
    def check_actors(cls, actors: list[str]) -> list[str]:
        InputRequest.validate_actors(tuple(actors))
        return actors


class AskUserArguments(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt: str = Field(min_length=1)
    input_schema: dict[str, JsonValue] = {"type": "string"}

    @field_validator("prompt")
    @classmethod
    def check_prompt(cls, prompt: str) -> str:
        if not prompt.strip():
            raise ValueError("prompt must not be blank")
        return prompt

    @field_validator("input_schema")
    @classmethod
    def check_schema(cls, schema: dict[str, JsonValue]) -> dict[str, JsonValue]:
        return validate_schema(schema)


class AskUserTool:
    """Construct a durable request; the runtime turns the reply into the tool result."""

    def __init__(self, config: InputConfig) -> None:
        self._config = config.model_copy(deep=True)

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="ask_user",
            description="Ask the user a question and wait for their response.",
            input_schema=AskUserArguments.model_json_schema(),
            execution="input",
            binding=self._config.model_dump(mode="json"),
        )

    async def invoke(self, arguments: dict[str, JsonValue]) -> InputRequest:
        try:
            parsed = AskUserArguments.model_validate(arguments, strict=True)
        except ValidationError as error:
            raise ToolExecutionError(f"invalid ask_user arguments: {error}") from error
        timeout = self._config.timeout_seconds
        return InputRequest(
            kind="input",
            prompt=parsed.prompt,
            input_schema=parsed.input_schema,
            allowed_actors=tuple(self._config.allowed_actors),
            expires_at=datetime.now(UTC) + timedelta(seconds=timeout) if timeout else None,
        )
