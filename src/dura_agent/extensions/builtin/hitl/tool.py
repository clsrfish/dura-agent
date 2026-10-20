from __future__ import annotations

from datetime import UTC, datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

from dura_agent.core._validation import validate_schema
from dura_agent.core.tools import ToolDefinition
from dura_agent.core.tools.contracts import ToolDispatch


class InputConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    timeout_seconds: int | None = Field(default=None, gt=0)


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
    """Delegate a question to the Client; the user's answer is the tool's result."""

    def __init__(self, config: InputConfig) -> None:
        self._config = config.model_copy(deep=True)

    @property
    def arguments_type(self) -> type[AskUserArguments]:
        return AskUserArguments

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="ask_user",
            description="Ask the user a question and wait for their response.",
            input_schema=AskUserArguments.model_json_schema(),
            binding=self._config.model_dump(mode="json"),
        )

    async def prepare(self, arguments: AskUserArguments) -> ToolDispatch:
        timeout = self._config.timeout_seconds
        return ToolDispatch(
            arguments=arguments.model_dump(mode="json"),
            result_schema=arguments.input_schema,
            expires_at=datetime.now(UTC) + timedelta(seconds=timeout) if timeout else None,
        )
