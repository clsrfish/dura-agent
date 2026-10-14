from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from dura_agent.core.execution import (
    Continue,
    InterceptionPhase,
    InterceptorContext,
    InterceptorDecision,
    Reject,
)


class ToolCallBudgetConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    limit: int = Field(ge=0)


class ToolCallBudgetInterceptor(BaseModel):
    """Reject tool operations once the current run's durable call budget is used."""

    phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: Literal["tool_call_budget"] = "tool_call_budget"
    version: Literal["1"] = "1"
    config: ToolCallBudgetConfig

    @property
    def binding(self) -> dict[str, JsonValue]:
        return self.config.model_dump(mode="json")

    async def intercept(self, context: InterceptorContext) -> InterceptorDecision:
        if context.tool_calls_completed >= self.config.limit:
            return Reject(
                reason=f"tool call budget exceeded: limit={self.config.limit}, "
                f"used={context.tool_calls_completed}"
            )
        return Continue()
