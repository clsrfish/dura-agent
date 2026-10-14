from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, JsonValue

from dura_agent.core.execution import InterceptionPhase, InterceptorContext, InterceptorDecision


class ModelBudgetInterceptor(BaseModel):
    """Placeholder at the model-call hook; never imply that a budget was checked."""

    phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: Literal["model_budget"] = "model_budget"
    version: Literal["1"] = "1"

    @property
    def binding(self) -> dict[str, JsonValue]:
        return {}

    async def intercept(self, context: InterceptorContext) -> InterceptorDecision:
        raise NotImplementedError(
            "model_budget is a scaffold; budget enforcement is not implemented"
        )
