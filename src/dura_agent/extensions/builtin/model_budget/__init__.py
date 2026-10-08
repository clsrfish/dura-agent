"""Model-budget extension scaffold; accounting and enforcement are not implemented."""

from pydantic import BaseModel, ConfigDict

from dura_agent.core.hooks.model_call import ModelCallExtensionPoint
from dura_agent.extensions.builtin.model_budget.interceptor import ModelBudgetInterceptor
from dura_agent.extensions.contracts import Extension

__all__ = ["ModelBudgetConfig", "ModelBudgetInterceptor", "model_budget_extension"]


class ModelBudgetConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def model_budget_extension(config: ModelBudgetConfig) -> Extension:
    return Extension(
        id="model_budget",
        version="1",
        model_call=ModelCallExtensionPoint(interceptors=(ModelBudgetInterceptor(),)),
    )
