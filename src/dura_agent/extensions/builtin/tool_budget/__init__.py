"""Per-run tool-call budgets through durable interception."""

from dura_agent.core.hooks.tool_call import ToolCallExtensionPoint
from dura_agent.extensions.builtin.tool_budget.interceptor import (
    ToolCallBudgetConfig,
    ToolCallBudgetInterceptor,
)
from dura_agent.extensions.contracts import Extension

__all__ = ["ToolCallBudgetConfig", "ToolCallBudgetInterceptor", "tool_budget_extension"]


def tool_budget_extension(config: ToolCallBudgetConfig) -> Extension:
    return Extension(
        id="tool_call_budget",
        version="1",
        tool_call=ToolCallExtensionPoint(interceptors=(ToolCallBudgetInterceptor(config=config),)),
    )
