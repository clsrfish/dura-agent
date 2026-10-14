"""Per-run tool-call budgets through durable interception."""

from dura_agent.extensions.builtin.tool_budget.interceptor import (
    ToolCallBudgetConfig,
    ToolCallBudgetInterceptor,
)
from dura_agent.extensions.contracts import CallContributions, Extension

__all__ = ["ToolCallBudgetConfig", "ToolCallBudgetInterceptor", "tool_budget_extension"]


def tool_budget_extension(config: ToolCallBudgetConfig) -> Extension:
    return Extension(
        id="tool_call_budget",
        version="1",
        tool_call=CallContributions(interceptors=(ToolCallBudgetInterceptor(config=config),)),
    )
