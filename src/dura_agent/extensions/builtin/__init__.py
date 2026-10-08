from __future__ import annotations

from dura_agent.extensions.builtin.context_compression import (
    ContextCompressionConfig,
    context_compression_extension,
)
from dura_agent.extensions.builtin.hitl import HitlConfig, hitl_extension
from dura_agent.extensions.builtin.logging import LoggingConfig, logging_extension
from dura_agent.extensions.builtin.model_budget import ModelBudgetConfig, model_budget_extension
from dura_agent.extensions.builtin.tool_budget import ToolCallBudgetConfig, tool_budget_extension
from dura_agent.extensions.builtin.tools import BuiltinToolsConfig, builtin_tools_extension
from dura_agent.extensions.registry import ExtensionRegistry


def default_extension_registry() -> ExtensionRegistry:
    registry = ExtensionRegistry()
    registry.register(
        "builtin_tools",
        "1",
        BuiltinToolsConfig,
        lambda config: builtin_tools_extension(enabled=config.enabled, skills=config.skills),
    )
    registry.register("logging", "1", LoggingConfig, logging_extension)
    registry.register("hitl", "1", HitlConfig, hitl_extension)
    registry.register("tool_call_budget", "1", ToolCallBudgetConfig, tool_budget_extension)
    registry.register("model_budget", "1", ModelBudgetConfig, model_budget_extension)
    registry.register(
        "context_compression", "1", ContextCompressionConfig, context_compression_extension
    )
    return registry
