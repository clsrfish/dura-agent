"""External inquiry tools, declarative tool approval, and builtin extensions."""

from duraagent.harness.extensions.api import ExtensionRegistry, ExtensionSpec

from ._extension import BuiltinConfig, builtin
from ._extension import register as _register_builtin
from .compaction import register as _register_compaction
from .hooks.tool_approval import ApprovalAction, ApprovalRule
from .memory import register as _register_memory
from .retry import register as _register_retry
from .session import register as _register_session
from .skills import register as _register_skills
from .subagents import register as _register_subagents
from .telemetry import register as _register_telemetry
from .triggers import register as _register_triggers


def register(registry: ExtensionRegistry) -> tuple[ExtensionSpec, ...]:
    """Register all extensions bundled in duraagent-harness-extensions-builtin."""
    return (
        _register_builtin(registry),
        _register_skills(registry),
        _register_compaction(registry),
        _register_retry(registry),
        _register_subagents(registry),
        _register_telemetry(registry),
        _register_triggers(registry),
        _register_memory(registry),
        _register_session(registry),
    )


__all__ = ["ApprovalAction", "ApprovalRule", "BuiltinConfig", "builtin", "register"]
