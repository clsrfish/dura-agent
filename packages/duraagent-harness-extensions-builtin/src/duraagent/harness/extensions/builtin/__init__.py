"""External inquiry tools and declarative, inquiry-based tool approval."""

from ._extension import BuiltinConfig, builtin, register
from .hooks.tool_approval import ApprovalAction, ApprovalRule

__all__ = ["ApprovalAction", "ApprovalRule", "BuiltinConfig", "builtin", "register"]
