"""Assembly-time contributions and registration; optional integrations are imported explicitly."""

from dura_agent.extensions.contracts import CallContributions, Extension
from dura_agent.extensions.registry import ExtensionRegistry

__all__ = [
    "CallContributions",
    "Extension",
    "ExtensionRegistry",
]
