"""Assembly-time contributions and registration; optional integrations are imported explicitly."""

from dura_agent.extensions.contracts import Extension
from dura_agent.extensions.registry import ExtensionRegistry
from dura_agent.extensions.spec import ExtensionSpec

__all__ = ["Extension", "ExtensionRegistry", "ExtensionSpec"]
