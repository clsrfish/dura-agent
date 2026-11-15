from dataclasses import dataclass, field

from duraagent.harness.extensions.api import (
    CallContributions,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
)

from .hooks.tool_approval import ToolApproval
from .tools.inquire import inquire


@dataclass(frozen=True, kw_only=True)
class BuiltinConfig:
    require_approval: list[str] = field(default_factory=list)

    def __post_init__(self):
        if (
            not isinstance(self.require_approval, list)
            or any(not isinstance(name, str) or not name.strip() for name in self.require_approval)
            or len(set(self.require_approval)) != len(self.require_approval)
            or "inquire" in self.require_approval
        ):
            raise ValueError("Approval selection requires unique non-inquiry tool names")


def register(registry: ExtensionRegistry) -> ExtensionSpec:
    registry.register(
        "builtin",
        "1",
        BuiltinConfig,
        lambda config: builtin(require_approval=tuple(config.require_approval)),
    )
    return ExtensionSpec(id="builtin", version="1")


def builtin(*, require_approval: tuple[str, ...] = ()) -> Extension:
    """Expose external inquiry and require approval for the selected tool names."""
    if isinstance(require_approval, str):
        raise ValueError("Approval selection requires a sequence of tool names")
    settings = BuiltinConfig(require_approval=list(require_approval))
    require_approval = tuple(settings.require_approval)
    return Extension(
        id="builtin",
        version="1",
        config={"require_approval": list(require_approval)},
        tools=(inquire(),),
        tool_call=CallContributions(interceptors=(ToolApproval(require_approval),)),
    )
