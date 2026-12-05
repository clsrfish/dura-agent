from dataclasses import dataclass, field

from duraagent.harness.extensions.api import (
    CallContributions,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
    Json,
)

from .hooks.tool_approval import ApprovalAction, ApprovalRule, ToolApproval
from .tools.inquire import inquire

_VALID_ACTIONS = frozenset({"allow", "ask", "deny"})


@dataclass(frozen=True, kw_only=True)
class BuiltinConfig:
    require_approval: list[str] = field(default_factory=list)
    default_action: ApprovalAction = "allow"
    rules: list[dict[str, Json]] = field(default_factory=list)

    def __post_init__(self):
        if (
            not isinstance(self.require_approval, list)
            or any(not isinstance(name, str) or not name.strip() for name in self.require_approval)
            or len(set(self.require_approval)) != len(self.require_approval)
            or "inquire" in self.require_approval
        ):
            raise ValueError("Approval selection requires unique non-inquiry tool names")
        if not isinstance(self.default_action, str) or self.default_action not in _VALID_ACTIONS:
            raise ValueError(
                f"default_action must be one of allow, ask, deny; got {self.default_action!r}"
            )
        if not isinstance(self.rules, list):
            raise ValueError("Approval rules must be a list of rule mappings")
        for item in self.rules:
            ApprovalRule.from_json(item)


def register(registry: ExtensionRegistry) -> ExtensionSpec:
    registry.register(
        "builtin",
        "1",
        BuiltinConfig,
        lambda config: builtin(
            require_approval=tuple(config.require_approval),
            default_action=config.default_action,
            rules=tuple(ApprovalRule.from_json(item) for item in config.rules),
        ),
    )
    return ExtensionSpec(id="builtin", version="1")


def builtin(
    *,
    require_approval: tuple[str, ...] = (),
    default_action: ApprovalAction = "allow",
    rules: tuple[ApprovalRule | dict[str, Json], ...] = (),
) -> Extension:
    """Expose external inquiry and enforce declarative tool approval policies."""
    if isinstance(require_approval, str):
        raise ValueError("Approval selection requires a sequence of tool names")
    parsed_rules = tuple(ApprovalRule.from_json(item) for item in rules)
    settings = BuiltinConfig(
        require_approval=list(require_approval),
        default_action=default_action,
        rules=[rule.to_json() for rule in parsed_rules],
    )
    require_approval = tuple(settings.require_approval)
    config: dict[str, Json] = {"require_approval": list(require_approval)}
    if settings.default_action != "allow":
        config["default_action"] = settings.default_action
    if parsed_rules:
        config["rules"] = [rule.to_json() for rule in parsed_rules]
    return Extension(
        id="builtin",
        version="1",
        config=config,
        tools=(inquire(),),
        tool_call=CallContributions(
            interceptors=(
                ToolApproval(
                    require_approval,
                    default_action=settings.default_action,
                    rules=parsed_rules,
                ),
            )
        ),
    )
