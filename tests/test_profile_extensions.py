from pathlib import Path
from typing import ClassVar

import pytest
from pydantic import BaseModel, Field, JsonValue

from dura_agent.core.execution import Continue, InterceptionPhase, InterceptorContext
from dura_agent.core.profile import AgentProfile, ExtensionSpec
from dura_agent.extensions.builtin import default_extension_registry
from dura_agent.extensions.builtin.hitl import ApprovalConfig, HitlConfig, hitl_extension
from dura_agent.extensions.builtin.tool_budget import ToolCallBudgetConfig, tool_budget_extension
from dura_agent.extensions.contracts import CallContributions, Extension
from dura_agent.extensions.registry import ExtensionRegistry
from dura_agent.profiles import load_agent_profile
from dura_agent.profiles.frontmatter import parse_frontmatter


class BudgetConfig(BaseModel):
    budget: int = Field(gt=0)


class CustomInterceptor:
    phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

    id = "custom"
    version = "1"

    def __init__(self, config: BudgetConfig) -> None:
        self.config = config

    @property
    def binding(self) -> dict[str, JsonValue]:
        return {"budget": self.config.budget}

    async def intercept(self, context: InterceptorContext) -> Continue:
        return Continue()


def custom_extension(config: BudgetConfig) -> Extension:
    return Extension(
        id="custom",
        version="1",
        tool_call=CallContributions(interceptors=(CustomInterceptor(config),)),
    )


def test_profile_loads_typed_extension_declarations(tmp_path: Path) -> None:
    agents = tmp_path / ".agents" / "agents"
    agents.mkdir(parents=True)
    (agents / "worker.agent.md").write_text(
        "---\n"
        "description: Worker\n"
        "extensions:\n"
        "  - id: custom\n"
        "    version: '1'\n"
        "    config:\n"
        "      budget: 3\n"
        "      nested: {enabled: true, labels: [a, b]}\n"
        "skills: []\n"
        "metadata: {metadata_value: {nested: [one, 2, null]}}\n"
        "---\nWork\n"
    )
    profile = load_agent_profile(tmp_path, "worker")
    assert profile.extensions == (
        ExtensionSpec(
            id="custom",
            version="1",
            config={"budget": 3, "nested": {"enabled": True, "labels": ["a", "b"]}},
        ),
    )
    assert "extensions" not in profile.metadata
    assert profile.metadata == {"metadata_value": {"nested": ["one", 2, None]}}
    assert AgentProfile.model_validate_json(profile.model_dump_json()) == profile


def test_registry_resolves_only_registered_typed_factories() -> None:
    registry = ExtensionRegistry()
    registry.register("custom", "1", BudgetConfig, custom_extension)
    result = registry.resolve(ExtensionSpec(id="custom", version="1", config={"budget": 2}))
    assert isinstance(result, Extension)
    interceptor = result.tool_call.interceptors[0]
    assert isinstance(interceptor, CustomInterceptor)
    assert interceptor.config.budget == 2
    binding = interceptor.binding
    assert binding == {"budget": 2}
    binding["budget"] = 99
    assert interceptor.binding == {"budget": 2}
    for config in ({"budget": True}, {"budget": "2"}, {"budget": 0}, {"budget": 2, "other": 1}):
        with pytest.raises(ValueError):
            registry.resolve(ExtensionSpec(id="custom", version="1", config=config))
    for identifier, version in (("os.system", "1"), ("custom", "2")):
        with pytest.raises(LookupError, match="unregistered"):
            registry.resolve(ExtensionSpec(id=identifier, version=version))
    with pytest.raises(ValueError, match="already registered"):
        registry.register("custom", "1", BudgetConfig, custom_extension)


@pytest.mark.parametrize(
    "header",
    [
        "description: one\ndescription: two",
        "extensions:\n  - id: custom\n    version: '1'\n    config: {budget: 1, budget: 2}",
    ],
)
def test_yaml_rejects_duplicate_keys_at_all_depths(header: str) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        parse_frontmatter(f"---\n{header}\n---\nbody")


@pytest.mark.parametrize(
    "header",
    [
        "!!python/object/apply:os.system ['echo unsafe']",
        "[not, a, mapping]",
        "1: non-string-key",
        "created: 2026-01-01",
        "recursive: &x [*x]",
    ],
)
def test_yaml_rejects_unsafe_or_non_json_values(header: str) -> None:
    with pytest.raises(ValueError):
        parse_frontmatter(f"---\n{header}\n---\nbody")


@pytest.mark.parametrize("field", ["skills", "commands", "builtin_tools"])
def test_resource_reference_lists_require_strings(tmp_path: Path, field: str) -> None:
    agents = tmp_path / ".agents" / "agents"
    agents.mkdir(parents=True)
    (agents / "worker.agent.md").write_text(f"---\n{field}: [1, true]\n---\nbody")
    with pytest.raises(ValueError, match="valid string"):
        load_agent_profile(tmp_path, "worker")


def test_yaml_preserves_quoted_colons_multiline_strings_and_crlf() -> None:
    values, body = parse_frontmatter(
        '---\r\ndescription: "quoted: value"\r\ninstructions: |\r\n  one\r\n  two\r\n---\r\nbody'
    )
    assert values == {"description": "quoted: value", "instructions": "one\ntwo\n"}
    assert body == "body"


@pytest.mark.parametrize("field", ["interceptors", "deny_tools", "max_tool_calls_per_run"])
def test_profile_rejects_removed_fields(field: str) -> None:
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        AgentProfile.model_validate(
            {"name": "one", "relative_path": "one.agent.md", "system_prompt": "body", field: None}
        )


def test_default_factories_validate_json_config_without_imports() -> None:
    registry = default_extension_registry()
    permissions = registry.resolve(
        ExtensionSpec(
            id="hitl",
            version="1",
            config={
                "approval": {
                    "denied_tools": ["shell"],
                    "approval_tools": ["send"],
                    "allowed_actors": ["bob"],
                }
            },
        )
    )
    assert permissions.id == "hitl"
    assert permissions.tool_call.interceptors[0].id == "hitl.approval"
    assert permissions.tool_call.interceptors[0].binding == {
        "denied_tools": ["shell"],
        "approval_tools": ["send"],
        "allowed_actors": ["bob"],
    }
    hitl = registry.resolve(
        ExtensionSpec(
            id="hitl",
            version="1",
            config={
                "input": {
                    "allowed_actors": ["bob"],
                }
            },
        )
    )
    assert hitl.id == "hitl"
    assert hitl.tool_call.interceptors == ()
    assert hitl.tools[0].definition.name == "ask_user"
    assert hitl.tools[0].definition.binding == {
        "allowed_actors": ["bob"],
        "timeout_seconds": None,
    }
    with pytest.raises(ValueError):
        registry.resolve(
            ExtensionSpec(id="hitl", version="1", config={"approval": {"denied_tools": [1]}})
        )
    with pytest.raises(ValueError, match="allowed actors"):
        registry.resolve(
            ExtensionSpec(id="hitl", version="1", config={"approval": {"approval_tools": ["send"]}})
        )


@pytest.mark.parametrize("limit", [0, 3])
def test_tool_call_budget_factory(limit: int) -> None:
    extension = default_extension_registry().resolve(
        ExtensionSpec(id="tool_call_budget", version="1", config={"limit": limit})
    )
    assert extension.id == "tool_call_budget"
    assert extension.tool_call.interceptors[0].id == "tool_call_budget"
    assert extension.tool_call.interceptors[0].binding == {"limit": limit}


def test_builtin_policy_packages_own_their_factories() -> None:
    registry = default_extension_registry()
    approval = ApprovalConfig(
        denied_tools=["delete"], approval_tools=["deploy"], allowed_actors=["operator"]
    )
    budget = ToolCallBudgetConfig(limit=2)
    for config, extension in (
        (HitlConfig(approval=approval), hitl_extension(HitlConfig(approval=approval))),
        (budget, tool_budget_extension(budget)),
    ):
        registered = registry.resolve(
            ExtensionSpec(
                id=extension.id, version=extension.version, config=config.model_dump(mode="json")
            )
        )
        assert registered.config == config.model_dump(mode="json")
        assert registered.tool_call == extension.tool_call
        assert len(extension.tool_call.interceptors) == 1
        assert extension.tool_call.interceptors[0].id in ("hitl.approval", "tool_call_budget")
        assert extension.tools == ()
    with pytest.raises(ValueError, match="allowed actors"):
        hitl_extension(HitlConfig(approval=ApprovalConfig(approval_tools=["deploy"])))


@pytest.mark.parametrize("config", [{}, {"limit": -1}, {"limit": True}, {"limit": "3"}])
def test_tool_call_budget_factory_rejects_invalid_config(config: dict[str, JsonValue]) -> None:
    with pytest.raises(ValueError):
        default_extension_registry().resolve(
            ExtensionSpec(id="tool_call_budget", version="1", config=config)
        )


def test_registry_resolves_ordered_extensions_and_rejects_duplicate_ids() -> None:
    registry = default_extension_registry()
    specs = (
        ExtensionSpec(id="hitl", version="1", config={"approval": {}}),
        ExtensionSpec(id="tool_call_budget", version="1", config={"limit": 2}),
    )
    assert [item.id for item in registry.resolve_all(specs)] == [
        "hitl",
        "tool_call_budget",
    ]
    with pytest.raises(ValueError, match="duplicate extension"):
        registry.resolve_all((specs[0], specs[0]))


def test_registry_rejects_mismatched_extension_identity() -> None:
    registry = ExtensionRegistry()
    registry.register(
        "custom",
        "1",
        BudgetConfig,
        lambda config: Extension(
            id="wrong",
            version="1",
            tool_call=CallContributions(interceptors=(CustomInterceptor(config),)),
        ),
    )
    with pytest.raises(ValueError, match="mismatched"):
        registry.resolve(ExtensionSpec(id="custom", version="1", config={"budget": 1}))
