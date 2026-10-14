from pathlib import Path

import pytest
from pydantic import ValidationError

from dura_agent.core.profile import AgentProfile, ExtensionSpec, ResourceDocument
from dura_agent.profiles import load_agent_catalog, load_agent_profile, resolve_agent_profile


@pytest.mark.parametrize(
    "contributions, message",
    [
        ({"builtin_tools": ("echo", "echo")}, "duplicate names"),
        ({"extensions": (ExtensionSpec(id="logging", version="1"),) * 2}, "duplicate extensions"),
        ({"skills": (ResourceDocument(name="writer", content="Write"),) * 2}, "duplicate skill"),
        ({"commands": (ResourceDocument(name="run", content="Run"),) * 2}, "duplicate command"),
    ],
)
def test_profile_model_validates_programmatic_contributions(contributions, message):
    with pytest.raises(ValidationError, match=message):
        AgentProfile(name="worker", system_prompt="Work", **contributions)


def test_load_agent_catalog_reads_agents_skills_and_commands(tmp_path: Path) -> None:
    root = tmp_path
    agents_dir = root / ".agents"
    skills_dir = agents_dir / "skills"
    commands_dir = agents_dir / "commands"
    definitions_dir = agents_dir / "agents"

    skills_dir.mkdir(parents=True)
    commands_dir.mkdir(parents=True)
    definitions_dir.mkdir(parents=True)

    (skills_dir / "web-search").mkdir()
    (skills_dir / "web-search" / "SKILL.md").write_text("Use web search skill")
    (commands_dir / "summarize.txt").write_text("/summarize command")
    (definitions_dir / "assistant.agent.md").write_text("# Assistant\nDo work.")
    (definitions_dir / "ignore.md").write_text("not an agent definition")

    catalog = load_agent_catalog(root)

    assert [item.name for item in catalog.skills] == ["web-search"]
    assert [item.relative_path for item in catalog.skills] == ["skills/web-search/SKILL.md"]
    assert [item.name for item in catalog.commands] == ["summarize"]
    assert [item.relative_path for item in catalog.commands] == ["commands/summarize.txt"]
    assert [item.name for item in catalog.agents] == ["assistant"]
    assert [item.relative_path for item in catalog.agents] == ["agents/assistant.agent.md"]


def test_load_agent_catalog_returns_empty_when_agents_folder_missing(tmp_path: Path) -> None:
    catalog = load_agent_catalog(tmp_path)
    assert catalog.skills == ()
    assert catalog.commands == ()
    assert catalog.agents == ()


def test_resolve_agent_profile_parses_frontmatter_and_links_resources(
    tmp_path: Path,
) -> None:
    agents_dir = tmp_path / ".agents"
    (agents_dir / "skills").mkdir(parents=True)
    (agents_dir / "commands").mkdir(parents=True)
    (agents_dir / "agents").mkdir(parents=True)

    (agents_dir / "skills" / "web-search").mkdir()
    (agents_dir / "skills" / "web-search" / "SKILL.md").write_text("Use web search skill")
    (agents_dir / "commands" / "summarize.md").write_text("summarize command")
    (agents_dir / "agents" / "researcher.agent.md").write_text(
        "---\n"
        "description: Research agent\n"
        "max_operations_per_run: 7\n"
        "builtin_tools: [echo]\n"
        "extensions:\n"
        "  - {id: tool_call_budget, version: '1', config: {limit: 3}}\n"
        "  - {id: hitl, version: '1', config: {approval: {denied_tools: [shell]}}}\n"
        "skills: [web-search]\n"
        "commands: [summarize]\n"
        "metadata: {team: core}\n"
        "---\n"
        "# System Prompt\n"
        "Be precise.\n"
    )

    profile = load_agent_profile(tmp_path, "researcher")

    assert profile.name == "researcher"
    assert profile.description == "Research agent"
    assert profile.max_operations_per_run == 7
    assert profile.builtin_tools == ("echo",)
    assert [item.id for item in profile.extensions] == ["tool_call_budget", "hitl"]
    assert profile.extensions[0].config == {"limit": 3}
    assert profile.metadata == {"team": "core"}
    assert profile.system_prompt.startswith("# System Prompt")
    assert [item.name for item in profile.skills] == ["web-search"]
    assert [item.name for item in profile.commands] == ["summarize"]


def test_resolve_agent_profile_rejects_missing_referenced_skill(tmp_path: Path) -> None:
    agents_dir = tmp_path / ".agents"
    (agents_dir / "agents").mkdir(parents=True)
    (agents_dir / "agents" / "assistant.agent.md").write_text(
        "---\nskills: [missing]\n---\n# Assistant\n"
    )
    catalog = load_agent_catalog(tmp_path)

    with pytest.raises(LookupError):
        resolve_agent_profile(catalog, name="assistant")


def test_load_agent_profile_rejects_unclosed_frontmatter(tmp_path: Path) -> None:
    agents_dir = tmp_path / ".agents" / "agents"
    agents_dir.mkdir(parents=True)
    (agents_dir / "assistant.agent.md").write_text("---\ndescription: broken\n# Assistant\n")

    with pytest.raises(ValueError, match="closing delimiter"):
        load_agent_profile(tmp_path, "assistant")


def test_load_agent_profile_rejects_boolean_numeric_config(
    tmp_path: Path,
) -> None:
    agents_dir = tmp_path / ".agents" / "agents"
    agents_dir.mkdir(parents=True)
    (agents_dir / "assistant.agent.md").write_text(
        "---\nmax_operations_per_run: true\n---\n# Assistant\n"
    )

    with pytest.raises(ValueError, match="valid integer"):
        load_agent_profile(tmp_path, "assistant")


def test_load_agent_catalog_rejects_duplicate_resource_names(
    tmp_path: Path,
) -> None:
    commands = tmp_path / ".agents" / "commands"
    (commands / "one").mkdir(parents=True)
    (commands / "two").mkdir(parents=True)
    (commands / "one" / "search.md").write_text("one")
    (commands / "two" / "search.txt").write_text("two")

    with pytest.raises(ValueError, match="duplicate commands resource name"):
        load_agent_catalog(tmp_path)


@pytest.mark.parametrize(
    "field",
    ["interceptors", "deny_tools", "max_tool_calls_per_run", "team", "unknown"],
)
def test_agent_frontmatter_rejects_removed_and_unknown_fields(tmp_path: Path, field: str) -> None:
    agents = tmp_path / ".agents" / "agents"
    agents.mkdir(parents=True)
    (agents / "worker.agent.md").write_text(f"---\n{field}: []\n---\nWork")
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        load_agent_profile(tmp_path, "worker")


@pytest.mark.parametrize("metadata", ["[one, two]", "true", "one"])
def test_agent_frontmatter_requires_explicit_metadata_mapping(
    tmp_path: Path, metadata: str
) -> None:
    agents = tmp_path / ".agents" / "agents"
    agents.mkdir(parents=True)
    (agents / "worker.agent.md").write_text(f"---\nmetadata: {metadata}\n---\nWork")
    with pytest.raises(ValueError, match="valid dictionary"):
        load_agent_profile(tmp_path, "worker")
