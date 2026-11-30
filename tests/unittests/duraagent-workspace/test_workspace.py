"""Workspace configuration checks, separate from installed-product acceptance."""

import tomllib

import pytest

from tests._support.paths import ROOT


@pytest.mark.requirement("ARC-004")
@pytest.mark.diagram("architecture/packages.component:dependencies")
def test_workspace_is_virtual_and_resolves_independent_distribution_members():
    """Check that each uv workspace member declares its own package metadata."""
    manifest = tomllib.loads((ROOT / "pyproject.toml").read_text())
    settings = manifest["tool"]["uv"]
    assert settings["package"] is False
    workspace = settings["workspace"]
    paths = {path for pattern in workspace["members"] for path in ROOT.glob(pattern)}
    excluded = {path for pattern in workspace.get("exclude", []) for path in ROOT.glob(pattern)}
    members = {}
    for path in paths - excluded:
        metadata = tomllib.loads((path / "pyproject.toml").read_text())
        name = metadata["project"]["name"]
        assert name == path.name and name not in members
        assert metadata["project"]["version"]
        assert metadata["build-system"]["build-backend"]
        assert settings["sources"][name]["workspace"] is True
        members[name] = path
    assert set(members) == {
        "duraagent-harness",
        "duraagent-services",
        "duraagent-services-protocol",
        "duraagent-clients-cli",
        "duraagent-clients-web",
        "duraagent-harness-extensions-builtin",
        "duraagent-harness-extensions-github-copilot",
        "duraagent-harness-extensions-mcp",
        "duraagent-harness-extensions-providers",
        "duraagent-harness-extensions-workspace",
    }
