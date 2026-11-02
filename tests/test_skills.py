import json
from pathlib import Path

import pytest
from jsonschema import validate

from dura_agent.core.profile import ResourceDocument
from dura_agent.extensions.builtin.tools.skills import (
    FileSystemSkillSource,
    LoadSkillResourceTool,
    LoadSkillTool,
    SkillCatalog,
    SkillDefinition,
    SkillRegistry,
    SkillResource,
)
from dura_agent.profiles import load_agent_catalog, load_agent_profile
from dura_agent.runtime.tools import BoundTool, ToolExecutionError


def _skill(root: Path, name: str, body: str = "Secret skill instructions") -> Path:
    directory = root / ".agents" / "skills" / name
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: A useful {name} skill\n---\n{body}",
        encoding="utf-8",
    )
    return directory


def test_standard_skills_bundle_resources(tmp_path: Path) -> None:
    first = _skill(tmp_path, "first")
    _skill(tmp_path, "second")
    (first / "references").mkdir()
    (first / "references" / "guide.md").write_text("Bundled guide")
    (first / "script.py").write_text("raise RuntimeError('must never run')")
    agents = tmp_path / ".agents" / "agents"
    agents.mkdir()
    (agents / "worker.agent.md").write_text("---\nskills: [first, second]\n---\nWork")

    catalog = load_agent_catalog(tmp_path)
    assert {item.name for item in catalog.skills} == {"first", "second"}
    first_doc = next(item for item in catalog.skills if item.name == "first")
    assert first_doc.relative_path == "skills/first/SKILL.md"
    assert first_doc.resources["references/guide.md"] == "Bundled guide"
    profile = load_agent_profile(tmp_path, "worker")
    assert [item.name for item in profile.skills] == ["first", "second"]


@pytest.mark.parametrize(
    "relative_path",
    ["flat.md", "one/instructions.md", "one/nested/SKILL.md", "one/skill.md", "one/SKILL.md/file"],
)
def test_filesystem_skills_reject_invalid_layouts(tmp_path: Path, relative_path: str) -> None:
    path = tmp_path / ".agents" / "skills" / relative_path
    path.parent.mkdir(parents=True)
    path.write_text("Invalid layout")
    with pytest.raises(ValueError, match="invalid skill layout"):
        FileSystemSkillSource(tmp_path).load()


def test_filesystem_skills_reject_empty_bundle(tmp_path: Path) -> None:
    (tmp_path / ".agents" / "skills" / "empty").mkdir(parents=True)
    with pytest.raises(ValueError, match="invalid skill layout"):
        load_agent_catalog(tmp_path)


def test_filesystem_skills_reject_file_instead_of_directory(tmp_path: Path) -> None:
    (tmp_path / ".agents").mkdir()
    (tmp_path / ".agents" / "skills").write_text("not a directory")
    with pytest.raises(ValueError, match="must be a directory"):
        load_agent_catalog(tmp_path)


async def test_load_skill_is_explicit_and_pinned_at_assembly(tmp_path: Path) -> None:
    directory = _skill(tmp_path, "writer")
    (directory / "template.txt").write_text("Original template")
    catalog = SkillCatalog.from_source(FileSystemSkillSource(tmp_path))
    tool = BoundTool.from_tool(LoadSkillTool(catalog))
    resource_tool = BoundTool.from_tool(LoadSkillResourceTool(catalog))
    assert "A useful writer skill" in tool.definition.description
    assert tool.definition.input_schema["properties"]["name"]["enum"] == ["writer"]
    assert resource_tool.definition.input_schema["properties"]["name"]["enum"] == ["writer"]
    assert "Secret skill instructions" not in tool.definition.description
    assert "Original template" not in tool.definition.description
    original = await tool.invoke({"name": "writer"})
    assert isinstance(original, dict)
    assert set(original) == {"name", "version", "content", "resources"}
    assert original["resources"] == ["template.txt"]
    assert "Original template" not in str(original)
    resource = await resource_tool.invoke({"name": "writer", "path": "template.txt"})
    assert resource == {
        "name": "writer",
        "version": catalog.get("writer").version,
        "path": "template.txt",
        "content": "Original template",
    }
    (directory / "SKILL.md").write_text("Changed body")
    (directory / "template.txt").write_text("Changed template")
    assert await tool.invoke({"name": "writer"}) == original
    assert await resource_tool.invoke({"name": "writer", "path": "template.txt"}) == resource
    restored = SkillCatalog.from_snapshots(json.loads(json.dumps(catalog.snapshots())))
    assert await BoundTool.from_tool(LoadSkillTool(restored)).invoke({"name": "writer"}) == original
    assert (
        await BoundTool.from_tool(LoadSkillResourceTool(restored)).invoke(
            {"name": "writer", "path": "template.txt"}
        )
        == resource
    )
    assert SkillCatalog.from_source(FileSystemSkillSource(tmp_path)).get("writer").version != (
        catalog.get("writer").version
    )


def test_version_digest_binds_resources_and_is_canonical() -> None:
    one = SkillDefinition(
        name="one", content="body", resources=(SkillResource(path="a.txt", content="a"),)
    )
    two = SkillDefinition(
        name="one", content="body", resources=(SkillResource(path="a.txt", content="b"),)
    )
    assert one.version != two.version
    assert one.version == SkillDefinition.model_validate(one.model_dump()).version
    with pytest.raises(ValueError, match="version"):
        SkillDefinition(name="one", content="tampered", version=one.version)
    resources = (SkillResource(path="a.txt", content="a"), SkillResource(path="b.txt", content="b"))
    assert SkillDefinition(name="one", content="body", resources=resources).version == (
        SkillDefinition(name="one", content="body", resources=tuple(reversed(resources))).version
    )


def test_tool_result_is_distinct_from_restorable_skill_snapshot() -> None:
    skill = SkillDefinition(
        name="one",
        description="Discovery description",
        content="Instructions",
        resources=(SkillResource(path="guide.txt", content="Guide"),),
    )
    result = skill.to_tool_result()
    assert result == {
        "name": "one",
        "version": skill.version,
        "content": "Instructions",
        "resources": ["guide.txt"],
    }
    snapshots = SkillCatalog([skill]).snapshots()
    assert snapshots[0]["description"] == "Discovery description"
    assert snapshots[0]["resources"] == [{"path": "guide.txt", "content": "Guide"}]
    restored = SkillCatalog.from_snapshots(json.loads(json.dumps(snapshots)))
    assert restored.get("one") == skill
    assert restored.get("one").to_tool_result() == result
    with pytest.raises(ValueError):
        SkillCatalog.from_snapshots([result])


@pytest.mark.parametrize("path", ["../escape", "/absolute", "a/../escape", r"a\..\escape", "./x"])
def test_resource_snapshot_rejects_traversal(path: str) -> None:
    with pytest.raises(ValueError, match="relative path"):
        SkillResource(path=path, content="no")


@pytest.mark.parametrize("directory_link", [False, True])
def test_discovery_rejects_symlink_escapes(tmp_path: Path, directory_link: bool) -> None:
    directory = _skill(tmp_path, "one")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    target = outside if directory_link else outside / "secret.txt"
    (directory / "escape").symlink_to(target, target_is_directory=directory_link)
    with pytest.raises(ValueError, match="escapes"):
        FileSystemSkillSource(tmp_path).load()


def test_discovery_rejects_agents_root_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / ".agents").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        FileSystemSkillSource(root).load()


async def test_load_skill_validates_arguments() -> None:
    tool = BoundTool.from_tool(
        LoadSkillTool(SkillCatalog([SkillDefinition(name="one", content="body")]))
    )
    for arguments in ({}, {"name": 1}, {"name": "missing"}, {"name": "one", "execute": True}):
        with pytest.raises(ToolExecutionError):
            await tool.invoke(arguments)  # type: ignore[arg-type]


async def test_resource_tool_returns_only_selected_resource_and_never_executes_scripts() -> None:
    skill = SkillDefinition(
        name="one",
        content="Skill instructions",
        resources=(
            SkillResource(path="references/guide.md", content="Selected guide"),
            SkillResource(path="script.py", content="raise RuntimeError('must never run')"),
            SkillResource(path="empty.txt", content=""),
        ),
    )
    catalog = SkillCatalog([skill])
    tool = BoundTool.from_tool(LoadSkillResourceTool(catalog))
    for resource in skill.resources:
        arguments = {"name": "one", "path": resource.path}
        validate(arguments, tool.definition.input_schema)
        assert await tool.invoke(arguments) == {
            "name": "one",
            "version": skill.version,
            "path": resource.path,
            "content": resource.content,
        }
    assert "Selected guide" not in str(tool.definition.model_dump())
    assert "Skill instructions" not in str(tool.definition.model_dump())
    assert (await BoundTool.from_tool(LoadSkillTool(catalog)).invoke({"name": "one"})) == {
        "name": "one",
        "version": skill.version,
        "content": "Skill instructions",
        "resources": ["references/guide.md", "script.py", "empty.txt"],
    }


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"name": "one"},
        {"path": "guide.txt"},
        {"name": 1, "path": "guide.txt"},
        {"name": "one", "path": 1},
        {"name": "one", "path": ""},
        {"name": "missing", "path": "guide.txt"},
        {"name": "one", "path": "missing"},
        {"name": "one", "path": "SKILL.md"},
        {"name": "one", "path": "guide.txt", "execute": True},
        {"name": "one", "path": "../two/guide.txt"},
        {"name": "one", "path": "/guide.txt"},
        {"name": "one", "path": "./guide.txt"},
        {"name": "one", "path": "nested/../guide.txt"},
        {"name": "one", "path": r"nested\guide.txt"},
    ],
)
async def test_resource_tool_rejects_invalid_requests(arguments) -> None:
    tool = BoundTool.from_tool(
        LoadSkillResourceTool(
            SkillCatalog(
                [
                    SkillDefinition(
                        name="one",
                        content="body",
                        resources=(SkillResource(path="guide.txt", content="guide"),),
                    )
                ]
            )
        )
    )
    with pytest.raises(ToolExecutionError):
        await tool.invoke(arguments)


async def test_resource_tool_does_not_search_other_skills() -> None:
    catalog = SkillCatalog(
        [
            SkillDefinition(name="empty", content="No resources"),
            SkillDefinition(
                name="other",
                content="Other skill",
                resources=(SkillResource(path="guide.txt", content="Other guide"),),
            ),
        ]
    )
    assert catalog.get("empty").to_tool_result()["resources"] == []
    with pytest.raises(ToolExecutionError, match="skill resource not found"):
        await BoundTool.from_tool(LoadSkillResourceTool(catalog)).invoke(
            {"name": "empty", "path": "guide.txt"}
        )


def test_resource_tool_binding_changes_with_skill_content() -> None:
    original = SkillCatalog(
        [
            SkillDefinition(
                name="one",
                content="body",
                resources=(SkillResource(path="guide.txt", content="original"),),
            )
        ]
    )
    changed = SkillCatalog(
        [
            SkillDefinition(
                name="one",
                content="body",
                resources=(SkillResource(path="guide.txt", content="changed"),),
            )
        ]
    )
    assert (
        BoundTool.from_tool(LoadSkillResourceTool(original)).definition.binding
        != BoundTool.from_tool(LoadSkillResourceTool(changed)).definition.binding
    )


def test_registry_requires_unambiguous_pins() -> None:
    one = SkillDefinition(name="one", content="first")
    two = SkillDefinition(name="one", content="second")
    registry = SkillRegistry([one, two])
    with pytest.raises(ValueError, match="ambiguous"):
        registry.resolve("one")
    assert registry.resolve("one", one.version) == one
    assert registry.catalog([("one", one.version)]).get("one") == one
    with pytest.raises(ValueError, match="already registered"):
        registry.register(one)
    with pytest.raises(LookupError):
        registry.resolve("missing")
    with pytest.raises(ValueError, match="duplicate skill"):
        SkillCatalog([one, two])


def test_resource_documents_are_copied_and_skill_metadata_is_validated() -> None:
    document = ResourceDocument(
        name="one", relative_path="skills/one.md", content="body", resources={"guide.txt": "old"}
    )
    catalog = SkillCatalog.from_resources([document])
    document.resources["guide.txt"] = "new"
    assert catalog.get("one").resources == (SkillResource(path="guide.txt", content="old"),)
    with pytest.raises(ValueError, match="name must match"):
        SkillCatalog.from_resources(
            [
                ResourceDocument(
                    name="one", relative_path="skills/one.md", content="---\nname: two\n---\nbody"
                )
            ]
        )
