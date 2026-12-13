"""Builtin skills extension initialization and configuration contracts."""

from dataclasses import asdict

import pytest

from duraagent.harness.domain import ModelCallRequestEvent, Session, SessionCreatedEvent
from duraagent.harness.extensions.api import ExtensionRegistry, ExtensionSpec, typed_value
from duraagent.harness.extensions.builtin.skills import SkillsConfig, register, skills
from duraagent.harness.runtime import SessionBindingError
from tests._support.skill_documents import invoke, write_skill
from tests._support.spec import spec

# Spec-declared root count limit (docs/ubiquitous-language.md).
MAX_ROOTS = 16


@spec(
    given="a relative skills root",
    when="registering and resolving builtin.skills",
    then="config is canonicalized and snapshot pinning is opt-in",
)
def test_config_is_typed_canonical_and_snapshot_is_not_saved(tmp_path, monkeypatch):
    write_skill(tmp_path / "collection")
    monkeypatch.chdir(tmp_path)
    registry = ExtensionRegistry()
    register(registry)
    spec = registry.configure(
        ExtensionSpec(id="builtin.skills", version="1", config={"roots": ["collection/."]})
    )
    assert spec.config == {
        "roots": [str(tmp_path / "collection")],
        "selected": None,
        "pin_snapshot": False,
    }
    configured = typed_value(SkillsConfig, spec.config)
    assert asdict(configured) == spec.config
    first = registry.resolve(spec)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    second = registry.resolve(spec)
    assert isinstance(first.tools, tuple) and isinstance(second.tools, tuple)
    assert first.config == second.config and first.tools[0].definition == second.tools[0].definition
    assert first.tools[0].definition.binding == {}
    assert "Original instructions" not in str(first.tools[0].definition)
    pinned = registry.resolve(
        registry.configure(
            ExtensionSpec(
                id="builtin.skills",
                version="1",
                config={"roots": [str(tmp_path / "collection")], "pin_snapshot": True},
            )
        )
    )
    assert isinstance(pinned.tools, tuple)
    assert set(pinned.tools[0].definition.binding) == {"catalog_sha256"}


@spec(
    given="invalid SkillsConfig types",
    when="validating with typed_value",
    then="raise ValueError",
)
@pytest.mark.parametrize(
    "values",
    [
        {"roots": None},
        {"roots": "somewhere"},
        {"roots": [False]},
        {"roots": [""]},
        {"selected": False},
        {"selected": "sample"},
        {"selected": [1]},
        {"selected": ["bad_name"]},
        {"pin_snapshot": "yes"},
        {"extra": True},
    ],
)
def test_reject_invalid_configuration_types(values):
    with pytest.raises(ValueError):
        typed_value(SkillsConfig, values)


@spec(
    given="skill text, binary, and scripts",
    when="loaded",
    then="read UTF-8 and reject binary",
)
async def test_activation_resources_optional_data_binary_and_scripts_are_read_only(tmp_path):
    skill = write_skill(
        tmp_path,
        header="license: Local\ncompatibility: Python\nmetadata: {revision: '1'}\n"
        "allowed-tools: shell write_file\n",
    )
    (skill / "scripts").mkdir()
    (skill / "scripts" / "work.py").write_text("raise AssertionError('must not execute')\n")
    (skill / "image.bin").write_bytes(b"\x00\xffbinary")
    (skill / "empty.txt").write_text("")
    extension = skills(SkillsConfig(roots=[str(tmp_path)]))
    result = await invoke(extension, "load_skill", name="sample")
    assert result["instructions"] == "Original instructions.\n"
    assert result["allowed-tools"] == "shell write_file"
    assert result["metadata"] == {"revision": "1"} and result["license"] == "Local"
    assert result["resources"] == [
        {"path": "empty.txt", "bytes": 0, "format": "utf-8"},
        {"path": "image.bin", "bytes": 8, "format": "binary"},
        {"path": "scripts/work.py", "bytes": 41, "format": "utf-8"},
    ]
    assert (await invoke(extension, "read_skill_resource", name="sample", path="scripts/work.py"))[
        "text"
    ] == "raise AssertionError('must not execute')\n"
    assert (await invoke(extension, "read_skill_resource", name="sample", path="empty.txt"))[
        "text"
    ] == ""
    with pytest.raises(ValueError, match="Unsupported"):
        await invoke(extension, "read_skill_resource", name="sample", path="image.bin")
    assert isinstance(extension.tools, tuple)
    assert {tool.definition.name for tool in extension.tools} == {
        "load_skill",
        "read_skill_resource",
    }


@spec(
    given="missing or unselected skills",
    when="invoked or configured",
    then="raise ValueError",
)
async def test_unknown_and_unselected_names_and_missing_resources_are_explicit(tmp_path):
    write_skill(tmp_path, "first")
    write_skill(tmp_path, "second")
    extension = skills(SkillsConfig(roots=[str(tmp_path)], selected=["first"]))
    for name in ("missing", "second"):
        with pytest.raises(ValueError, match="not selected"):
            await invoke(extension, "load_skill", name=name)
    with pytest.raises(ValueError, match="not a file"):
        await invoke(extension, "read_skill_resource", name="first", path="missing.txt")
    with pytest.raises(ValueError, match="not available"):
        SkillsConfig(roots=[str(tmp_path)], selected=["missing"])
    with pytest.raises(ValueError, match="Duplicate selected"):
        SkillsConfig(roots=[str(tmp_path)], selected=["first", "\uff46\uff49\uff52\uff53\uff54"])
    empty = skills(SkillsConfig(roots=[str(tmp_path)], selected=[]))
    assert isinstance(empty.tools, tuple)
    assert "Catalog (JSON):" not in empty.tools[0].definition.description
    assert len(empty.model_context) == 1


@spec(
    given="a pinned skill modified on disk",
    when="loaded",
    then="raise SessionBindingError",
)
@pytest.mark.parametrize(
    "fault", ["body", "resource", "add", "remove", "replace", "directory", "mode"]
)
async def test_bound_version_detects_bytes_entries_provenance_and_permission_changes(
    tmp_path, fault
):
    skill = write_skill(tmp_path)
    resource = skill / "note.txt"
    resource.write_text("old")
    extension = skills(SkillsConfig(roots=[str(tmp_path)], pin_snapshot=True))
    if fault == "body":
        (skill / "SKILL.md").write_text((skill / "SKILL.md").read_text() + "New instructions")
    elif fault == "resource":
        resource.write_text("new")
    elif fault == "add":
        (skill / "new.txt").write_text("new")
    elif fault == "remove":
        resource.unlink()
    elif fault == "replace":
        (skill / "replacement").write_bytes(resource.read_bytes())
        (skill / "replacement").replace(resource)
    elif fault == "mode":
        resource.chmod(0o600 if resource.stat().st_mode & 0o077 else 0o644)
    else:
        (skill / "empty-directory").mkdir()
    with pytest.raises(SessionBindingError):
        await invoke(extension, "load_skill", name="sample")
    newer = skills(SkillsConfig(roots=[str(tmp_path)], pin_snapshot=True))
    assert isinstance(newer.tools, tuple) and isinstance(extension.tools, tuple)
    assert newer.tools[0].definition.binding != extension.tools[0].definition.binding


@spec(
    given="unpinned skills",
    when="edited or symlinked",
    then="reflect edits and reject symlinks",
)
async def test_unpinned_skills_allow_valid_updates_and_reject_unsafe_sources(tmp_path):
    from duraagent.harness.runtime import ModelContext

    extension = skills(SkillsConfig(roots=[str(tmp_path)]))
    projector = extension.model_context[0]
    assert isinstance(extension.tools, tuple)
    base_input = ModelContext(
        system_prompt="Base",
        tools=tuple(tool.definition for tool in extension.tools),
    )
    session = Session((SessionCreatedEvent(session_id="s"),))
    request = ModelCallRequestEvent(session_id="s")
    assert projector(session, request, base_input).system_prompt == "Base"

    skill = write_skill(tmp_path)
    resource = skill / "note.txt"
    resource.write_text("old")
    projected = projector(session, request, base_input)
    assert '"name": "sample"' in projected.system_prompt

    (skill / "SKILL.md").write_text(
        "---\nname: sample\ndescription: Edited description\n---\nUpdated.\n"
    )
    resource.write_text("updated")
    projected_after_edit = projector(session, request, base_input)
    assert '"description": "Edited description"' in projected_after_edit.system_prompt

    loaded = await invoke(extension, "load_skill", name="sample")
    assert loaded["instructions"].endswith("Updated.\n")
    assert (await invoke(extension, "read_skill_resource", name="sample", path="note.txt"))[
        "text"
    ] == "updated"

    resource.unlink()
    resource.symlink_to(tmp_path / "outside")
    with pytest.raises(SessionBindingError):
        projector(session, request, base_input)
    with pytest.raises(SessionBindingError):
        await invoke(extension, "read_skill_resource", name="sample", path="note.txt")


@spec(
    given="16 roots vs 17 roots",
    when="constructing SkillsConfig",
    then="16 succeeds and 17 raises ValueError",
)
def test_actual_root_count_limit(tmp_path):
    roots = [tmp_path / f"root-{index}" for index in range(MAX_ROOTS + 1)]
    for root in roots:
        root.mkdir()
    SkillsConfig(roots=[str(root) for root in roots[:-1]])
    with pytest.raises(ValueError):
        SkillsConfig(roots=[str(root) for root in roots])


@spec(
    given="duplicate skill root paths",
    when="constructing SkillsConfig",
    then="raise ValueError",
)
def test_duplicate_roots_are_rejected(tmp_path):
    root = tmp_path / "root"
    write_skill(root, "sample")
    with pytest.raises(ValueError, match="Duplicate skill collection"):
        SkillsConfig(roots=[str(root), str(root / ".")])
