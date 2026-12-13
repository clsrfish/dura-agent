"""Behavioral tests for skill source containment, limits, and safe filesystem reading."""

import os

import pytest

from duraagent.harness.extensions.builtin.skills import SkillsConfig, skills
from tests._support.skill_documents import FULLWIDTH_SAMPLE, invoke, write_skill
from tests._support.spec import spec

# Spec-declared discovery/verification limits (docs/ubiquitous-language.md).
MAX_SKILLS = 128
MAX_ENTRIES = 4096
MAX_DEPTH = 8
MAX_FILE_BYTES = 1024 * 1024


@spec(
    given="traversal or non-canonical resource paths",
    when="calling read_skill_resource",
    then="it raises ValueError",
)
@pytest.mark.parametrize(
    "path",
    [
        "/SKILL.md",
        "../SKILL.md",
        "a/../../x",
        "a//b",
        "./SKILL.md",
        "a\\b",
        "a/\0",
        "a/",
        "",
        "a/" * 8 + "b",
    ],
)
async def test_reject_traversal_and_noncanonical_resource_paths(tmp_path, path):
    write_skill(tmp_path)
    extension = skills(SkillsConfig(roots=[str(tmp_path)]))
    with pytest.raises(ValueError, match="relative path"):
        await invoke(extension, "read_skill_resource", name="sample", path=path)


@spec(
    given="missing, non-UTF-8, FIFO, or symlinked skill sources",
    when="constructing SkillsConfig",
    then="it fails explicitly with ValueError",
)
@pytest.mark.parametrize(
    "fault",
    [
        "root",
        "document",
        "directory",
        "utf8",
        "fifo",
        "symlink",
        "internal-symlink",
        "root-symlink",
    ],
)
def test_missing_unsafe_and_invalid_sources_are_not_silently_skipped(tmp_path, fault):
    root = tmp_path / "root"
    skill = write_skill(root)
    if fault == "root":
        root = tmp_path / "missing"
    elif fault == "document":
        (skill / "SKILL.md").unlink()
    elif fault == "directory":
        (root / "not-a-skill").write_text("no directory")
    elif fault == "utf8":
        (skill / "SKILL.md").write_bytes(b"\xff")
    elif fault == "fifo":
        os.mkfifo(skill / "pipe")
    elif fault in ("symlink", "internal-symlink"):
        (skill / "link").symlink_to(
            tmp_path if fault == "symlink" else skill / "SKILL.md",
            target_is_directory=fault == "symlink",
        )
    else:
        (tmp_path / "alias").symlink_to(root, target_is_directory=True)
        root = tmp_path / "alias"
    with pytest.raises(ValueError):
        SkillsConfig(roots=[str(root)])


@spec(
    given="a concurrent file, hardlink, directory, or ancestor swap during discovery",
    when="constructing SkillsConfig",
    then="reads never escape the configured root and validation fails",
)
@pytest.mark.parametrize("fault", ["file", "file-hardlink", "directory", "ancestor"])
def test_replacement_between_validation_and_open_cannot_read_outside_root(
    tmp_path, monkeypatch, fault
):
    root = tmp_path / "root"
    skill = write_skill(root)
    (skill / "resource").mkdir()
    resource = skill / "resource" / "note"
    resource.write_text("safe")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "note").write_text("must not read")
    original_open, original_read = os.open, os.read
    outside_inode = (outside / "note").stat().st_ino
    replaced = False

    def racing_open(path, flags, *args, **kwargs):
        nonlocal replaced
        trigger = (
            "note" if fault.startswith("file") else ("resource" if fault == "directory" else "root")
        )
        if path == trigger and not replaced:
            replaced = True
            if fault.startswith("file"):
                resource.unlink()
                if fault == "file-hardlink":
                    os.link(outside / "note", resource)
                else:
                    resource.symlink_to(outside / "note")
            elif fault == "directory":
                (skill / "resource").rename(skill / "previous")
                (skill / "resource").symlink_to(outside, target_is_directory=True)
            else:
                root.rename(tmp_path / "previous")
                root.symlink_to(outside, target_is_directory=True)
        return original_open(path, flags, *args, **kwargs)

    def guarded_read(descriptor, length):
        assert os.fstat(descriptor).st_ino != outside_inode, "Read escaped the configured root"
        return original_read(descriptor, length)

    monkeypatch.setattr(os, "open", racing_open)
    monkeypatch.setattr(os, "read", guarded_read)
    with pytest.raises(ValueError):
        SkillsConfig(roots=[str(root)])
    assert replaced


@spec(
    given="a SKILL.md modified mid-read",
    when="constructing SkillsConfig",
    then="the mutation is detected and rejected",
)
def test_change_during_read_is_detected(tmp_path, monkeypatch):
    skill = write_skill(tmp_path)
    target = skill / "SKILL.md"
    original_read = os.read
    changed = False

    def racing_read(descriptor, count):
        nonlocal changed
        data = original_read(descriptor, count)
        if data and not changed:
            changed = True
            target.write_bytes(target.read_bytes() + b"Changed")
        return data

    monkeypatch.setattr(os, "read", racing_read)
    with pytest.raises(ValueError, match="changed"):
        SkillsConfig(roots=[str(tmp_path)])


@spec(
    given="128 skills vs 129 skills under a root",
    when="constructing SkillsConfig",
    then="128 succeeds and 129 raises ValueError",
)
def test_actual_skill_count_limit(tmp_path):
    root = tmp_path / "root-0"
    root.mkdir()
    for index in range(MAX_SKILLS):
        write_skill(root, f"skill-{index}")
    SkillsConfig(roots=[str(root)])
    write_skill(root, "overflow")
    with pytest.raises(ValueError, match="128 skills"):
        SkillsConfig(roots=[str(root)])


@spec(
    given="two roots containing skills whose names collide canonically",
    when="constructing SkillsConfig",
    then="it raises ValueError",
)
def test_canonical_name_collisions_are_rejected(tmp_path):
    root = tmp_path / "root"
    write_skill(root, "sample")
    second = tmp_path / "second"
    write_skill(second, FULLWIDTH_SAMPLE)
    with pytest.raises(ValueError, match="Duplicate canonical"):
        SkillsConfig(roots=[str(root), str(second)])


@spec(
    given="4096 entries vs 4097 entries across a skill root",
    when="constructing SkillsConfig",
    then="4096 succeeds and 4097 raises ValueError",
)
def test_actual_entry_limit(tmp_path):
    skill = write_skill(tmp_path)
    # Count the skill directory and SKILL.md as entries as well.
    for index in range(MAX_ENTRIES - 2):
        (skill / str(index)).touch()
    SkillsConfig(roots=[str(tmp_path)])
    (skill / "overflow").touch()
    with pytest.raises(ValueError, match="4096 entries"):
        SkillsConfig(roots=[str(tmp_path)])


@spec(
    given="a resource at depth 8 vs depth 9 within a skill",
    when="constructing SkillsConfig",
    then="depth 8 succeeds and depth 9 raises ValueError",
)
def test_actual_depth_limit(tmp_path):
    skill = write_skill(tmp_path)
    deepest = skill.joinpath(*(["nested"] * (MAX_DEPTH - 1)))
    deepest.mkdir(parents=True)
    (deepest / "text").write_text("depth eight")
    SkillsConfig(roots=[str(tmp_path)])
    (deepest / "directory").mkdir()
    (deepest / "directory" / "text").write_text("depth nine")
    with pytest.raises(ValueError, match="bounded relative"):
        SkillsConfig(roots=[str(tmp_path)])


@spec(
    given="files at vs over the 1 MiB per-file and 16 MiB total spec byte limits",
    when="constructing SkillsConfig",
    then="exact limits succeed and exceeding either raises ValueError",
)
def test_actual_single_file_and_total_byte_limits(tmp_path):
    skill = write_skill(tmp_path)
    document_size = (skill / "SKILL.md").stat().st_size
    for index in range(15):
        (skill / f"data-{index}").write_bytes(b"x" * MAX_FILE_BYTES)
    last = skill / "last"
    last.write_bytes(b"x" * (MAX_FILE_BYTES - document_size))
    SkillsConfig(roots=[str(tmp_path)])
    with last.open("ab") as output:
        output.write(b"x")
    with pytest.raises(ValueError, match="16777216 bytes"):
        SkillsConfig(roots=[str(tmp_path)])
    (skill / "data-0").write_bytes(b"x" * (MAX_FILE_BYTES + 1))
    with pytest.raises(ValueError, match="1048576 bytes"):
        SkillsConfig(roots=[str(tmp_path)])
