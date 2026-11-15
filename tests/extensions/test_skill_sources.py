"""Strict local document parsing, bounded discovery and descriptor-safe resource reads."""

import json
import os
from dataclasses import asdict

import pytest

from duraagent.harness.extensions.api import ExtensionRegistry, ExtensionSpec, typed_value
from duraagent.harness.extensions.builtin.skills import SkillsConfig, register, skills
from duraagent.harness.extensions.builtin.skills import _sources as sources
from duraagent.harness.extensions.builtin.skills._document import parse_document
from duraagent.harness.runtime import SessionBindingError

FULLWIDTH_SAMPLE = "\uff53\uff41\uff4d\uff50\uff4c\uff45"


def write_skill(root, name="sample", *, header="", body="Original instructions.\n"):
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Use for the sample task.\n{header}---\n{body}",
        encoding="utf-8",
    )
    return directory


async def invoke(extension, tool_name, **arguments):
    tool = next(tool for tool in extension.tools if tool.definition.name == tool_name)
    return await tool.handler(
        typed_value(tool.arguments_type, arguments), session_id="s", call_id="c"
    )


def test_config_is_typed_canonical_and_snapshot_is_not_saved(tmp_path, monkeypatch):
    write_skill(tmp_path / "collection")
    monkeypatch.chdir(tmp_path)
    registry = ExtensionRegistry()
    register(registry)
    spec = registry.configure(
        ExtensionSpec(id="builtin.skills", version="1", config={"roots": ["collection/."]})
    )
    assert spec.config == {"roots": [str(tmp_path / "collection")], "selected": None}
    configured = typed_value(SkillsConfig, spec.config)
    assert asdict(configured) == spec.config and configured._catalog is configured._catalog
    first = registry.resolve(spec)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    second = registry.resolve(spec)
    assert first.config == second.config and first.tools[0].definition == second.tools[0].definition
    assert set(first.tools[0].definition.binding) == {"catalog_sha256"}
    assert first.bind_to_session is True
    assert "Original instructions" not in str(first.tools[0].definition)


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
        {"extra": True},
    ],
)
def test_reject_invalid_configuration_types(values):
    with pytest.raises(ValueError):
        typed_value(SkillsConfig, values)


@pytest.mark.parametrize(
    "name", ["sample-1", "分析", "école", FULLWIDTH_SAMPLE, "a" * 64, "①-步骤"]
)
def test_standard_unicode_names_and_recommended_lengths_are_supported(tmp_path, name):
    directory = write_skill(
        tmp_path,
        name,
        body="Read this line.\n" * 600,
        header="compatibility: Any local host\nmetadata:\n  revision: '1'\n",
    )
    document = parse_document((directory / "SKILL.md").read_text(), name)
    assert document.instructions.count("\n") == 600
    assert document.optional == {"compatibility": "Any local host", "metadata": {"revision": "1"}}
    assert len(SkillsConfig(roots=[str(tmp_path)])._catalog.skills) == 1


@pytest.mark.parametrize(
    "name",
    ["", "-sample", "sample-", "sample--name", "Sample", "a_b", "a.b", "a" * 65, "\N{KELVIN SIGN}"],
)
def test_reject_invalid_standard_names(name):
    with pytest.raises(ValueError):
        parse_document(f"---\nname: '{name}'\ndescription: Sample\n---\n", name)


@pytest.mark.parametrize(
    "header",
    [
        "",
        "[]",
        "name: sample",
        "description: Sample",
        "name: true\ndescription: Sample",
        "name: sample\ndescription: 1",
        "name: sample\ndescription: '   '",
        "name: sample\ndescription: Sample\nunknown: no",
        "name: sample\nname: sample\ndescription: Sample",
        "name: sample\ndescription: Sample\nmetadata:\n  a: one\n  a: two",
        "name: sample\ndescription: Sample\nmetadata: [a, b]",
        "name: sample\ndescription: Sample\nmetadata: {1: value}",
        "name: sample\ndescription: Sample\nmetadata: {a: true}",
        "name: sample\ndescription: Sample\nmetadata: {a: {b: c}}",
        "name: sample\ndescription: Sample\nmetadata: null",
        "name: sample\ndescription: Sample\nlicense: 1",
        "name: sample\ndescription: Sample\ncompatibility: ''",
        "name: sample\ndescription: Sample\ncompatibility: false",
        "name: sample\ndescription: Sample\nallowed-tools: [shell]",
        "name: sample\ndescription: Sample\nallowed-tools: null",
        "name: sample\ndescription: Bad: unquoted colon",
        "name: sample\ndescription: &text Sample\nlicense: *text",
        "name: sample\ndescription: !!str Sample",
        "name: sample\ndescription: !!python/object/apply:os.system ['do-not-run']",
        "name: sample\ndescription: Sample\n<<: {license: text}",
        "name: sample\ndescription: Sample\n...\nname: another",
    ],
)
def test_frontmatter_rejects_malformed_unsafe_duplicate_unknown_or_wrongly_typed_fields(header):
    with pytest.raises(ValueError):
        parse_document(f"---\n{header}\n---\nInstructions", "sample")


def test_required_delimiters_and_directory_identity():
    for text in ("name: sample", "---\nname: sample\n", "\n---\nname: sample\n---"):
        with pytest.raises(ValueError):
            parse_document(text, "sample")
    with pytest.raises(ValueError, match="directory"):
        parse_document("---\nname: sample\ndescription: Sample\n---\n", "different")


@pytest.mark.parametrize("field,limit", [("description", 1024), ("compatibility", 500)])
def test_metadata_exact_character_limits(field, limit):
    def document(length):
        description = "x" * length if field == "description" else "Sample"
        extra = f"compatibility: {'x' * length}\n" if field == "compatibility" else ""
        return f"---\nname: sample\ndescription: {description}\n{extra}---\n"

    parse_document(document(limit), "sample")
    with pytest.raises(ValueError):
        parse_document(document(limit + 1), "sample")
    if field == "compatibility":
        with pytest.raises(ValueError):
            parse_document(
                "---\nname: sample\ndescription: Sample\n"
                f"compatibility: '{' ' + 'x' * limit}'\n---\n",
                "sample",
            )


@pytest.mark.parametrize("style", ["leading", "trailing", "block"])
@pytest.mark.parametrize("length", [1024, 1025])
def test_description_limit_includes_parsed_whitespace(style, length):
    text = "x" * (length - 1)
    value = " " + text if style == "leading" else text + ("\n" if style == "block" else " ")
    assert len(value) == length
    encoded = "|\n  " + text + "\n" if style == "block" else json.dumps(value) + "\n"
    document = f"---\nname: sample\ndescription: {encoded}---\nInstructions\n"
    if length == 1024:
        assert parse_document(document, "sample").description == text
    else:
        with pytest.raises(ValueError, match="1-1024"):
            parse_document(document, "sample")


@pytest.mark.parametrize(
    "field",
    [
        "name",
        "description",
        "license",
        "compatibility",
        "allowed-tools",
        "metadata-key",
        "metadata-value",
    ],
)
@pytest.mark.parametrize("value", ["\ud800", "\udfff", "\ud800\udc00"])
def test_decoded_frontmatter_strings_must_be_utf8(field, value):
    fields = {"name": "sample", "description": "Sample"}
    if field == "metadata-key":
        fields["metadata"] = {value: "valid"}
    elif field == "metadata-value":
        fields["metadata"] = {"valid": value}
    else:
        fields[field] = value
    document = f"---\n{json.dumps(fields)}\n---\nInstructions\n"
    assert document.isascii()
    with pytest.raises(ValueError, match="valid UTF-8") as caught:
        parse_document(document, "sample")
    assert str(caught.value).encode("utf-8")


def test_invalid_decoded_duplicate_key_has_encodable_diagnostic():
    document = (
        '---\nname: sample\ndescription: Sample\nmetadata: {"\\uD800": a, "\\uD800": b}\n---\n'
    )
    with pytest.raises(ValueError, match="valid UTF-8") as caught:
        parse_document(document, "sample")
    assert str(caught.value).encode("utf-8")


def test_valid_unicode_and_non_bmp_yaml_escapes_are_preserved():
    document = parse_document(
        '---\nname: sample\ndescription: "Analyse \\U0001F989"\n'
        'license: "\\u8bb8\\u53ef"\ncompatibility: "local \\U0001F989"\n'
        'allowed-tools: "read_skill_resource \\U0001F989"\n'
        'metadata: {"\\U0001F989": "\\u5206\\u6790"}\n---\nInstructions\n',
        "sample",
    )
    assert document.description == "Analyse \U0001f989"
    assert document.optional == {
        "license": "\u8bb8\u53ef",
        "compatibility": "local \U0001f989",
        "allowed-tools": "read_skill_resource \U0001f989",
        "metadata": {"\U0001f989": "\u5206\u6790"},
    }
    assert json.dumps(asdict(document), ensure_ascii=False).encode("utf-8")


def test_yaml_structure_budget_is_explicit():
    metadata = "".join(f"  key{index}: value\n" for index in range(2100))
    with pytest.raises(ValueError, match="structure limit"):
        parse_document(
            f"---\nname: sample\ndescription: Sample\nmetadata:\n{metadata}---\n", "sample"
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
    assert {tool.definition.name for tool in extension.tools} == {
        "load_skill",
        "read_skill_resource",
    }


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
    assert empty.tools[0].definition.description.endswith("Catalog (JSON): []")


def test_duplicate_roots_names_and_nfkc_collisions_are_rejected(tmp_path):
    root = tmp_path / "root"
    write_skill(root, "sample")
    second = tmp_path / "second"
    write_skill(second, FULLWIDTH_SAMPLE)
    with pytest.raises(ValueError, match="Duplicate canonical"):
        SkillsConfig(roots=[str(root), str(second)])
    with pytest.raises(ValueError, match="Duplicate skill collection"):
        SkillsConfig(roots=[str(root), str(root / ".")])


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


@pytest.mark.parametrize(
    "fault", ["body", "resource", "add", "remove", "replace", "directory", "mode"]
)
async def test_bound_version_detects_bytes_entries_provenance_and_permission_changes(
    tmp_path, fault
):
    skill = write_skill(tmp_path)
    resource = skill / "note.txt"
    resource.write_text("old")
    extension = skills(SkillsConfig(roots=[str(tmp_path)]))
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
    newer = skills(SkillsConfig(roots=[str(tmp_path)]))
    assert newer.tools[0].definition.binding != extension.tools[0].definition.binding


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

    monkeypatch.setattr(sources.os, "open", racing_open)
    monkeypatch.setattr(sources.os, "read", guarded_read)
    with pytest.raises(ValueError):
        SkillsConfig(roots=[str(root)])
    assert replaced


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

    monkeypatch.setattr(sources.os, "read", racing_read)
    with pytest.raises(ValueError, match="changed"):
        SkillsConfig(roots=[str(tmp_path)])


def test_actual_root_and_skill_count_limits(tmp_path):
    roots = [tmp_path / f"root-{index}" for index in range(sources.MAX_ROOTS + 1)]
    for root in roots:
        root.mkdir()
    SkillsConfig(roots=[str(root) for root in roots[:-1]])
    with pytest.raises(ValueError):
        SkillsConfig(roots=[str(root) for root in roots])
    for index in range(sources.MAX_SKILLS):
        write_skill(roots[0], f"skill-{index}")
    SkillsConfig(roots=[str(roots[0])])
    write_skill(roots[0], "overflow")
    with pytest.raises(ValueError, match="128 skills"):
        SkillsConfig(roots=[str(roots[0])])


def test_actual_entry_limit(tmp_path):
    skill = write_skill(tmp_path)
    # Count the skill directory and SKILL.md as entries as well.
    for index in range(sources.MAX_ENTRIES - 2):
        (skill / str(index)).touch()
    SkillsConfig(roots=[str(tmp_path)])
    (skill / "overflow").touch()
    with pytest.raises(ValueError, match="4096 entries"):
        SkillsConfig(roots=[str(tmp_path)])


def test_actual_depth_limit(tmp_path):
    skill = write_skill(tmp_path)
    deepest = skill.joinpath(*(["nested"] * (sources.MAX_DEPTH - 1)))
    deepest.mkdir(parents=True)
    (deepest / "text").write_text("depth eight")
    SkillsConfig(roots=[str(tmp_path)])
    (deepest / "directory").mkdir()
    (deepest / "directory" / "text").write_text("depth nine")
    with pytest.raises(ValueError, match="bounded relative"):
        SkillsConfig(roots=[str(tmp_path)])


def test_actual_single_file_and_total_byte_limits(tmp_path):
    skill = write_skill(tmp_path)
    document_size = (skill / "SKILL.md").stat().st_size
    for index in range(15):
        (skill / f"data-{index}").write_bytes(b"x" * sources.MAX_FILE_BYTES)
    last = skill / "last"
    last.write_bytes(b"x" * (sources.MAX_FILE_BYTES - document_size))
    SkillsConfig(roots=[str(tmp_path)])
    with last.open("ab") as output:
        output.write(b"x")
    with pytest.raises(ValueError, match="16777216 bytes"):
        SkillsConfig(roots=[str(tmp_path)])
    (skill / "data-0").write_bytes(b"x" * (sources.MAX_FILE_BYTES + 1))
    with pytest.raises(ValueError, match="1048576 bytes"):
        SkillsConfig(roots=[str(tmp_path)])
