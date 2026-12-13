"""SKILL.md frontmatter parsing and validation via SkillsConfig and load_skill."""

import json

import pytest

from duraagent.harness.extensions.builtin.skills import SkillsConfig, skills
from tests._support.skill_documents import FULLWIDTH_SAMPLE, invoke, write_skill
from tests._support.spec import spec


def _write_raw_skill(tmp_path, directory_name: str, content: str):
    skill_dir = tmp_path / directory_name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")
    return skill_dir


@spec(
    given="a valid Unicode skill name and 600-line body with optional metadata",
    when="loading the skill through the public extension",
    then="instructions and optional fields are preserved",
)
@pytest.mark.parametrize(
    "name", ["sample-1", "分析", "école", FULLWIDTH_SAMPLE, "a" * 64, "①-步骤"]
)
async def test_standard_unicode_names_and_recommended_lengths_are_supported(tmp_path, name):
    write_skill(
        tmp_path,
        name,
        body="Read this line.\n" * 600,
        header="compatibility: Any local host\nmetadata:\n  revision: '1'\n",
    )
    extension = skills(SkillsConfig(roots=[str(tmp_path)]))
    loaded = await invoke(extension, "load_skill", name=name)
    assert loaded["instructions"].count("\n") == 600
    assert loaded["compatibility"] == "Any local host"
    assert loaded["metadata"] == {"revision": "1"}


@spec(
    given="a SKILL.md declaring an invalid skill name",
    when="constructing SkillsConfig",
    then="it raises ValueError",
)
@pytest.mark.parametrize(
    "name",
    ["", "-sample", "sample-", "sample--name", "Sample", "a_b", "a.b", "a" * 65, "\N{KELVIN SIGN}"],
)
def test_reject_invalid_standard_names(tmp_path, name):
    _write_raw_skill(tmp_path, "sample", f"---\nname: '{name}'\ndescription: Sample\n---\n")
    with pytest.raises(ValueError, match="1-64 lowercase alphanumeric"):
        SkillsConfig(roots=[str(tmp_path)])


@spec(
    given="malformed, unsafe, duplicate, unknown, or wrongly typed YAML frontmatter",
    when="constructing SkillsConfig",
    then="it raises ValueError",
)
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
def test_frontmatter_rejects_malformed_unsafe_duplicate_unknown_or_wrongly_typed_fields(
    tmp_path, header
):
    _write_raw_skill(tmp_path, "sample", f"---\n{header}\n---\nInstructions")
    with pytest.raises(ValueError):
        SkillsConfig(roots=[str(tmp_path)])


@spec(
    given="missing frontmatter delimiters or a name mismatching its directory",
    when="constructing SkillsConfig",
    then="it raises ValueError",
)
def test_required_delimiters_and_directory_identity(tmp_path):
    for index, text in enumerate(
        ("name: sample", "---\nname: sample\n", "\n---\nname: sample\n---")
    ):
        root = tmp_path / f"bad-{index}"
        _write_raw_skill(root, "sample", text)
        with pytest.raises(ValueError):
            SkillsConfig(roots=[str(root)])

    mismatch_root = tmp_path / "mismatch"
    _write_raw_skill(
        mismatch_root,
        "different",
        "---\nname: sample\ndescription: Sample\n---\n",
    )
    with pytest.raises(ValueError, match="directory"):
        SkillsConfig(roots=[str(mismatch_root)])


@spec(
    given="description or compatibility at or one character over the spec limit",
    when="constructing SkillsConfig",
    then="the exact limit succeeds and limit+1 raises ValueError",
)
@pytest.mark.parametrize("field,limit", [("description", 1024), ("compatibility", 500)])
def test_metadata_exact_character_limits(tmp_path, field, limit):

    def document(length):
        description = "x" * length if field == "description" else "Sample"
        extra = f"compatibility: {'x' * length}\n" if field == "compatibility" else ""
        return f"---\nname: sample\ndescription: {description}\n{extra}---\n"

    ok_root = tmp_path / "ok"
    _write_raw_skill(ok_root, "sample", document(limit))
    SkillsConfig(roots=[str(ok_root)])

    over_root = tmp_path / "over"
    _write_raw_skill(over_root, "sample", document(limit + 1))
    with pytest.raises(ValueError):
        SkillsConfig(roots=[str(over_root)])

    if field == "compatibility":
        padded_root = tmp_path / "padded"
        _write_raw_skill(
            padded_root,
            "sample",
            f"---\nname: sample\ndescription: Sample\ncompatibility: '{' ' + 'x' * limit}'\n---\n",
        )
        with pytest.raises(ValueError):
            SkillsConfig(roots=[str(padded_root)])


@spec(
    given="a description whose length including parsed whitespace is 1024 or 1025",
    when="constructing SkillsConfig",
    then="1024 succeeds with trimmed description and 1025 raises ValueError",
)
@pytest.mark.parametrize("style", ["leading", "trailing", "block"])
@pytest.mark.parametrize("length", [1024, 1025])
async def test_description_limit_includes_parsed_whitespace(tmp_path, style, length):
    text = "x" * (length - 1)
    value = " " + text if style == "leading" else text + ("\n" if style == "block" else " ")
    assert len(value) == length
    encoded = "|\n  " + text + "\n" if style == "block" else json.dumps(value) + "\n"
    _write_raw_skill(
        tmp_path, "sample", f"---\nname: sample\ndescription: {encoded}---\nInstructions\n"
    )
    if length == 1024:
        extension = skills(SkillsConfig(roots=[str(tmp_path)]))
        loaded = await invoke(extension, "load_skill", name="sample")
        assert loaded["description"] == text
    else:
        with pytest.raises(ValueError, match="1-1024"):
            SkillsConfig(roots=[str(tmp_path)])


@spec(
    given="surrogate escape sequences in any frontmatter field",
    when="constructing SkillsConfig",
    then="it rejects them with a UTF-8 encodable ValueError",
)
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
def test_decoded_frontmatter_strings_must_be_utf8(tmp_path, field, value):
    fields: dict[str, object] = {"name": "sample", "description": "Sample"}
    if field == "metadata-key":
        fields["metadata"] = {value: "valid"}
    elif field == "metadata-value":
        fields["metadata"] = {"valid": value}
    else:
        fields[field] = value
    document = f"---\n{json.dumps(fields)}\n---\nInstructions\n"
    assert document.isascii()
    _write_raw_skill(tmp_path, "sample", document)
    with pytest.raises(ValueError, match="valid UTF-8") as caught:
        SkillsConfig(roots=[str(tmp_path)])
    assert str(caught.value).encode("utf-8")


@spec(
    given="duplicate surrogate keys in frontmatter metadata",
    when="constructing SkillsConfig",
    then="the ValueError message is valid UTF-8",
)
def test_invalid_decoded_duplicate_key_has_encodable_diagnostic(tmp_path):
    document = (
        '---\nname: sample\ndescription: Sample\nmetadata: {"\\uD800": a, "\\uD800": b}\n---\n'
    )
    _write_raw_skill(tmp_path, "sample", document)
    with pytest.raises(ValueError, match="valid UTF-8") as caught:
        SkillsConfig(roots=[str(tmp_path)])
    assert str(caught.value).encode("utf-8")


@spec(
    given="valid Unicode and non-BMP YAML escape sequences in frontmatter",
    when="loading the skill",
    then="all decoded fields are preserved as UTF-8",
)
async def test_valid_unicode_and_non_bmp_yaml_escapes_are_preserved(tmp_path):
    _write_raw_skill(
        tmp_path,
        "sample",
        '---\nname: sample\ndescription: "Analyse \\U0001F989"\n'
        'license: "\\u8bb8\\u53ef"\ncompatibility: "local \\U0001F989"\n'
        'allowed-tools: "read_skill_resource \\U0001F989"\n'
        'metadata: {"\\U0001F989": "\\u5206\\u6790"}\n---\nInstructions\n',
    )
    extension = skills(SkillsConfig(roots=[str(tmp_path)]))
    loaded = await invoke(extension, "load_skill", name="sample")
    assert loaded["description"] == "Analyse \U0001f989"
    assert loaded["license"] == "\u8bb8\u53ef"
    assert loaded["compatibility"] == "local \U0001f989"
    assert loaded["allowed-tools"] == "read_skill_resource \U0001f989"
    assert loaded["metadata"] == {"\U0001f989": "\u5206\u6790"}
    assert json.dumps(loaded, ensure_ascii=False).encode("utf-8")


@spec(
    given="frontmatter exceeding the YAML structure budget",
    when="constructing SkillsConfig",
    then="it fails explicitly with a structure limit error",
)
def test_yaml_structure_budget_is_explicit(tmp_path):
    metadata = "".join(f"  key{index}: value\n" for index in range(2100))
    _write_raw_skill(
        tmp_path,
        "sample",
        f"---\nname: sample\ndescription: Sample\nmetadata:\n{metadata}---\n",
    )
    with pytest.raises(ValueError, match="structure limit"):
        SkillsConfig(roots=[str(tmp_path)])
