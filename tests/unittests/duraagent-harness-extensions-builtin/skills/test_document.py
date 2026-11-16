"""Strict local document parsing, bounded discovery and descriptor-safe resource reads."""

import json
from dataclasses import asdict

import pytest

from duraagent.harness.extensions.builtin.skills import SkillsConfig
from duraagent.harness.extensions.builtin.skills._document import parse_document
from tests._support.skill_documents import FULLWIDTH_SAMPLE, write_skill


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
