"""Strict Agent Skills frontmatter; document text is never executable configuration."""

import unicodedata
from dataclasses import dataclass

import yaml
from yaml.events import AliasEvent, MappingEndEvent, MappingStartEvent, SequenceStartEvent
from yaml.nodes import MappingNode, ScalarNode

from duraagent.harness.domain._validation import Json


def skill_name(value: str) -> str:
    name = unicodedata.normalize("NFKC", value.strip())
    if (
        not 1 <= len(name) <= 64
        or name != name.lower()
        or name.startswith("-")
        or name.endswith("-")
        or "--" in name
        or any(not (character.isalnum() or character == "-") for character in name)
    ):
        raise ValueError("Skill name must be 1-64 lowercase alphanumeric characters or hyphens")
    return name


class _Loader(yaml.SafeLoader):
    def construct_scalar(self, node: ScalarNode | MappingNode) -> str:
        value = super().construct_scalar(node)
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError("Skill frontmatter strings must be valid UTF-8") from error
        return value

    def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict:
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key == "<<":
                raise ValueError("Skill metadata keys must be strings; YAML merges are unsupported")
            if key in result:
                raise ValueError(f"Duplicate skill metadata key: {key}")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


@dataclass(frozen=True)
class Document:
    name: str
    description: str
    optional: dict[str, Json]
    instructions: str


def parse_document(text: str, directory: str) -> Document:
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].rstrip("\r\n") != "---":
        raise ValueError("SKILL.md must start with YAML frontmatter delimited by ---")
    end = next(
        (index for index in range(1, len(lines)) if lines[index].rstrip("\r\n") == "---"), None
    )
    if end is None:
        raise ValueError("SKILL.md is missing its closing frontmatter delimiter")
    header = "".join(lines[1:end])
    try:
        depth = 0
        for count, event in enumerate(yaml.parse(header), start=1):
            if (
                isinstance(event, AliasEvent | SequenceStartEvent)
                or getattr(event, "anchor", None) is not None
                or getattr(event, "tag", None) is not None
            ):
                raise ValueError(
                    "Skill frontmatter does not support YAML aliases, tags or sequences"
                )
            if isinstance(event, MappingStartEvent):
                depth += 1
            elif isinstance(event, MappingEndEvent):
                depth -= 1
            if depth > 2 or count > 4096:
                raise ValueError("Skill frontmatter exceeds its structure limit")
        fields = yaml.load(header, Loader=_Loader)
    except yaml.YAMLError as error:
        raise ValueError("Invalid SKILL.md YAML frontmatter") from error
    if not isinstance(fields, dict):
        raise ValueError("Skill frontmatter must be a mapping")
    allowed = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
    if not fields.keys() <= allowed:
        raise ValueError("Unknown skill frontmatter fields")
    for key in ("name", "description"):
        if not isinstance(fields.get(key), str):
            raise ValueError(f"Skill {key} must be a string")
    name = skill_name(fields["name"])
    if name != unicodedata.normalize("NFKC", directory):
        raise ValueError("Skill name must match its directory name")
    description = fields["description"]
    if len(description) > 1024 or not description.strip():
        raise ValueError("Skill description must be 1-1024 characters")
    optional: dict[str, Json] = {}
    for key in ("license", "compatibility", "allowed-tools"):
        if key in fields:
            value = fields[key]
            if not isinstance(value, str):
                raise ValueError(f"Skill {key} must be a string")
            if key == "compatibility" and (not value.strip() or len(value) > 500):
                raise ValueError("Skill compatibility must be 1-500 characters")
            optional[key] = value
    if "metadata" in fields:
        metadata = fields["metadata"]
        if not isinstance(metadata, dict) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in metadata.items()
        ):
            raise ValueError("Skill metadata must map string keys to string values")
        optional["metadata"] = metadata
    return Document(name, description.strip(), optional, "".join(lines[end + 1 :]))
