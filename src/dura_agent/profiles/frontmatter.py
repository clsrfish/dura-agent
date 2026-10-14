from __future__ import annotations

from typing import Any

import yaml
from pydantic import JsonValue, TypeAdapter
from yaml.nodes import MappingNode, Node

from dura_agent.profiles.documents import FrontmatterValue


class _UniqueSafeLoader(yaml.SafeLoader):
    def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict[Any, Any]:
        keys: set[str] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or not key:
                raise ValueError("frontmatter keys must be non-empty strings")
            if key in keys:
                raise ValueError(f"duplicate frontmatter key: {key}")
            keys.add(key)
        return super().construct_mapping(node, deep=deep)


def _construct_mapping(loader: _UniqueSafeLoader, node: Node) -> dict[Any, Any]:
    if not isinstance(node, MappingNode):
        raise ValueError("frontmatter must be a mapping")
    return loader.construct_mapping(node, deep=True)


_UniqueSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping
)
_VALUES = TypeAdapter(dict[str, JsonValue])


def parse_frontmatter(content: str) -> tuple[dict[str, FrontmatterValue], str]:
    normalized = content.replace("\r\n", "\n")
    if not normalized.startswith("---\n"):
        return {}, content
    lines = normalized.splitlines(keepends=True)
    end = next((index for index in range(1, len(lines)) if lines[index].strip() == "---"), None)
    if end is None:
        raise ValueError("frontmatter is missing its closing delimiter")
    try:
        parsed = yaml.load("".join(lines[1:end]), Loader=_UniqueSafeLoader)
    except yaml.YAMLError as error:
        raise ValueError(f"invalid frontmatter: {error}") from error
    if parsed is None:
        parsed = {}
    if not isinstance(parsed, dict):
        raise ValueError("frontmatter must be a mapping")
    values = _VALUES.validate_python(parsed, strict=True)
    return values, "".join(lines[end + 1 :])
