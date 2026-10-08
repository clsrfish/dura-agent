from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from pydantic import JsonValue

from dura_agent.extensions.builtin.tools.skills.models import SkillDefinition, SkillResource
from dura_agent.profiles.frontmatter import parse_frontmatter
from dura_agent.profiles.loader import load_skill_documents
from dura_agent.profiles.models import ResourceDocument


class SkillSource(Protocol):
    def load(self) -> tuple[SkillDefinition, ...]: ...


class FileSystemSkillSource:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def load(self) -> tuple[SkillDefinition, ...]:
        return SkillCatalog.from_resources(load_skill_documents(self.root)).definitions


class SkillCatalog:
    def __init__(self, definitions: Sequence[SkillDefinition] = ()) -> None:
        self._definitions = tuple(definitions)
        if len({item.name for item in self._definitions}) != len(self._definitions):
            raise ValueError("duplicate skill name")

    @property
    def definitions(self) -> tuple[SkillDefinition, ...]:
        return self._definitions

    @classmethod
    def from_resources(cls, documents: Sequence[ResourceDocument]) -> SkillCatalog:
        definitions = []
        for document in documents:
            metadata, body = parse_frontmatter(document.content)
            name = metadata.get("name", document.name)
            if name != document.name:
                raise ValueError("skill frontmatter name must match its resource name")
            description = metadata.get("description", "")
            if not isinstance(description, str):
                raise ValueError("skill description must be a string")
            definitions.append(
                SkillDefinition(
                    name=document.name,
                    description=description,
                    content=body,
                    resources=tuple(
                        SkillResource(path=path, content=content)
                        for path, content in sorted(document.resources.items())
                    ),
                )
            )
        return cls(definitions)

    @classmethod
    def from_source(cls, source: SkillSource) -> SkillCatalog:
        return cls(source.load())

    def get(self, name: str) -> SkillDefinition:
        for definition in self._definitions:
            if definition.name == name:
                return definition
        raise LookupError(f"skill not found: {name}")

    def manifest(self) -> list[dict[str, JsonValue]]:
        """Model-visible discovery metadata, without skill bodies or bundled content."""
        return [
            {"name": item.name, "version": item.version, "description": item.description}
            for item in self._definitions
        ]

    def snapshots(self) -> list[dict[str, JsonValue]]:
        """JSON snapshots suitable for session metadata and binding fingerprints."""
        return [item.model_dump(mode="json") for item in self._definitions]

    @classmethod
    def from_snapshots(cls, snapshots: Sequence[dict[str, JsonValue]]) -> SkillCatalog:
        return cls([SkillDefinition.model_validate(item) for item in snapshots])


class SkillRegistry:
    def __init__(self, definitions: Sequence[SkillDefinition] = ()) -> None:
        self._definitions: dict[tuple[str, str], SkillDefinition] = {}
        for definition in definitions:
            self.register(definition)

    def register(self, definition: SkillDefinition) -> None:
        key = (definition.name, definition.version)
        if key in self._definitions:
            raise ValueError(f"skill already registered: {definition.name}@{definition.version}")
        self._definitions[key] = definition

    def resolve(self, name: str, version: str | None = None) -> SkillDefinition:
        matches = [
            item
            for (item_name, item_version), item in self._definitions.items()
            if item_name == name and (version is None or item_version == version)
        ]
        if not matches:
            raise LookupError(f"skill not registered: {name}@{version or '*'}")
        if len(matches) != 1:
            raise ValueError(f"skill version is ambiguous: {name}")
        return matches[0]

    def catalog(self, references: Sequence[tuple[str, str]]) -> SkillCatalog:
        return SkillCatalog([self.resolve(name, version) for name, version in references])
