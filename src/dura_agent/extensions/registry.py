from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

from pydantic import BaseModel

from dura_agent.core.profile import ExtensionSpec
from dura_agent.extensions.contracts import Extension


class ExtensionRegistry:
    """Resolve allowlisted factories with typed, strictly validated configuration."""

    def __init__(self) -> None:
        self._factories: dict[tuple[str, str], Callable[[ExtensionSpec], Extension]] = {}

    def register[Config: BaseModel](
        self,
        name: str,
        version: str,
        config_model: type[Config],
        factory: Callable[[Config], Extension],
    ) -> None:
        if not name or not version:
            raise ValueError("extension name and version must not be empty")
        key = (name, version)
        if key in self._factories:
            raise ValueError(f"extension already registered: {name}@{version}")

        def build(spec: ExtensionSpec) -> Extension:
            fields = {
                alias
                for name, field in config_model.model_fields.items()
                for alias in (name, field.alias, field.validation_alias)
                if isinstance(alias, str)
            }
            if unknown := spec.config.keys() - fields:
                raise ValueError(f"unknown extension config fields: {', '.join(sorted(unknown))}")
            config = config_model.model_validate(spec.config, strict=True)
            extension = factory(config)
            if not isinstance(extension, Extension):
                raise TypeError("extension factory must return an Extension")
            if extension.id != spec.id or extension.version != spec.version:
                raise ValueError("extension factory returned a mismatched id or version")
            return replace(extension, config=config.model_dump(mode="json"))

        self._factories[key] = build

    def resolve(self, spec: ExtensionSpec) -> Extension:
        try:
            factory = self._factories[(spec.id, spec.version)]
        except KeyError as error:
            raise LookupError(f"unregistered extension: {spec.id}@{spec.version}") from error
        return factory(spec)

    def resolve_all(self, specs: Sequence[ExtensionSpec]) -> tuple[Extension, ...]:
        if len({spec.id for spec in specs}) != len(specs):
            raise ValueError("duplicate extension declaration")
        return tuple(self.resolve(spec) for spec in specs)
