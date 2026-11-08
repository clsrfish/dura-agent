from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, is_dataclass, replace
from types import UnionType
from typing import Literal, Union, get_args, get_origin, get_type_hints

from duraagent.harness.domain._validation import Json, finite_json

from ._contracts import Extension, ExtensionSpec


def _matches(value: object, expected: object) -> bool:
    origin = get_origin(expected)
    arguments = get_args(expected)
    if origin in (UnionType, Union):
        return any(_matches(value, option) for option in arguments)
    if origin is Literal:
        return any(type(value) is type(option) and value == option for option in arguments)
    if origin is list:
        return isinstance(value, list) and all(_matches(item, arguments[0]) for item in value)
    if origin is dict:
        return isinstance(value, dict) and all(
            _matches(key, arguments[0]) and _matches(item, arguments[1])
            for key, item in value.items()
        )
    if expected is object:
        return True
    if expected in (str, bool, int, float, type(None)):
        return type(value) is expected
    raise TypeError(f"Unsupported configuration annotation: {expected!r}")


def typed_value[T](value_type: type[T], data: dict[str, Json]) -> T:
    if not is_dataclass(value_type):
        raise TypeError("Configuration and arguments require a typed dataclass")
    if not isinstance(data, dict):
        raise ValueError("Typed configuration must be a JSON object")
    finite_json(data)
    annotations = get_type_hints(value_type)
    for name, value in data.items():
        if name not in annotations or not _matches(value, annotations[name]):
            raise ValueError(f"Invalid configuration or argument field: {name}")
    try:
        value = value_type(**data)
    except TypeError as error:
        raise ValueError("Missing or unsupported typed fields") from error
    for name, annotation in annotations.items():
        if not _matches(getattr(value, name), annotation):
            raise ValueError(f"Invalid default configuration or argument field: {name}")
    return value


class ExtensionRegistry:
    def __init__(self):
        self._factories: dict[tuple[str, str], tuple[type, Callable[[object], Extension]]] = {}

    def register(
        self, identity: str, version: str, config_type: type, factory: Callable[[object], Extension]
    ) -> None:
        ExtensionSpec(id=identity, version=version)
        if (identity, version) in self._factories:
            raise ValueError("Extension identity and version already registered")
        if not callable(factory) or not is_dataclass(config_type):
            raise TypeError("Factory requires a typed configuration contract")
        self._factories[identity, version] = config_type, factory

    def resolve(self, declaration: ExtensionSpec) -> Extension:
        pair = self._factories.get((declaration.id, declaration.version))
        if pair is None:
            raise LookupError("Extension identity or version is not registered")
        value_type, factory = pair
        settings = typed_value(value_type, declaration.config)
        extension = factory(settings)
        if not isinstance(extension, Extension):
            raise TypeError("Extension factory returned a different kind of object")
        if (extension.id, extension.version) != (declaration.id, declaration.version):
            raise ValueError("Extension factory changed the selected identity")
        return replace(extension, config=asdict(settings))

    def resolve_all(self, declarations: tuple[ExtensionSpec, ...]) -> tuple[Extension, ...]:
        if len({item.id for item in declarations}) != len(declarations):
            raise ValueError("Duplicate extension selections")
        return tuple(self.resolve(item) for item in declarations)
