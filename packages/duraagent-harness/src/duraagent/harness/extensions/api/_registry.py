from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, fields, is_dataclass, replace
from types import UnionType
from typing import Literal, Union, get_args, get_origin, get_type_hints

from duraagent.harness.domain._validation import Json, finite_json

from ._contracts import Extension, ExtensionSpec


class ExtensionConfigurationError(ValueError):
    """A typed extension configuration failed validation, before its factory ran."""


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
    if isinstance(expected, type) and is_dataclass(expected):
        return isinstance(value, expected) and all(
            _matches(getattr(value, name), annotation)
            for name, annotation in get_type_hints(expected).items()
            if name in {item.name for item in fields(expected)}
        )
    if expected in (str, bool, int, float, type(None)):
        return type(value) is expected
    raise TypeError(f"Unsupported configuration annotation: {expected!r}")


def _field_value(value: Json, expected: object) -> object:
    origin = get_origin(expected)
    arguments = get_args(expected)
    if isinstance(expected, type) and is_dataclass(expected):
        if not isinstance(value, dict):
            raise ValueError("Nested configuration must be a JSON object")
        return typed_value(expected, value)
    if origin in (UnionType, Union):
        for option in arguments:
            try:
                return _field_value(value, option)
            except ValueError:
                continue
        raise ValueError("Configuration value does not match any allowed type")
    if origin is list and isinstance(value, list):
        return [_field_value(item, arguments[0]) for item in value]
    if origin is dict and isinstance(value, dict):
        return {
            _field_value(key, arguments[0]): _field_value(item, arguments[1])
            for key, item in value.items()
        }
    if not _matches(value, expected):
        raise ValueError("Configuration value has an invalid type")
    return deepcopy(value)


def typed_value[T](value_type: type[T], data: dict[str, Json]) -> T:
    if not is_dataclass(value_type):
        raise TypeError("Configuration and arguments require a typed dataclass")
    if not isinstance(data, dict):
        raise ValueError("Typed configuration must be a JSON object")
    finite_json(data)
    annotations = {item.name: get_type_hints(value_type)[item.name] for item in fields(value_type)}
    values = {}
    for name, value in data.items():
        if name not in annotations:
            raise ValueError(f"Invalid configuration or argument field: {name}")
        try:
            values[name] = _field_value(value, annotations[name])
        except ValueError as error:
            raise ValueError(f"Invalid configuration or argument field: {name}") from error
    try:
        value = value_type(**values)
    except TypeError as error:
        raise ValueError("Missing or unsupported typed fields") from error
    for name, annotation in annotations.items():
        if not _matches(getattr(value, name), annotation):
            raise ValueError(f"Invalid default configuration or argument field: {name}")
    finite_json(asdict(value))
    return value


class ExtensionRegistry:
    def __init__(self):
        self._factories: dict[tuple[str, str], Callable[[dict[str, Json]], Extension]] = {}
        self._validators: dict[tuple[str, str], Callable[[dict[str, Json]], dict[str, Json]]] = {}

    def register[T](
        self, identity: str, version: str, config_type: type[T], factory: Callable[[T], Extension]
    ) -> None:
        ExtensionSpec(id=identity, version=version)
        if (identity, version) in self._factories:
            raise ValueError("Extension identity and version already registered")
        if not callable(factory) or not is_dataclass(config_type):
            raise TypeError("Factory requires a typed configuration contract")

        def validate(data: dict[str, Json]) -> dict[str, Json]:
            return asdict(typed_value(config_type, data))

        def build(data: dict[str, Json]) -> Extension:
            try:
                settings = typed_value(config_type, data)
            except (ValueError, LookupError) as error:
                raise ExtensionConfigurationError(str(error)) from error
            effective = asdict(settings)
            extension = factory(settings)
            if not isinstance(extension, Extension):
                raise TypeError("Extension factory returned a different kind of object")
            if (extension.id, extension.version) != (identity, version):
                raise ValueError("Extension factory changed the selected identity")
            return replace(extension, config=effective)

        self._factories[identity, version] = build
        self._validators[identity, version] = validate

    def configure(self, declaration: ExtensionSpec) -> ExtensionSpec:
        validator = self._validators.get((declaration.id, declaration.version))
        if validator is None:
            raise LookupError("Extension identity or version is not registered")
        return replace(declaration, config=validator(declaration.config))

    def resolve(self, declaration: ExtensionSpec) -> Extension:
        factory = self._factories.get((declaration.id, declaration.version))
        if factory is None:
            raise LookupError("Extension identity or version is not registered")
        return factory(declaration.config)

    def resolve_all(self, declarations: tuple[ExtensionSpec, ...]) -> tuple[Extension, ...]:
        if len({item.id for item in declarations}) != len(declarations):
            raise ValueError("Duplicate extension selections")
        configured = tuple(self.configure(item) for item in declarations)
        return tuple(self.resolve(item) for item in configured)
