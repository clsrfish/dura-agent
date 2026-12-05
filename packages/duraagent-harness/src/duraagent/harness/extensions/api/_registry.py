from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import MISSING, asdict, fields, is_dataclass, replace
from types import UnionType
from typing import Any, Literal, TypeAliasType, Union, get_args, get_origin, get_type_hints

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
    if expected is object or expected is Any:
        return True
    if expected is Json:
        return isinstance(value, type(None) | bool | int | float | str | list | dict)
    if isinstance(expected, TypeAliasType):
        return _matches(value, expected.__value__)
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


def _schema_for_type(expected: object) -> dict[str, Json]:
    origin = get_origin(expected)
    arguments = get_args(expected)
    if origin in (UnionType, Union):
        non_null = [option for option in arguments if option is not type(None)]
        has_null = len(non_null) < len(arguments)
        if len(non_null) == 1:
            base = _schema_for_type(non_null[0])
            if has_null and "type" in base and isinstance(base["type"], str):
                return {**base, "type": [base["type"], "null"]}
            if has_null:
                return {"anyOf": [base, {"type": "null"}]}
            return base
        return {"anyOf": [_schema_for_type(option) for option in arguments]}
    if origin is Literal:
        values = list(arguments)
        schema: dict[str, Json] = {"enum": values}
        if values and all(isinstance(v, str) for v in values):
            schema["type"] = "string"
        elif values and all(type(v) is int for v in values):
            schema["type"] = "integer"
        return schema
    if origin is list:
        return {"type": "array", "items": _schema_for_type(arguments[0])}
    if origin is dict:
        return {"type": "object", "additionalProperties": _schema_for_type(arguments[1])}
    if expected is object or expected is Any or expected is Json:
        return {}
    if isinstance(expected, TypeAliasType):
        return _schema_for_type(expected.__value__)
    if isinstance(expected, type) and is_dataclass(expected):
        return dataclass_json_schema(expected)
    if expected is str:
        return {"type": "string"}
    if expected is bool:
        return {"type": "boolean"}
    if expected is int:
        return {"type": "integer"}
    if expected is float:
        return {"type": "number"}
    if expected is type(None):
        return {"type": "null"}
    raise TypeError(f"Unsupported configuration annotation: {expected!r}")


def _json_default(value: object) -> Json:
    if is_dataclass(value) and not isinstance(value, type):
        raw: object = asdict(value)
    elif isinstance(value, list | tuple):
        raw = [_json_default(item) for item in value]
    elif isinstance(value, dict):
        raw = {str(key): _json_default(item) for key, item in value.items()}
    else:
        raw = deepcopy(value)
    finite_json(raw)
    return raw  # type: ignore[return-value]


def dataclass_json_schema(value_type: type) -> dict[str, Json]:
    """Reflect a typed configuration dataclass into a JSON Schema Draft 2020-12 object."""
    if not is_dataclass(value_type):
        raise TypeError("Configuration schema requires a typed dataclass")
    hints = get_type_hints(value_type)
    properties: dict[str, Json] = {}
    required: list[Json] = []
    for item in fields(value_type):
        annotation = hints[item.name]
        prop = _schema_for_type(annotation)
        meta = item.metadata
        if "title" in meta and isinstance(meta["title"], str):
            prop["title"] = meta["title"]
        else:
            prop["title"] = item.name.replace("_", " ").title()
        if "description" in meta and isinstance(meta["description"], str):
            prop["description"] = meta["description"]
        for num_key in ("minimum", "maximum", "minLength", "maxLength"):
            if num_key in meta and isinstance(meta[num_key], int | float):
                prop[num_key] = meta[num_key]
        if meta.get("secret") is True:
            prop["x-secret"] = True
        if "widget" in meta and isinstance(meta["widget"], str):
            prop["x-widget"] = meta["widget"]
        if "scope" in meta and isinstance(meta["scope"], str):
            prop["x-scope"] = meta["scope"]

        if item.default is not MISSING:
            prop["default"] = _json_default(item.default)
        elif item.default_factory is not MISSING:
            prop["default"] = _json_default(item.default_factory())
        else:
            required.append(item.name)
        properties[item.name] = prop

    schema: dict[str, Json] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = required
    return schema


def _dataclass_defaults(value_type: type) -> dict[str, Json]:
    try:
        instance = value_type()
    except TypeError, ValueError:
        return {}
    raw = asdict(instance)
    finite_json(raw)
    return raw


class ExtensionRegistry:
    def __init__(self):
        self._factories: dict[tuple[str, str], Callable[[dict[str, Json]], Extension]] = {}
        self._validators: dict[tuple[str, str], Callable[[dict[str, Json]], dict[str, Json]]] = {}
        self._schemas: dict[tuple[str, str], dict[str, Json]] = {}
        self._defaults: dict[tuple[str, str], dict[str, Json]] = {}

    def register[T](
        self, identity: str, version: str, config_type: type[T], factory: Callable[[T], Extension]
    ) -> None:
        ExtensionSpec(id=identity, version=version)
        if (identity, version) in self._factories:
            raise ValueError("Extension identity and version already registered")
        if not callable(factory) or not is_dataclass(config_type):
            raise TypeError("Factory requires a typed configuration contract")

        schema = dataclass_json_schema(config_type)
        defaults = _dataclass_defaults(config_type)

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
        self._schemas[identity, version] = schema
        self._defaults[identity, version] = defaults

    def schema(self, identity: str, version: str) -> dict[str, Json]:
        found = self._schemas.get((identity, version))
        if found is None:
            raise LookupError("Extension identity or version is not registered")
        return deepcopy(found)

    def defaults(self, identity: str, version: str) -> dict[str, Json]:
        found = self._defaults.get((identity, version))
        if found is None:
            raise LookupError("Extension identity or version is not registered")
        return deepcopy(found)

    def validate(self, identity: str, version: str, config: dict[str, Json]) -> dict[str, Json]:
        validator = self._validators.get((identity, version))
        if validator is None:
            raise LookupError("Extension identity or version is not registered")
        return validator(config)

    def registered(self) -> tuple[tuple[str, str], ...]:
        return tuple(self._factories.keys())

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
