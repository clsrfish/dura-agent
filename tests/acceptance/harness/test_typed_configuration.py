"""Extension-owned typed validation without concrete host dependencies."""

import asyncio
from dataclasses import dataclass, field, replace

import pytest

from duraagent.harness.extensions.api import (
    Extension,
    ExtensionConfigurationError,
    ExtensionRegistry,
    ExtensionSpec,
    typed_value,
)

pytestmark = pytest.mark.acceptance


@dataclass(frozen=True)
class Nested:
    enabled: bool = True
    count: int = 2


@dataclass(frozen=True)
class Settings:
    required: str
    count: int = 3
    nested: Nested = field(default_factory=Nested)
    labels: list[str] = field(default_factory=list)
    options: dict[str, int] = field(default_factory=dict)
    optional: str | None = "default"


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"required": None},
        {"required": "ok", "unknown": 1},
        {"required": "ok", "count": True},
        {"required": "ok", "count": 1.0},
        {"required": "ok", "labels": ["ok", 1]},
        {"required": "ok", "nested": {"enabled": 1}},
        {"required": "ok", "nested": {"unknown": 1}},
        {"required": "ok", "options": {"value": False}},
        {"required": "ok", "optional": float("nan")},
        {"required": "ok", "options": {"value": float("inf")}},
    ],
)
@pytest.mark.requirement("EXT-001")
def test_invalid_typed_configuration_is_rejected_before_factory(data):
    """Given invalid settings, when resolving, then no extension factory is invoked."""
    built = []
    registry = ExtensionRegistry()
    registry.register("test", "1", Settings, lambda settings: built.append(settings))
    with pytest.raises(ValueError):
        registry.resolve(ExtensionSpec(id="test", version="1", config=data))
    assert built == []


@pytest.mark.requirement("EXT-001")
def test_nested_defaults_and_explicit_empty_values_remain_distinct_and_detached():
    """Given explicit values, when validated, then retain them without mutating inputs."""
    data = {
        "required": "",
        "nested": {"enabled": False},
        "labels": [],
        "options": {},
        "optional": None,
    }
    value = typed_value(Settings, data)
    assert value.required == "" and value.optional is None and value.count == 3
    assert value.nested == Nested(enabled=False, count=2)
    data["labels"].append("later")
    assert value.labels == []


@pytest.mark.requirement("EXT-001")
def test_nonfinite_schema_defaults_are_rejected():
    """Given a nonfinite default, when validating, then reject the effective JSON."""

    @dataclass(frozen=True)
    class Invalid:
        number: float = float("nan")

    with pytest.raises(ValueError):
        typed_value(Invalid, {})


@pytest.mark.requirement("EXT-001")
def test_all_declarations_are_validated_before_any_factory():
    """Given one invalid declaration, when resolving a group, then no factory executes."""
    built = []

    async def forward(context, call_next):
        return await call_next(context)

    def factory(settings):
        built.append(settings)
        return Extension(id="first", version="1", run=(forward,))

    registry = ExtensionRegistry()
    registry.register("first", "1", Settings, factory)
    registry.register("second", "1", Settings, factory)
    with pytest.raises(ValueError):
        registry.resolve_all(
            (
                ExtensionSpec(id="first", version="1", config={"required": "ok"}),
                ExtensionSpec(id="second", version="1"),
            )
        )
    assert built == []


@pytest.mark.parametrize(
    "failure_type", [ValueError, LookupError, TypeError, asyncio.CancelledError]
)
@pytest.mark.requirement("EXT-001", "EXT-003")
def test_registry_distinguishes_second_typed_validation_from_real_factory_fault(failure_type):
    """Given a valid typed value, when the factory fails, then preserve its exact error."""
    registry = ExtensionRegistry()
    failure = failure_type("factory failure")

    @dataclass(frozen=True)
    class Config:
        fail: bool = False

        def __post_init__(self):
            if self.fail:
                raise ValueError("typed validation failed")

    def factory(config):
        raise failure

    registry.register("sample", "1", Config, factory)
    declaration = registry.configure(ExtensionSpec(id="sample", version="1"))
    with pytest.raises(failure_type) as caught:
        registry.resolve(declaration)
    assert caught.value is failure
    with pytest.raises(ExtensionConfigurationError) as caught:
        registry.resolve(replace(declaration, config={"fail": True}))
    assert isinstance(caught.value.__cause__, ValueError)
    assert str(caught.value.__cause__) == "typed validation failed"


@pytest.mark.parametrize("failure_type", [ValueError, LookupError, asyncio.CancelledError])
@pytest.mark.requirement("EXT-001")
def test_typed_dependency_revalidation_preserves_cause_and_cancellation(failure_type):
    """Given a changed typed dependency, when resolving, then classify only validation errors."""
    registry = ExtensionRegistry()
    failure = failure_type("dependency changed")
    armed = False

    @dataclass(frozen=True)
    class Config:
        def __post_init__(self):
            if armed:
                raise failure

    built = []
    registry.register("sample", "1", Config, lambda config: built.append(config))
    declaration = registry.configure(ExtensionSpec(id="sample", version="1"))
    armed = True
    with pytest.raises(
        asyncio.CancelledError
        if failure_type is asyncio.CancelledError
        else ExtensionConfigurationError
    ) as caught:
        registry.resolve(declaration)
    if failure_type is asyncio.CancelledError:
        assert caught.value is failure
    else:
        assert caught.value.__cause__ is failure
    assert built == []
