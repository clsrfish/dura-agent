"""Tests for _registry.py."""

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
from tests._support.extension_contracts import Settings as LimitSettings
from tests._support.extension_contracts import forward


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


@pytest.mark.contract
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


@pytest.mark.contract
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


@pytest.mark.contract
@pytest.mark.requirement("EXT-001")
def test_nonfinite_schema_defaults_are_rejected():
    """Given a nonfinite default, when validating, then reject the effective JSON."""

    @dataclass(frozen=True)
    class Invalid:
        number: float = float("nan")

    with pytest.raises(ValueError):
        typed_value(Invalid, {})


@pytest.mark.contract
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


@pytest.mark.contract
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


@pytest.mark.contract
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


@pytest.mark.contract
@pytest.mark.requirement("EXT-001")
@pytest.mark.mechanism("ExtensionSpec", "ExtensionRegistry", "Extension factory")
@pytest.mark.diagram(
    "harness/extensions/contracts.class:resolution",
    "harness/extensions/composition.activity:resolve",
)
@pytest.mark.parametrize("fault", ["name", "version", "unknown-field", "wrong-type", "range"])
def test_extension_selection_and_configuration_fail_before_factory_execution(fault):
    """Given an invalid declaration, when resolving it, then no factory executes."""
    built = []

    def factory(settings):
        built.append(settings)
        return Extension(id="feature", version="1", run=(forward,))

    registry = ExtensionRegistry()
    registry.register("feature", "1", LimitSettings, factory)
    declaration = ExtensionSpec(
        id="missing" if fault == "name" else "feature",
        version="2" if fault == "version" else "1",
        config={
            "unknown-field": {"other": 1},
            "wrong-type": {"limit": "3"},
            "range": {"limit": 0},
        }.get(fault, {}),
    )
    with pytest.raises(LookupError if fault in {"name", "version"} else ValueError):
        registry.resolve(declaration)
    assert built == []
    effective = registry.resolve(ExtensionSpec(id="feature", version="1"))
    assert effective.config == {"limit": 3}
    assert len(built) == 1 and built[0].limit == 3


@pytest.mark.contract
@pytest.mark.requirement("EXT-001")
@pytest.mark.mechanism("ExtensionRegistry", "Extension factory")
@pytest.mark.parametrize(
    "fault", ["duplicate-registration", "duplicate-selection", "identity", "type"]
)
def test_extension_resolution_rejects_ambiguous_or_misrepresented_bundles(fault):
    """Given conflicting identities, when assembling a selection, then no bundle is accepted."""
    registry = ExtensionRegistry()

    def factory(settings):
        if fault == "type":
            return settings
        return Extension(
            id="wrong" if fault == "identity" else "feature", version="1", run=(forward,)
        )

    registry.register("feature", "1", LimitSettings, factory)
    declaration = ExtensionSpec(id="feature", version="1")
    with pytest.raises(TypeError if fault == "type" else ValueError):
        if fault == "duplicate-registration":
            registry.register("feature", "1", LimitSettings, factory)
        elif fault == "duplicate-selection":
            registry.resolve_all((declaration, declaration))
        else:
            registry.resolve(declaration)


@pytest.mark.contract
@pytest.mark.requirement("EXT-001")
def test_extension_defaults_are_validated_before_the_factory_runs():
    """Given an invalid typed default, when resolving configuration, then reject before factory."""

    @dataclass(frozen=True)
    class InvalidDefaults:
        limit: int = "3"

    built = []

    def factory(settings):
        built.append(settings)
        return Extension(id="feature", version="1", run=(forward,))

    registry = ExtensionRegistry()
    registry.register("feature", "1", InvalidDefaults, factory)
    with pytest.raises(ValueError):
        registry.resolve(ExtensionSpec(id="feature", version="1"))
    assert built == []
