"""Extension selection and configuration reject invalid inputs before construction."""

from dataclasses import dataclass

import pytest

from duraagent.harness.extensions.api import Extension, ExtensionRegistry, ExtensionSpec
from tests._support.extension_contracts import Settings, forward

pytestmark = pytest.mark.contract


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
    registry.register("feature", "1", Settings, factory)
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

    registry.register("feature", "1", Settings, factory)
    declaration = ExtensionSpec(id="feature", version="1")
    with pytest.raises(TypeError if fault == "type" else ValueError):
        if fault == "duplicate-registration":
            registry.register("feature", "1", Settings, factory)
        elif fault == "duplicate-selection":
            registry.resolve_all((declaration, declaration))
        else:
            registry.resolve(declaration)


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
