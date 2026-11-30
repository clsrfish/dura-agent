from dataclasses import replace

import pytest

from duraagent.harness.extensions.api import CallContributions, Extension
from tests._support.extension_contracts import Rule, tool
from tests._support.model_catalog import contribution


@pytest.mark.contract
@pytest.mark.requirement("EXT-002", "EXT-003")
@pytest.mark.parametrize("field", ["provider_id", "provider_type"])
@pytest.mark.parametrize("value", ["", " ", None, 1])
def test_provider_contribution_coordinates_must_be_nonblank_text(field, value):
    """Given invalid contribution coordinates, when declared, then reject the unusable binding."""
    with pytest.raises(ValueError):
        replace(contribution(), **{field: value})


@pytest.mark.contract
@pytest.mark.requirement("EXT-002", "EXT-003")
def test_provider_capabilities_cannot_be_optional_or_missing_the_provider_port():
    """Given an incomplete or optional provider, when declared, then reject that capability."""
    with pytest.raises(TypeError, match="operations"):
        replace(contribution(), provider=object())
    with pytest.raises(TypeError, match="BoundProvider"):
        Extension(id="models", version="1", providers=(object(),))
    with pytest.raises(ValueError, match="bind"):
        Extension(id="models", version="1", providers=(contribution(),), bind_to_session=False)


@pytest.mark.contract
@pytest.mark.requirement("EXT-002", "EXT-003")
@pytest.mark.mechanism("Extension", "BoundTool", "CallContributions", "Composition")
@pytest.mark.diagram(
    "harness/extensions/contracts.class:contributions",
    "harness/extensions/composition.activity:validate",
)
@pytest.mark.parametrize(
    "fault",
    [
        "empty",
        "model-input-projector",
        "call-wrapper",
        "run-wrapper",
        "event-wrapper",
        "unbound-tool",
        "unbound-policy",
    ],
)
def test_extension_contributions_must_be_supported_and_durably_bound(fault):
    """Given unsupported or unbound durable behavior, when declared, then assembly rejects it."""
    with pytest.raises(TypeError if ("wrapper" in fault or "projector" in fault) else ValueError):
        if fault == "call-wrapper":
            CallContributions(wrappers=(None,))
        else:
            fields = {
                "empty": {},
                "model-input-projector": {"model_input": (None,)},
                "run-wrapper": {"run": (None,)},
                "event-wrapper": {"event_commit": (None,)},
                "unbound-tool": {"tools": (tool(),), "bind_to_session": False},
                "unbound-policy": {
                    "model_call": CallContributions(interceptors=(Rule(),)),
                    "bind_to_session": False,
                },
            }[fault]
            Extension(id="feature", version="1", **fields)
