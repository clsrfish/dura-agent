"""Extension contributions validate declared capabilities and durable bindings."""

import pytest

from duraagent.harness.extensions.api import CallContributions, Extension
from tests._support.extension_contracts import Rule, tool

pytestmark = pytest.mark.contract


@pytest.mark.requirement("EXT-002", "EXT-003")
@pytest.mark.mechanism("Extension", "BoundTool", "CallContributions", "Composition")
@pytest.mark.diagram(
    "harness/extensions/contracts.class:contributions",
    "harness/extensions/composition.activity:validate",
)
@pytest.mark.parametrize(
    "fault",
    ["empty", "call-wrapper", "run-wrapper", "event-wrapper", "unbound-tool", "unbound-policy"],
)
def test_extension_contributions_must_be_supported_and_durably_bound(fault):
    """Given unsupported or unbound durable behavior, when declared, then assembly rejects it."""
    with pytest.raises(TypeError if "wrapper" in fault else ValueError):
        if fault == "call-wrapper":
            CallContributions(wrappers=(None,))
        else:
            fields = {
                "empty": {},
                "run-wrapper": {"run": (None,)},
                "event-wrapper": {"event_commit": (None,)},
                "unbound-tool": {"tools": (tool(),), "bind_to_session": False},
                "unbound-policy": {
                    "model_call": CallContributions(interceptors=(Rule(),)),
                    "bind_to_session": False,
                },
            }[fault]
            Extension(id="feature", version="1", **fields)
