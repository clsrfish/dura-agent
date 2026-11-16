"""Focused tests for the independently packaged builtin extension."""

import pytest

from duraagent.harness.extensions.builtin import builtin


def test_builtin_binds_approval_configuration_and_external_inquiry():
    extension = builtin(require_approval=("delete",))
    assert extension.id == "builtin"
    assert extension.config == {"require_approval": ["delete"]}
    (approval,) = extension.tool_call.interceptors
    assert approval.phases == ("before",)
    assert approval.binding == extension.config
    assert extension.model_call.interceptors == ()
    (inquiry,) = extension.tools
    assert inquiry.definition.name == "inquire"
    assert inquiry.handler is None
    assert inquiry.definition.input_schema == {
        "type": "object",
        "properties": {"prompt": {"type": "string"}},
        "required": ["prompt"],
        "additionalProperties": False,
    }


@pytest.mark.parametrize("names", [("inquire",), ("delete", "inquire"), ("",), (" ",), "delete"])
def test_builtin_rejects_recursive_or_invalid_approval_configuration(names):
    with pytest.raises(ValueError):
        builtin(require_approval=names)


@pytest.mark.contract
@pytest.mark.requirement("EXT-007")
def test_builtin_rejects_recursive_inquiry_approval_configuration():
    """Given inquiry itself in approval selection, when building builtin, then reject recursion."""
    from duraagent.harness.extensions.builtin import builtin

    with pytest.raises(ValueError):
        builtin(require_approval=("inquire",))
