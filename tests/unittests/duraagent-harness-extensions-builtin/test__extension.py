"""Builtin extension registration, capability wiring, and default policies."""

import pytest

from duraagent.harness.extensions.builtin import builtin
from tests._support.spec import spec


@spec(
    given="approval tool names",
    when="building builtin",
    then="bind approval hook and inquire",
)
def test_builtin_binds_approval_configuration_and_external_inquiry():
    extension = builtin(require_approval=("delete",))
    assert extension.id == "builtin"
    assert extension.config == {"require_approval": ["delete"]}
    (approval,) = extension.tool_call
    assert approval.phases == ("before",)
    assert approval.binding == extension.config
    assert extension.model_call == ()
    (inquiry,) = extension.tools
    assert inquiry.definition.name == "inquire"
    assert inquiry.handler is None
    assert inquiry.definition.input_schema == {
        "type": "object",
        "properties": {"prompt": {"type": "string"}},
        "required": ["prompt"],
        "additionalProperties": False,
    }


@spec(
    given="recursive or invalid approval names",
    when="building builtin",
    then="raise ValueError",
)
@pytest.mark.parametrize("names", [("inquire",), ("delete", "inquire"), ("",), (" ",), "delete"])
def test_builtin_rejects_recursive_or_invalid_approval_configuration(names):
    with pytest.raises(ValueError):
        builtin(require_approval=names)


@spec(
    given="inquiry itself in approval selection",
    when="building builtin",
    then="reject recursion",
)
@pytest.mark.contract
def test_builtin_rejects_recursive_inquiry_approval_configuration():
    from duraagent.harness.extensions.builtin import builtin

    with pytest.raises(ValueError):
        builtin(require_approval=("inquire",))
