"""Focused tests for the independently packaged builtin extension."""

import pytest

from duraagent.harness.domain import ModelCallRequestEvent, ToolCallRequestEvent
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.runtime import CallContext, Continue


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


async def test_inquiry_prepares_external_assignment_with_answer_schema():
    (inquiry,) = builtin().tools
    terms = await inquiry.prepare(inquiry.arguments_type(prompt="Which file?"))
    assert terms.arguments == {"prompt": "Which file?"}
    assert terms.result_schema == {
        "type": "object",
        "properties": {"answer": {}},
        "required": ["answer"],
        "additionalProperties": False,
    }


@pytest.mark.parametrize("names", [(), ("delete",)])
@pytest.mark.parametrize("tool_name", ["inquire", "read"])
async def test_approval_is_opt_in_and_does_not_intercept_its_inquiry(names, tool_name):
    (approval,) = builtin(require_approval=names).tool_call.interceptors
    context = CallContext(
        session_id="session",
        request=ToolCallRequestEvent(session_id="session", name=tool_name, arguments={}),
    )
    assert await approval.intercept(context) == Continue()


@pytest.mark.parametrize("names", [("inquire",), ("delete", "inquire"), ("",), (" ",), "delete"])
def test_builtin_rejects_recursive_or_invalid_approval_configuration(names):
    with pytest.raises(ValueError):
        builtin(require_approval=names)


async def test_tool_approval_rejects_model_context():
    (approval,) = builtin(require_approval=("delete",)).tool_call.interceptors
    context = CallContext(
        session_id="session",
        request=ModelCallRequestEvent(session_id="session"),
    )
    with pytest.raises(ValueError, match="requires a Tool Call"):
        await approval.intercept(context)
