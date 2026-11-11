"""Focused tests for the independently packaged builtin extension."""

import pytest

from duraagent.harness.domain import (
    CallStartedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelToolCall,
    Session,
    SessionCreatedEvent,
)
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.runtime import Continue, ExecutionPoint


def approval_point():
    return ExecutionPoint(
        origin_id="tool-approval",
        origin_version="1",
        hook="tool_call",
        phase="before",
        point="tool-approval",
    )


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


async def test_inquiry_prepares_only_its_answer_constraints():
    (inquiry,) = builtin().tools
    result_spec = await inquiry.prepare(inquiry.arguments_type(prompt="Which file?"))
    assert result_spec.expires_at is None
    assert result_spec.result_schema == {
        "type": "object",
        "properties": {"answer": {}},
        "required": ["answer"],
        "additionalProperties": False,
    }


@pytest.mark.parametrize("names", [(), ("delete",)])
@pytest.mark.parametrize("tool_name", ["inquire", "read"])
async def test_approval_is_opt_in_and_does_not_intercept_its_inquiry(names, tool_name):
    (approval,) = builtin(require_approval=names).tool_call.interceptors
    session = Session(
        (
            SessionCreatedEvent(session_id="session"),
            ModelCallRequestEvent(session_id="session", call_id="model"),
            CallStartedEvent(session_id="session", call_id="model"),
            ModelResultEvent(
                session_id="session",
                call_id="model",
                content="",
                tool_calls=(ModelToolCall(tool_call_id="proposal", name=tool_name, arguments={}),),
            ),
        )
    )
    request = session.next_request()
    session = session.accept(request)
    assert await approval.intercept(session, request.call_id, approval_point()) == Continue()


@pytest.mark.parametrize("names", [("inquire",), ("delete", "inquire"), ("",), (" ",), "delete"])
def test_builtin_rejects_recursive_or_invalid_approval_configuration(names):
    with pytest.raises(ValueError):
        builtin(require_approval=names)


async def test_tool_approval_rejects_model_call():
    (approval,) = builtin(require_approval=("delete",)).tool_call.interceptors
    request = ModelCallRequestEvent(session_id="session")
    session = Session((SessionCreatedEvent(session_id="session"), request))
    with pytest.raises(ValueError, match="requires a Tool Call"):
        await approval.intercept(session, request.call_id, approval_point())
