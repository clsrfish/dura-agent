"""Builtin approval consumes ordinary inquiry Tool results through public APIs."""

from dataclasses import dataclass
from typing import ClassVar

import pytest

from duraagent.harness.domain import ModelToolCall, ToolCallRequestEvent, ToolResultEvent
from duraagent.harness.extensions.api import BoundTool, CallContributions, Extension, ToolDefinition
from duraagent.harness.runtime import Continue, ModelResponse
from duraagent.harness.testing import MockModelProvider


@dataclass(frozen=True)
class DeleteArguments:
    path: str


pytestmark = pytest.mark.acceptance


@pytest.mark.requirement("ARC-005", "EXT-007", "DEP-003", "DEP-005", "EXT-008", "CAL-005")
@pytest.mark.architecture("Builtin extension")
@pytest.mark.builtin("Inquiry tool", "Tool approval")
@pytest.mark.diagram(
    "architecture/packages.component:builtin",
    "extensions/builtin/tool-approval.sequence:approval",
    "extensions/builtin/tool-approval.sequence:derive",
    "extensions/builtin/tool-approval.sequence:inquiry",
    "extensions/builtin/tool-approval.sequence:resume",
    "harness/domain/call.state:rejection",
)
@pytest.mark.parametrize(
    "reply",
    [
        "allow",
        "deny",
        "inquiry-failed",
        "malformed-answer",
        "one",
        "zero",
        "null",
        "list",
        "object",
    ],
)
async def test_approval_derives_one_inquiry_and_interprets_its_result_after_restart(
    make_runtime, reply
):
    """Given guarded work, when inquiry finishes, then only the approval rule can permit effects."""
    from duraagent.harness.extensions.builtin import builtin

    effects = []
    remaining_checks = []

    class RemainingInterceptor:
        id = "remaining"
        version = "1"
        phases = ("before",)
        binding: ClassVar[dict] = {}

        async def intercept(self, session, call_id, point, *, report=None):
            if session.call(call_id).request.name == "delete":
                remaining_checks.append(call_id)
            return Continue()

    async def delete(arguments, *, session_id, call_id):
        effects.append(arguments.path)
        return "deleted"

    tool = Extension(
        id="files",
        version="1",
        tools=(
            BoundTool(
                definition=ToolDefinition(
                    name="delete",
                    input_schema={
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                        "additionalProperties": False,
                    },
                ),
                arguments_type=DeleteArguments,
                handler=delete,
            ),
        ),
    )
    extensions = (
        tool,
        builtin(require_approval=("delete",)),
        Extension(
            id="remaining",
            version="1",
            tool_call=CallContributions(interceptors=(RemainingInterceptor(),)),
        ),
    )
    first = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="delete-one", name="delete", arguments={"path": "a"}
                    ),
                ),
            )
        ]
    )
    runtime, _ = await make_runtime(first, extensions=extensions)
    await runtime.submit_message(session_id="session", content="Delete a")
    await runtime.run(session_id="session")
    waiting = await runtime.restore(session_id="session")
    original = next(
        call for call in waiting.calls.values() if getattr(call.request, "name", "") == "delete"
    )
    inquiry = next(
        call for call in waiting.calls.values() if getattr(call.request, "name", "") == "inquire"
    )
    assert original.status == "before" and original.waiting and original.start is None
    assert inquiry.request.origin.call_id == original.request.call_id
    assert inquiry.request.origin.status == "before"
    assert inquiry.start is not None and effects == []
    assert inquiry.request.name == "inquire"
    assert [call.request.call_id for call in original.received(inquiry.request.origin.point)] == [
        inquiry.request.call_id
    ]

    provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content="done")]
    )
    resumed, _ = await make_runtime(provider, extensions=extensions)
    await resumed.run(session_id="session")
    assert (await resumed.restore(session_id="session")).history == waiting.history
    await resumed.submit_tool_result(
        session_id="session",
        call_id=inquiry.request.call_id,
        outcome="failed" if reply == "inquiry-failed" else "succeeded",
        result="No answer"
        if reply == "inquiry-failed"
        else {
            "answer": {
                "allow": True,
                "deny": False,
                "malformed-answer": "yes",
                "one": 1,
                "zero": 0,
                "null": None,
                "list": [],
                "object": {},
            }[reply],
        },
    )
    await resumed.run(session_id="session")
    finished = await resumed.restore(session_id="session")
    assert effects == (["a"] if reply == "allow" else [])
    assert remaining_checks == ([original.request.call_id] if reply == "allow" else [])
    results = {
        event.call_id: event for event in finished.history if isinstance(event, ToolResultEvent)
    }
    assert results[original.request.call_id].outcome == (
        "succeeded" if reply == "allow" else "failed"
    )
    assert results[inquiry.request.call_id].outcome == (
        "failed" if reply == "inquiry-failed" else "succeeded"
    )
    assert (
        len(
            [
                event
                for event in finished.history
                if isinstance(event, ToolCallRequestEvent) and event.name == "inquire"
            ]
        )
        == 1
    )
    assert finished.quiescent and finished.calls == {}
    assert len(provider.requests) == 1
    assert not any(
        getattr(event, "call_id", None) == inquiry.request.call_id
        for event in provider.requests[0].events
    )


@pytest.mark.requirement("DEP-005", "EXT-007", "MOD-001", "RUN-007")
@pytest.mark.builtin("Inquiry tool")
@pytest.mark.diagram("extensions/builtin/tool-approval.sequence:inquiry")
@pytest.mark.parametrize(
    "fault", ["session", "call", "start-event", "schema", "missing-answer", "extra-field"]
)
async def test_model_proposed_inquiry_uses_receipts_and_returns_to_conversation(
    make_runtime, fault
):
    """Given inquiry work, when receipt identity is wrong, then reject without completion."""
    from duraagent.harness.extensions.builtin import builtin

    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="ask-one", name="inquire", arguments={"prompt": "Which file?"}
                    ),
                ),
            ),
            ModelResponse(session_id="template", call_id="template", content="done"),
        ]
    )
    runtime, _ = await make_runtime(provider, extensions=(builtin(),))
    await runtime.submit_message(session_id="session", content="Select a file")
    await runtime.run(session_id="session")
    waiting = await runtime.restore(session_id="session")
    inquiry = waiting.active_call
    fields = dict(
        session_id="session",
        call_id=inquiry.request.call_id,
        result={"answer": "a.txt"},
    )
    invalid = dict(fields)
    invalid[
        {
            "session": "session_id",
            "call": "call_id",
            "start-event": "call_id",
            "schema": "result",
            "missing-answer": "result",
            "extra-field": "result",
        }[fault]
    ] = (
        {}
        if fault == "missing-answer"
        else {"answer": "a.txt", "unexpected": True}
        if fault == "extra-field"
        else inquiry.start.event_id
        if fault == "start-event"
        else "wrong"
    )
    with pytest.raises((ValueError, KeyError)):
        await runtime.submit_tool_result(**invalid)
    assert (await runtime.restore(session_id="session")).history == waiting.history
    await runtime.submit_tool_result(**fields)
    await runtime.submit_tool_result(**fields)
    with pytest.raises(ValueError):
        await runtime.submit_tool_result(**{**fields, "result": {"answer": "different.txt"}})
    await runtime.run(session_id="session")
    finished = await runtime.restore(session_id="session")
    result = next(
        event
        for event in finished.history
        if isinstance(event, ToolResultEvent) and event.call_id == inquiry.request.call_id
    )
    assert result.result == {"answer": "a.txt"}
    assert result in provider.requests[-1].events
    assert len(provider.requests) == 2


@pytest.mark.requirement("EXT-007")
def test_builtin_rejects_recursive_inquiry_approval_configuration():
    """Given inquiry itself in approval selection, when building builtin, then reject recursion."""
    from duraagent.harness.extensions.builtin import builtin

    with pytest.raises(ValueError):
        builtin(require_approval=("inquire",))


@pytest.mark.requirement("EXT-003", "EXT-007")
async def test_builtin_approval_selection_cannot_change_when_restoring_session(make_runtime):
    """Given bound approval rules, when configuration changes, then restoration rejects it."""
    from duraagent.harness.extensions.builtin import builtin
    from duraagent.harness.runtime import SessionBindingError

    runtime, _ = await make_runtime(
        MockModelProvider([]), extensions=(builtin(require_approval=("delete",)),)
    )
    await runtime.submit_message(session_id="session", content="Work")
    resumed, _ = await make_runtime(MockModelProvider([]), extensions=(builtin(),))
    with pytest.raises(SessionBindingError):
        await resumed.run(session_id="session")
