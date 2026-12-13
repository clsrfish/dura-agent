"""Focused tests for the independently packaged builtin extension."""

from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

import pytest

from duraagent.harness.domain import (
    CallStartedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelToolCall,
    Session,
    SessionCreatedEvent,
    ToolCallRequestEvent,
    ToolResultEvent,
)
from duraagent.harness.domain.value_objects import (
    InterceptorBinding,
    SessionBinding,
    ToolResultSpec,
)
from duraagent.harness.extensions.builtin import ApprovalRule, builtin
from duraagent.harness.runtime import Await, Continue, ExecutionPoint, Reject
from tests._support.spec import spec


@runtime_checkable
class _BeforeInterceptor(Protocol):
    async def intercept(
        self,
        session: Session,
        call_id: str,
        point: ExecutionPoint,
        *,
        report: object = None,
    ) -> object: ...


def approval_point():
    return ExecutionPoint(
        origin_id="tool-approval",
        origin_version="1",
        hook="tool_call",
        phase="before",
        point="tool-approval",
    )


def _session_with_tool_call(tool_name: str, arguments: dict | None = None):
    binding = SessionBinding(
        interceptors=(
            InterceptorBinding(
                hook="tool_call",
                id="tool-approval",
                version="1",
                phases=("before",),
            ),
        )
    )
    session = Session(
        (
            SessionCreatedEvent(session_id="session", binding=binding),
            ModelCallRequestEvent(session_id="session", call_id="model"),
            CallStartedEvent(session_id="session", call_id="model"),
            ModelResultEvent(
                session_id="session",
                call_id="model",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="proposal",
                        name=tool_name,
                        arguments=arguments or {},
                    ),
                ),
            ),
        )
    )
    request = session.next_request()
    assert request is not None
    return session.accept(request), request


@spec(
    given="an unselected tool or inquire call",
    when="intercepted",
    then="continue without asking",
)
@pytest.mark.parametrize("names", [(), ("delete",)])
@pytest.mark.parametrize("tool_name", ["inquire", "read"])
async def test_approval_is_opt_in_and_does_not_intercept_its_inquiry(names, tool_name):
    (approval,) = builtin(require_approval=names).tool_call
    assert isinstance(approval, _BeforeInterceptor)
    session, request = _session_with_tool_call(tool_name)
    assert await approval.intercept(session, request.call_id, approval_point()) == Continue()


@spec(
    given="a model call request",
    when="tool approval runs",
    then="raise ValueError",
)
async def test_tool_approval_rejects_model_call():
    (approval,) = builtin(require_approval=("delete",)).tool_call
    assert isinstance(approval, _BeforeInterceptor)
    request = ModelCallRequestEvent(session_id="session")
    session = Session((SessionCreatedEvent(session_id="session"), request))
    with pytest.raises(ValueError, match="requires a Tool Call"):
        await approval.intercept(session, request.call_id, approval_point())


@spec(
    given="ordered approval rules",
    when="tools are intercepted",
    then="deny, allow, or inquire",
)
async def test_declarative_rules_match_tool_globs_and_arguments_in_order():
    ext = builtin(
        default_action="ask",
        rules=(
            ApprovalRule(
                action="deny",
                tool="run_shell",
                match={"command": "rm -rf*"},
                reason="Destructive command blocked",
            ),
            ApprovalRule(action="allow", tool="run_shell", match={"command": "git status*"}),
            ApprovalRule(action="allow", tool="read_*"),
        ),
    )
    (approval,) = ext.tool_call
    assert isinstance(approval, _BeforeInterceptor)

    # Explicit deny with custom reason
    s1, r1 = _session_with_tool_call("run_shell", {"command": "rm -rf /tmp/foo"})
    res1 = await approval.intercept(s1, r1.call_id, approval_point())
    assert res1 == Reject(reason="Destructive command blocked")

    # Explicit allow via argument glob
    s2, r2 = _session_with_tool_call("run_shell", {"command": "git status --short"})
    assert await approval.intercept(s2, r2.call_id, approval_point()) == Continue()

    # Tool name glob allow
    s3, r3 = _session_with_tool_call("read_file", {"path": "README.md"})
    assert await approval.intercept(s3, r3.call_id, approval_point()) == Continue()

    # Fallback default_action="ask" derives inquiry
    s4, r4 = _session_with_tool_call("write_file", {"path": "foo.txt"})
    res4 = await approval.intercept(s4, r4.call_id, approval_point())
    assert isinstance(res4, Await)
    assert len(res4.calls) == 1
    inquiry = res4.calls[0]
    assert isinstance(inquiry, ToolCallRequestEvent)
    assert inquiry.name == "inquire"


def _complete_tool_call(session: Session, call_id: str, result: dict) -> Session:
    session = session.accept(
        CallStartedEvent(session_id="session", call_id=call_id, result_spec=ToolResultSpec())
    )
    return session.accept(
        ToolResultEvent(
            session_id="session",
            call_id=call_id,
            outcome="succeeded",
            result=result,
            received_at=datetime.now(UTC),
        )
    )


@spec(
    given="allow_session in history",
    when="replayed",
    then="allow tool but still enforce deny",
)
async def test_allow_session_answer_is_durable_in_history_and_cannot_bypass_deny():
    ext = builtin(
        require_approval=("run_shell",),
        rules=(
            ApprovalRule(
                action="deny", tool="run_shell", match={"command": "sudo *"}, reason="No sudo"
            ),
        ),
    )
    (approval,) = ext.tool_call
    assert isinstance(approval, _BeforeInterceptor)

    # First call asks for approval
    session, req1 = _session_with_tool_call("run_shell", {"command": "echo hi"})
    decision1 = await approval.intercept(session, req1.call_id, approval_point())
    assert isinstance(decision1, Await)
    inquiry_req = decision1.calls[0]

    # User answers "allow_session"
    session = session.accept(inquiry_req)
    session = _complete_tool_call(session, inquiry_req.call_id, {"answer": "allow_session"})
    assert await approval.intercept(session, req1.call_id, approval_point()) == Continue()

    # Complete first tool call and model proposes a second run_shell call
    session = _complete_tool_call(session, req1.call_id, {"stdout": "hi"})
    session = session.accept(ModelCallRequestEvent(session_id="session", call_id="model-2"))
    session = session.accept(CallStartedEvent(session_id="session", call_id="model-2"))
    session = session.accept(
        ModelResultEvent(
            session_id="session",
            call_id="model-2",
            content="",
            tool_calls=(
                ModelToolCall(tool_call_id="p2", name="run_shell", arguments={"command": "ls"}),
                ModelToolCall(
                    tool_call_id="p3", name="run_shell", arguments={"command": "sudo rm"}
                ),
            ),
        )
    )

    # Reconstruct session from history (simulating crash recovery / replay)
    replayed = Session(session.history)
    req2 = replayed.next_request()
    assert req2 is not None
    replayed = replayed.accept(req2)
    # Second run_shell call is automatically allowed without prompting again
    assert await approval.intercept(replayed, req2.call_id, approval_point()) == Continue()

    # Explicit deny rule still blocks even after allow_session
    replayed = _complete_tool_call(replayed, req2.call_id, {})
    req3 = replayed.next_request()
    assert req3 is not None
    replayed = replayed.accept(req3)
    assert await approval.intercept(replayed, req3.call_id, approval_point()) == Reject(
        reason="No sudo"
    )


@spec(
    given="invalid approval rules",
    when="parsing ApprovalRule.from_json",
    then="raise ValueError",
)
@pytest.mark.parametrize(
    "bad_rule",
    [
        {"action": "maybe", "tool": "run_shell"},
        {"action": "ask", "tool": ""},
        {"action": "ask", "tool": "inquire"},
        {"action": "allow", "tool": "run_shell", "match": {"command": 123}},
        {"action": "deny", "tool": "run_shell", "extra": True},
    ],
)
def test_approval_rule_rejects_invalid_definitions(bad_rule):
    with pytest.raises(ValueError):
        ApprovalRule.from_json(bad_rule)
