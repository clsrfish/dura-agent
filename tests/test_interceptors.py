import json
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime, timedelta

import pytest
from execution_helpers import tool_call_request, wait_for_child
from pydantic import TypeAdapter, ValidationError

from dura_agent.core.execution import (
    BeforeInterception,
    Continue,
    InterceptorDecision,
    Reject,
    Wait,
)
from dura_agent.core.session.call import Call
from dura_agent.core.session.events import (
    EVENT_ADAPTER,
    ModelCallRequestedEvent,
    ToolCallFinishedEvent,
)
from dura_agent.core.tools import ToolDispatch
from dura_agent.extensions.builtin.hitl import (
    ApprovalConfig,
    ApprovalInterceptor,
    AskUserTool,
    InputConfig,
)
from dura_agent.extensions.builtin.hitl.approval import PermissionAnswer
from dura_agent.extensions.builtin.tool_budget import (
    ToolCallBudgetConfig,
    ToolCallBudgetInterceptor,
)
from dura_agent.runtime.tools import BoundTool


def context(name="deploy"):
    return BeforeInterception(
        session_id="session",
        operation=tool_call_request(session_id="session", name=name),
        source_id="hitl.approval",
        source_version="1",
    )


def completed_child(suspended, value, outcome="succeeded"):
    request = suspended.children[0]
    parent = tool_call_request(event_id="parent", name="deploy")
    requested = request.request.model_copy(
        update={
            "parent_event_id": parent.event_id,
            "child_key": request.key,
            "source_id": "hitl.approval",
        }
    )
    return Call(
        requested=requested,
        history=(
            parent,
            requested,
            ToolCallFinishedEvent(
                session_id="session",
                tool_call_id=request.request.operation_id,
                outcome=outcome,
                result=value,
            ),
        ),
    )


def with_request(child, request):
    return Call(
        request, tuple(request if event == child.requested else event for event in child.history)
    )


async def test_tool_budget_is_stateless_and_uses_readonly_context():
    interceptor = ToolCallBudgetInterceptor(config=ToolCallBudgetConfig(limit=1))
    assert interceptor.binding == {"limit": 1}
    assert isinstance(await interceptor.intercept(context()), Continue)
    exhausted = replace(context(), tool_calls_completed=1)
    assert await interceptor.intercept(exhausted) == Reject(
        reason="tool call budget exceeded: limit=1, used=1"
    )
    assert isinstance(await interceptor.intercept(context()), Continue)
    with pytest.raises(FrozenInstanceError):
        exhausted.tool_calls_completed = 0
    with pytest.raises(ValidationError):
        ToolCallBudgetConfig(limit=-1)
    assert isinstance(
        await ToolCallBudgetInterceptor(config=ToolCallBudgetConfig(limit=0)).intercept(context()),
        Reject,
    )


async def test_permissions_allow_unrestricted_tools():
    interceptor = ApprovalInterceptor(config=ApprovalConfig(denied_tools=("deploy",)))
    assert isinstance(await interceptor.intercept(context("read")), Continue)


async def test_deny_precedes_approval():
    interceptor = ApprovalInterceptor(
        config=ApprovalConfig(denied_tools=("deploy",), approval_tools=("deploy",))
    )
    assert isinstance(await interceptor.intercept(context()), Reject)


@pytest.mark.parametrize("approved", [True, False])
async def test_permission_uses_a_serializable_child_and_boolean_tool_answer(approved):
    interceptor = ApprovalInterceptor(config=ApprovalConfig(approval_tools=("deploy",)))
    original = context()
    suspended = await interceptor.intercept(original)
    assert isinstance(suspended, Wait)
    assert suspended.events == ()
    question = suspended.children[0].request
    assert question.name == "ask_user"
    assert EVENT_ADAPTER.validate_json(question.model_dump_json()) == question
    child = completed_child(suspended, {"approved": approved})
    decision = await interceptor.intercept(replace(original, children=(child,)))
    assert isinstance(decision, Continue if approved else Reject)
    assert original.operation.name == "deploy"


@pytest.mark.parametrize("value", ["yes", 1, None, float("nan"), [], {}])
def test_permission_answer_is_strict(value):
    with pytest.raises(ValidationError):
        PermissionAnswer.model_validate({"approved": value}, strict=True)


@pytest.mark.parametrize("outcome", ["failed", "unknown"])
async def test_unsuccessful_child_never_grants_permission(outcome):
    interceptor = ApprovalInterceptor(config=ApprovalConfig(approval_tools=("deploy",)))
    original = context()
    suspended = await interceptor.intercept(original)
    decision = await interceptor.intercept(
        replace(
            original,
            children=(completed_child(suspended, {"approved": True}, outcome),),
        )
    )
    assert isinstance(decision, Reject)


@pytest.mark.parametrize("kind,name", [("tool", "another_tool"), ("model", "ask_user")])
async def test_permission_requires_a_question_tool(kind, name):
    interceptor = ApprovalInterceptor(config=ApprovalConfig(approval_tools=("deploy",)))
    original = context()
    suspended = await interceptor.intercept(original)
    child = completed_child(suspended, {"approved": True})
    invalid = with_request(
        child,
        (
            ModelCallRequestedEvent(
                session_id=original.session_id,
                operation_id=child.requested.operation_id,
                parent_event_id=child.requested.parent_event_id,
                child_key="permission",
                source_id="hitl.approval",
            )
            if kind == "model"
            else child.requested.model_copy(update={"name": name})
        ),
    )
    with pytest.raises(ValueError, match="ask_user child tool"):
        await interceptor.intercept(replace(original, children=(invalid,)))


@pytest.mark.parametrize("field", ["source_id", "key"])
async def test_permission_does_not_reuse_a_foreign_child(field):
    policy = ApprovalInterceptor(config=ApprovalConfig(approval_tools=("deploy",)))
    original = context()
    waiting = await policy.intercept(original)
    child = completed_child(waiting, {"approved": True})
    foreign = with_request(
        child,
        child.requested.model_copy(
            update={
                "source_id" if field == "source_id" else "child_key": "another"
                if field == "source_id"
                else "unrelated"
            }
        ),
    )
    decision = await policy.intercept(replace(original, children=(foreign,)))
    assert isinstance(decision, Wait)
    assert decision.children[0].request.operation_id != child.requested.operation_id


async def test_existing_inquiry_is_checked_before_policy_without_creating_another():
    policy = ApprovalInterceptor(config=ApprovalConfig(approval_tools=("deploy",)))
    original = context()
    waiting = await policy.intercept(original)
    completed = completed_child(waiting, {"approved": True})
    pending = Call(completed.requested, completed.history[:-1])
    still_waiting = await policy.intercept(replace(original, children=(pending,)))
    assert still_waiting == Wait(dependencies=waiting.dependencies)
    changed_policy = ApprovalInterceptor(config=ApprovalConfig(denied_tools=("deploy",)))
    for approved in (True, False):
        decision = await changed_policy.intercept(
            replace(
                original,
                children=(completed_child(waiting, {"approved": approved}),),
            )
        )
        assert isinstance(decision, Continue if approved else Reject)


async def test_only_the_policy_own_child_avoids_recursive_permission():
    interceptor = ApprovalInterceptor(config=ApprovalConfig(approval_tools=("ask_user",)))
    original = context("ask_user")
    parent = tool_call_request(operation_id="parent", name="ask_user")
    question = original.operation.model_copy(
        update={
            "parent_event_id": parent.event_id,
            "child_key": "permission",
            "source_id": interceptor.id,
        }
    )
    assert isinstance(await interceptor.intercept(original), Wait)
    own_child = replace(original, operation=question, parent=parent)
    assert isinstance(await interceptor.intercept(own_child), Continue)
    foreign = replace(own_child, operation=question.model_copy(update={"source_id": "another"}))
    assert isinstance(await interceptor.intercept(foreign), Wait)
    denied = ApprovalInterceptor(config=ApprovalConfig(denied_tools=("ask_user",)))
    assert isinstance(await denied.intercept(own_child), Reject)
    model_parent = ModelCallRequestedEvent(session_id="session", event_id=parent.event_id)
    assert isinstance(await interceptor.intercept(replace(own_child, parent=model_parent)), Wait)


def test_expired_tool_request_rejects_response():
    request = ToolDispatch(arguments={}, expires_at=datetime.now(UTC) - timedelta(seconds=1))
    with pytest.raises(ValueError, match="expired"):
        request.validate_result("reply", received_at=datetime.now(UTC))


def test_receipt_validation_uses_acceptance_time_not_replay_time():
    expires_at = datetime.now(UTC) - timedelta(hours=1)
    request = ToolDispatch(arguments={}, expires_at=expires_at)
    request.validate_result("reply", received_at=expires_at - timedelta(seconds=1))
    with pytest.raises(ValueError, match="expired"):
        request.validate_result("reply", received_at=expires_at)


def test_future_expiry_and_local_schema_references():
    request = ToolDispatch(
        arguments={},
        result_schema={"$defs": {"reply": {"type": "string"}}, "$ref": "#/$defs/reply"},
        expires_at=datetime.now(UTC) + timedelta(hours=1),
    )
    request.validate_result("reply", received_at=datetime.now(UTC))


@pytest.mark.parametrize(
    "reference",
    ["https://example.invalid/schema", "http://example.invalid/schema", "file:///schema"],
)
def test_external_schema_reference_fails_closed_without_fetching(reference):
    request = ToolDispatch(arguments={}, result_schema={"$ref": reference})
    with pytest.raises(ValueError, match="schema"):
        request.validate_result("reply", received_at=datetime.now(UTC))


def test_validation_rejects_naive_receipt_time():
    with pytest.raises(ValueError, match="timezone-aware"):
        ToolDispatch(arguments={}).validate_result("reply", received_at=datetime(2025, 1, 1))


def test_invalid_schema_rejected_at_configuration():
    with pytest.raises(ValueError, match="schema"):
        ToolDispatch(arguments={}, result_schema={"type": "invalid"})


@pytest.mark.parametrize("model", [ApprovalConfig, InputConfig])
def test_single_human_policies_reject_obsolete_actor_configuration(model):
    with pytest.raises(ValidationError, match="extra"):
        model.model_validate({"allowed_actors": ["operator"]})


def test_decisions_are_serializable_without_replacing_parent_operations():
    adapter = TypeAdapter(InterceptorDecision)
    for decision in (
        Continue(),
        Reject(reason="Not permitted"),
        wait_for_child(key="question", operation=tool_call_request(name="ask_user")),
    ):
        assert adapter.validate_json(adapter.dump_json(decision)) == decision
    with pytest.raises(ValidationError):
        Continue.model_validate({"operation": tool_call_request(name="other")})
    with pytest.raises(FrozenInstanceError):
        context().session_id = "other"


def test_permission_binding_pins_immutable_rules_without_human_identity():
    tools = ["deploy"]
    config = ApprovalConfig.model_validate({"approval_tools": tools}, strict=True)
    interceptor = ApprovalInterceptor(config=config)
    tools.append("delete")
    assert config.approval_tools == ("deploy",)
    binding = interceptor.binding
    assert binding == {"denied_tools": [], "approval_tools": ["deploy"]}
    assert json.loads(json.dumps(binding)) == binding
    binding["approval_tools"].append("other")
    assert interceptor.binding["approval_tools"] == ["deploy"]
    with pytest.raises(ValidationError, match="frozen"):
        config.approval_tools = ()


@pytest.mark.parametrize("field", ["denied_tools", "approval_tools"])
@pytest.mark.parametrize("value", [[1], [True], [None], "owner", {"owner": True}])
def test_approval_config_array_normalization_preserves_strict_validation(field, value):
    with pytest.raises(ValidationError):
        ApprovalConfig.model_validate({field: value}, strict=True)


def test_budget_configuration_is_the_only_source_of_limit_and_binding():
    config = ToolCallBudgetConfig(limit=2)
    interceptor = ToolCallBudgetInterceptor(config=config)
    assert interceptor.config is config
    binding = interceptor.binding
    binding["limit"] = 99
    assert interceptor.binding == {"limit": 2}
    with pytest.raises(ValidationError, match="frozen"):
        config.limit = 99


def test_hitl_binding_is_a_detached_configuration_snapshot():
    config = InputConfig(timeout_seconds=60)
    declared = AskUserTool(config)
    tool = BoundTool(
        definition=declared.definition,
        arguments_type=declared.arguments_type,
        prepare=declared.prepare,
    )
    binding = tool.definition.binding
    assert binding == {"timeout_seconds": 60}
    binding["timeout_seconds"] = 1
    assert tool.definition.binding == {"timeout_seconds": 60}
