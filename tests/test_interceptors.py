import json
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import JsonValue, TypeAdapter, ValidationError

from dura_agent.core.execution import (
    Continue,
    InterceptorContext,
    InterceptorDecision,
    Reject,
    Suspend,
)
from dura_agent.core.interaction import InputRequest, InputResponse, validate_response
from dura_agent.core.operations import Operation
from dura_agent.core.tools import BoundTool
from dura_agent.extensions.builtin.hitl import (
    ApprovalConfig,
    ApprovalInterceptor,
    AskUserTool,
    InputConfig,
)
from dura_agent.extensions.builtin.tool_budget import (
    ToolCallBudgetConfig,
    ToolCallBudgetInterceptor,
)


def context(name: str = "deploy") -> InterceptorContext:
    return InterceptorContext(session_id="session", operation=Operation(kind="tool", name=name))


async def test_tool_budget_is_stateless_and_uses_readonly_context() -> None:
    interceptor = ToolCallBudgetInterceptor(config=ToolCallBudgetConfig(limit=1))
    assert interceptor.binding == {"limit": 1}
    assert (interceptor.id, interceptor.version) == ("tool_call_budget", "1")
    assert isinstance(await interceptor.intercept(context()), Continue)
    exhausted = replace(context(), tool_calls_completed=1)
    assert await interceptor.intercept(exhausted) == Reject(
        reason="tool call budget exceeded: limit=1, used=1"
    )
    assert isinstance(await interceptor.intercept(context()), Continue)
    with pytest.raises(FrozenInstanceError):
        exhausted.tool_calls_completed = 0  # type: ignore[misc]
    with pytest.raises(ValidationError):
        ToolCallBudgetInterceptor(config=ToolCallBudgetConfig(limit=-1))
    assert isinstance(
        await ToolCallBudgetInterceptor(config=ToolCallBudgetConfig(limit=0)).intercept(context()),
        Reject,
    )


async def test_permissions_allow_unrestricted_tools() -> None:
    interceptor = ApprovalInterceptor(config=ApprovalConfig(denied_tools=("deploy",)))
    assert isinstance(await interceptor.intercept(context("read")), Continue)


async def test_deny_precedes_approval() -> None:
    interceptor = ApprovalInterceptor(
        config=ApprovalConfig(
            denied_tools=("deploy",), approval_tools=("deploy",), allowed_actors=("owner",)
        )
    )
    decision = await interceptor.intercept(context())
    assert isinstance(decision, Reject)
    assert "denied" in decision.reason


@pytest.mark.parametrize("approved", [True, False])
async def test_permissions_round_trip_approval(approved: bool) -> None:
    interceptor = ApprovalInterceptor(
        config=ApprovalConfig(approval_tools=("deploy",), allowed_actors=("owner",))
    )
    operation_context = context()
    before = operation_context.operation.fingerprint
    suspended = await interceptor.intercept(operation_context)
    assert isinstance(suspended, Suspend)
    assert suspended.request.kind == "approval"
    assert suspended.request.input_schema == {"type": "boolean"}
    persisted_request = InputRequest.model_validate_json(suspended.request.model_dump_json())
    response = InputResponse(
        request_id=persisted_request.request_id, actor_id="owner", value=approved
    )
    resumed = await interceptor.intercept(
        replace(operation_context, request=persisted_request, response=response)
    )
    assert isinstance(resumed, Continue if approved else Reject)
    assert operation_context.operation.fingerprint == before


@pytest.mark.parametrize(
    ("actor", "request_id", "value", "message"),
    [
        ("stranger", "request", True, "actor"),
        ("owner", "another-request", True, "request_id"),
        ("owner", "request", "yes", "schema"),
        ("owner", "request", 1, "schema"),
        ("owner", "request", None, "schema"),
    ],
)
def test_invalid_approval_response(
    actor: str, request_id: str, value: JsonValue, message: str
) -> None:
    request = InputRequest(
        request_id="request",
        kind="approval",
        prompt="Approve?",
        input_schema={"type": "boolean"},
        allowed_actors=("owner",),
    )
    with pytest.raises(ValueError, match=message):
        validate_response(
            request, InputResponse(request_id=request_id, actor_id=actor, value=value)
        )


def test_expired_request_rejects_response() -> None:
    request = InputRequest(
        kind="input",
        prompt="Reply",
        input_schema={},
        expires_at=datetime.now(UTC) - timedelta(seconds=1),
    )
    with pytest.raises(ValueError, match="expired"):
        validate_response(
            request, InputResponse(request_id=request.request_id, actor_id="owner", value="reply")
        )


def test_future_expiry_and_local_schema_references() -> None:
    request = InputRequest(
        kind="input",
        prompt="Reply",
        input_schema={"$defs": {"reply": {"type": "string"}}, "$ref": "#/$defs/reply"},
        expires_at=datetime.now(UTC) + timedelta(hours=1),
    )
    validate_response(
        request, InputResponse(request_id=request.request_id, actor_id="owner", value="reply")
    )


@pytest.mark.parametrize(
    "reference",
    ["https://example.invalid/schema", "http://example.invalid/schema", "file:///schema"],
)
def test_external_schema_reference_fails_closed_without_fetching(reference: str) -> None:
    request = InputRequest(kind="input", prompt="Reply", input_schema={"$ref": reference})
    with pytest.raises(ValueError, match="schema"):
        validate_response(
            request, InputResponse(request_id=request.request_id, actor_id="owner", value="reply")
        )


async def test_resume_uses_receipt_time_not_worker_time() -> None:
    interceptor = ApprovalInterceptor(
        config=ApprovalConfig(approval_tools=("deploy",), allowed_actors=("owner",))
    )
    suspended = await interceptor.intercept(context())
    assert isinstance(suspended, Suspend)
    expires_at = datetime.now(UTC) - timedelta(hours=1)
    request = suspended.request.model_copy(update={"expires_at": expires_at})
    response = InputResponse(request_id=request.request_id, actor_id="owner", value=True)
    received_at = expires_at - timedelta(seconds=1)
    validate_response(request, response, now=received_at)
    assert isinstance(
        await interceptor.intercept(
            replace(context(), request=request, response=response, responded_at=received_at)
        ),
        Continue,
    )
    with pytest.raises(ValueError, match="expired"):
        await interceptor.intercept(
            replace(context(), request=request, response=response, responded_at=expires_at)
        )


def test_validation_rejects_naive_receipt_time() -> None:
    request = InputRequest(kind="input", prompt="Reply", input_schema={})
    response = InputResponse(request_id=request.request_id, actor_id="owner", value=True)
    with pytest.raises(ValueError, match="timezone-aware"):
        validate_response(request, response, now=datetime(2025, 1, 1))


def test_invalid_schema_rejected_at_configuration() -> None:
    with pytest.raises(ValueError, match="schema"):
        InputRequest(kind="input", prompt="Reply", input_schema={"type": "nonsense"})


def test_input_contract_validation() -> None:
    with pytest.raises(ValueError, match="allowed actors"):
        InputRequest(kind="approval", prompt="Approve?", input_schema={})
    with pytest.raises(ValueError, match="allowed actors"):
        ApprovalInterceptor(config=ApprovalConfig(approval_tools=("deploy",)))
    with pytest.raises(ValueError, match="actor"):
        InputResponse(request_id="request", actor_id=" ", value=True)
    with pytest.raises(ValueError, match="actor"):
        InputConfig(allowed_actors=[""])
    with pytest.raises(ValidationError, match="timezone"):
        InputRequest(kind="input", prompt="Reply", input_schema={}, expires_at=datetime(2025, 1, 1))
    with pytest.raises(ValueError):
        InputResponse(request_id="request", actor_id="owner", value=float("nan"))


async def test_missing_or_substituted_pending_request_cannot_approve() -> None:
    interceptor = ApprovalInterceptor(
        config=ApprovalConfig(approval_tools=("deploy",), allowed_actors=("owner",))
    )
    response = InputResponse(request_id="request", actor_id="owner", value=True)
    with pytest.raises(ValueError, match="original pending request"):
        await interceptor.intercept(replace(context(), response=response))
    request = InputRequest(request_id="request", kind="input", prompt="Reply", input_schema={})
    with pytest.raises(ValueError, match="permission policy"):
        await interceptor.intercept(replace(context(), request=request, response=response))


async def test_pending_request_is_reused_without_response() -> None:
    interceptor = ApprovalInterceptor(
        config=ApprovalConfig(approval_tools=("deploy",), allowed_actors=("owner",))
    )
    first = await interceptor.intercept(context())
    assert isinstance(first, Suspend)
    second = await interceptor.intercept(replace(context(), request=first.request))
    assert isinstance(second, Suspend)
    assert second.request.request_id == first.request.request_id


def test_decisions_are_serializable_and_do_not_replace_operations() -> None:
    adapter: TypeAdapter[Continue | Reject | Suspend] = TypeAdapter(InterceptorDecision)
    decisions: list[Continue | Reject | Suspend] = [
        Continue(),
        Reject(reason="Not permitted"),
        Suspend(request=InputRequest(kind="input", prompt="Reply", input_schema={})),
    ]
    for decision in decisions:
        assert adapter.validate_json(adapter.dump_json(decision)) == decision
    with pytest.raises(ValidationError):
        Continue.model_validate({"operation": Operation(kind="tool", name="other")})
    with pytest.raises(FrozenInstanceError):
        context().session_id = "other"  # type: ignore[misc]


def test_permission_binding_pins_rules_and_actors_without_runtime_identity() -> None:
    interceptor = ApprovalInterceptor(
        config=ApprovalConfig(
            denied_tools=("delete",), approval_tools=("deploy",), allowed_actors=("owner",)
        )
    )
    binding = interceptor.binding
    assert binding == {
        "denied_tools": ["delete"],
        "approval_tools": ["deploy"],
        "allowed_actors": ["owner"],
    }
    assert json.loads(json.dumps(binding, sort_keys=True, allow_nan=False)) == binding
    for update in (
        {"allowed_actors": ("other",)},
        {"denied_tools": ()},
        {"approval_tools": ()},
    ):
        changed = ApprovalInterceptor(config=interceptor.config.model_copy(update=update))
        assert changed.binding != binding
    actors = binding["allowed_actors"]
    assert isinstance(actors, list)
    actors.append("stranger")
    assert interceptor.config.allowed_actors == ("owner",)
    assert interceptor.binding["allowed_actors"] == ["owner"]


def test_approval_configuration_is_shared_and_immutable() -> None:
    actors = ["owner"]
    config = ApprovalConfig.model_validate(
        {"approval_tools": ["deploy"], "allowed_actors": actors}, strict=True
    )
    interceptor = ApprovalInterceptor(config=config)
    actors.append("stranger")
    assert interceptor.config is config
    assert config.allowed_actors == ("owner",)
    assert not set(ApprovalConfig.model_fields).intersection(ApprovalInterceptor.model_fields)
    with pytest.raises(ValidationError, match="frozen"):
        config.allowed_actors = ("stranger",)  # type: ignore[misc]
    with pytest.raises(ValueError, match="allowed actors"):
        ApprovalConfig(approval_tools=("deploy",))
    with pytest.raises(ValueError, match="actor"):
        ApprovalConfig(allowed_actors=("",))


@pytest.mark.parametrize("field", ["denied_tools", "approval_tools", "allowed_actors"])
@pytest.mark.parametrize("value", [[1], [True], [None], "owner", {"owner": True}])
def test_approval_config_array_normalization_preserves_strict_validation(field, value) -> None:
    with pytest.raises(ValidationError):
        ApprovalConfig.model_validate({field: value}, strict=True)


def test_budget_configuration_is_the_only_source_of_limit_and_binding() -> None:
    config = ToolCallBudgetConfig(limit=2)
    interceptor = ToolCallBudgetInterceptor(config=config)
    assert interceptor.config is config
    assert not set(ToolCallBudgetConfig.model_fields).intersection(
        ToolCallBudgetInterceptor.model_fields
    )
    binding = interceptor.binding
    binding["limit"] = 99
    assert interceptor.binding == {"limit": 2}
    with pytest.raises(ValidationError, match="frozen"):
        config.limit = 99  # type: ignore[misc]


def test_hitl_binding_is_a_detached_configuration_snapshot() -> None:
    config = InputConfig(allowed_actors=["owner"], timeout_seconds=60)
    tool = BoundTool(AskUserTool(config))
    binding = tool.definition.binding
    assert binding == {
        "allowed_actors": ["owner"],
        "timeout_seconds": 60,
    }
    assert json.loads(json.dumps(binding, sort_keys=True, allow_nan=False)) == binding
    config.allowed_actors.append("stranger")
    actors = binding["allowed_actors"]
    assert isinstance(actors, list)
    actors.append("another")
    assert tool.definition.binding["allowed_actors"] == ["owner"]
