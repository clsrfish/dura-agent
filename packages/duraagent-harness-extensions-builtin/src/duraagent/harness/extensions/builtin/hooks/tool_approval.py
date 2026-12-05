"""Before interceptor deriving an inquiry for configured tool approvals."""

import fnmatch
import json
from dataclasses import dataclass, field
from typing import Literal

from duraagent.harness.domain import Session, ToolCallRequestEvent, ToolResponse, ToolResultEvent
from duraagent.harness.extensions.api import Json
from duraagent.harness.runtime import Await, Continue, ExecutionPoint, ModelResponse, Reject

ApprovalAction = Literal["allow", "ask", "deny"]
_VALID_ACTIONS = frozenset({"allow", "ask", "deny"})


@dataclass(frozen=True, kw_only=True)
class ApprovalRule:
    """Declarative rule matching a tool name glob and optional argument globs."""

    action: ApprovalAction
    tool: str
    match: dict[str, str] = field(default_factory=dict)
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.action not in _VALID_ACTIONS:
            raise ValueError(
                f"Approval rule action must be one of allow, ask, deny; got {self.action!r}"
            )
        if not isinstance(self.tool, str) or not self.tool.strip():
            raise ValueError("Approval rule tool pattern must be a non-empty string")
        if self.tool.strip() == "inquire":
            raise ValueError("Approval rules cannot target the inquire tool")
        if not isinstance(self.match, dict) or any(
            not isinstance(k, str) or not k.strip() or not isinstance(v, str)
            for k, v in self.match.items()
        ):
            raise ValueError(
                "Approval rule match must map non-empty argument names to string patterns"
            )
        if self.reason is not None and (
            not isinstance(self.reason, str) or not self.reason.strip()
        ):
            raise ValueError("Approval rule reason must be a non-empty string when provided")

    def matches(self, tool_name: str, arguments: dict[str, Json]) -> bool:
        if not fnmatch.fnmatchcase(tool_name, self.tool):
            return False
        for arg_name, pattern in self.match.items():
            if arg_name not in arguments:
                return False
            raw_value = arguments[arg_name]
            value_str = (
                raw_value if isinstance(raw_value, str) else json.dumps(raw_value, sort_keys=True)
            )
            if not fnmatch.fnmatchcase(value_str, pattern):
                return False
        return True

    def to_json(self) -> dict[str, Json]:
        payload: dict[str, Json] = {"action": self.action, "tool": self.tool}
        if self.match:
            payload["match"] = dict(self.match)
        if self.reason is not None:
            payload["reason"] = self.reason
        return payload

    @classmethod
    def from_json(cls, data: object) -> ApprovalRule:
        if isinstance(data, cls):
            return data
        if not isinstance(data, dict):
            raise ValueError("Approval rule must be a mapping")
        unknown = set(data) - {"action", "tool", "match", "reason"}
        if unknown:
            raise ValueError(
                f"Unknown approval rule keys: {', '.join(sorted(str(k) for k in unknown))}"
            )
        action = data.get("action")
        tool = data.get("tool")
        match = data.get("match", {})
        reason = data.get("reason")
        if not isinstance(action, str) or action not in _VALID_ACTIONS:
            raise ValueError(
                f"Approval rule action must be one of allow, ask, deny; got {action!r}"
            )
        if not isinstance(tool, str):
            raise ValueError("Approval rule tool pattern must be a string")
        if not isinstance(match, dict):
            raise ValueError("Approval rule match must be a mapping")
        return cls(
            action=action,  # type: ignore[arg-type]
            tool=tool,
            match=dict(match),
            reason=reason if isinstance(reason, str) else (None if reason is None else str(reason)),
        )


def _session_allowed_tools(session: Session) -> frozenset[str]:
    """Return tool names durably granted session-scoped approval in session history."""
    tool_by_call_id: dict[str, str] = {}
    approval_target_tool: dict[str, str] = {}
    allowed: set[str] = set()

    for event in session.history:
        if isinstance(event, ToolCallRequestEvent):
            tool_by_call_id[event.call_id] = event.name
            if (
                event.name == "inquire"
                and event.origin is not None
                and event.origin.call_id in tool_by_call_id
            ):
                approval_target_tool[event.call_id] = tool_by_call_id[event.origin.call_id]
        elif (
            isinstance(event, ToolResultEvent)
            and event.outcome == "succeeded"
            and event.call_id in approval_target_tool
            and isinstance(event.result, dict)
            and event.result.get("answer") == "allow_session"
        ):
            allowed.add(approval_target_tool[event.call_id])

    return frozenset(allowed)


class ToolApproval:
    id = "tool-approval"
    version = "1"
    phases: tuple[str, ...] = ("before",)

    def __init__(
        self,
        require_approval: tuple[str, ...],
        *,
        default_action: ApprovalAction = "allow",
        rules: tuple[ApprovalRule, ...] = (),
    ) -> None:
        self._require_approval = require_approval
        self._default_action: ApprovalAction = default_action
        self._rules = rules
        binding: dict[str, Json] = {"require_approval": list(require_approval)}
        if default_action != "allow":
            binding["default_action"] = default_action
        if rules:
            binding["rules"] = [rule.to_json() for rule in rules]
        self.binding: dict[str, Json] = binding

    def _evaluate_policy(
        self, tool_name: str, arguments: dict[str, Json]
    ) -> tuple[ApprovalAction, str | None]:
        for rule in self._rules:
            if rule.matches(tool_name, arguments):
                return rule.action, rule.reason
        if tool_name in self._require_approval:
            return "ask", None
        return self._default_action, None

    async def intercept(
        self,
        session: Session,
        call_id: str,
        point: ExecutionPoint,
        *,
        report: ModelResponse | ToolResponse | None = None,
    ) -> Continue | Reject | Await:
        call = session.call(call_id)
        request = call.request
        if not isinstance(request, ToolCallRequestEvent):
            raise ValueError("Tool approval requires a Tool Call")
        if request.name == "inquire":
            return Continue()

        action, deny_reason = self._evaluate_policy(request.name, request.arguments)
        if action == "allow":
            return Continue()
        if action == "deny":
            return Reject(
                reason=deny_reason or f"Tool {request.name!r} is denied by approval policy"
            )

        if request.name in _session_allowed_tools(session):
            return Continue()

        inquiry_request = session.derive_call(
            call_id,
            ToolCallRequestEvent(
                session_id=session.session_id,
                name="inquire",
                arguments={
                    "prompt": (
                        f"Allow tool {request.name!r} with arguments "
                        f"{json.dumps(request.arguments, sort_keys=True)}? "
                        'Answer with true, false, or "allow_session".'
                    )
                },
            ),
            key="approval",
            point=point.point,
        )
        inquiry = next(
            (
                item
                for item in call.received(point.point)
                if item.request.call_id == inquiry_request.call_id
            ),
            None,
        )
        if inquiry is None or inquiry.result is None:
            return Await(calls=(inquiry_request,))

        result = inquiry.result
        if not isinstance(result, ToolResultEvent) or result.outcome != "succeeded":
            return Reject(reason="Approval inquiry failed")
        if not isinstance(result.result, dict):
            return Reject(reason='Approval requires true, false, or "allow_session"')
        answer = result.result.get("answer")
        if answer is True or answer == "allow_session":
            return Continue()
        if answer is False:
            return Reject(reason="Tool execution was not approved")
        return Reject(reason='Approval requires true, false, or "allow_session"')
