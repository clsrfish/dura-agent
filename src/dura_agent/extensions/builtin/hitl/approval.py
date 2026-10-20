from __future__ import annotations

import json
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

from dura_agent.core.execution import (
    Continue,
    InterceptionPhase,
    InterceptorContext,
    InterceptorDecision,
    OperationRequest,
    Reject,
    Wait,
)
from dura_agent.core.session.events import (
    ToolCallFinishedEvent,
    ToolCallRequestedEvent,
)
from dura_agent.extensions.builtin.hitl.tool import AskUserArguments


class PermissionAnswer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    approved: bool = Field(strict=True)


class ApprovalConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    denied_tools: tuple[str, ...] = ()
    approval_tools: tuple[str, ...] = ()

    @field_validator("denied_tools", "approval_tools", mode="before")
    @classmethod
    def freeze_json_arrays(cls, value: object) -> object:
        # Profiles supply JSON arrays, including during strict registry validation.
        return tuple(value) if isinstance(value, list) else value


class ApprovalInterceptor(BaseModel):
    """Ask the current human for permission through an ordinary child tool call."""

    phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: Literal["hitl.approval"] = "hitl.approval"
    version: Literal["1"] = "1"
    config: ApprovalConfig = Field(default_factory=ApprovalConfig)

    @property
    def binding(self) -> dict[str, JsonValue]:
        return self.config.model_dump(mode="json")

    async def intercept(self, context: InterceptorContext) -> InterceptorDecision:
        if context.phase != "before":
            raise ValueError("approval requires before interception")
        operation = context.operation
        if not isinstance(operation, ToolCallRequestedEvent):
            raise ValueError("approval requires a tool call request")
        child = context.child("permission")
        if child is not None:
            if (
                not isinstance(child.operation, ToolCallRequestedEvent)
                or child.operation.name != "ask_user"
            ):
                raise ValueError("permission requires an ask_user child tool")
            if not child.finished:
                return Wait(dependencies=(child.operation.event_id,))
            if child.outcome != "succeeded":
                return Reject(reason=f"permission confirmation failed for tool: {operation.name}")
            result = child.result
            if not isinstance(result, ToolCallFinishedEvent):
                raise TypeError("permission confirmation requires a tool result")
            if result.outcome != "succeeded":
                return Reject(reason=f"permission confirmation failed for tool: {operation.name}")
            answer = PermissionAnswer.model_validate(result.result, strict=True)
            return (
                Continue()
                if answer.approved
                else Reject(reason=f"approval denied for tool: {operation.name}")
            )
        if operation.name in self.config.denied_tools:
            return Reject(reason=f"tool is denied: {operation.name}")
        parent = context.parent
        if (
            parent is not None
            and parent.kind == "tool"
            and operation.source_id == self.id
            and operation.child_key == "permission"
            and operation.name == "ask_user"
        ):
            return Continue()
        if operation.name not in self.config.approval_tools:
            return Continue()
        arguments = AskUserArguments(
            prompt=(
                f"Allow tool {operation.name} with arguments "
                f"{json.dumps(operation.arguments, sort_keys=True, allow_nan=False)}?"
            ),
            input_schema=PermissionAnswer.model_json_schema(),
        ).model_dump(mode="json")
        question = ToolCallRequestedEvent(
            session_id=context.session_id, name="ask_user", arguments=arguments
        )
        return Wait(
            dependencies=(question.event_id,),
            children=(OperationRequest(key="permission", operation=question),),
        )
