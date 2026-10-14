from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator

from dura_agent.core.execution import (
    Continue,
    InterceptionPhase,
    InterceptorContext,
    InterceptorDecision,
    Reject,
    Suspend,
)
from dura_agent.core.interaction import InputRequest, validate_response


class ApprovalConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    denied_tools: tuple[str, ...] = ()
    approval_tools: tuple[str, ...] = ()
    allowed_actors: tuple[str, ...] = ()

    @field_validator("denied_tools", "approval_tools", "allowed_actors", mode="before")
    @classmethod
    def freeze_json_arrays(cls, value: object) -> object:
        # Profiles supply JSON arrays, including during strict registry validation.
        return tuple(value) if isinstance(value, list) else value

    @model_validator(mode="after")
    def require_actors(self) -> ApprovalConfig:
        if self.approval_tools and not self.allowed_actors:
            raise ValueError("approval tools require allowed actors")
        InputRequest.validate_actors(self.allowed_actors)
        return self


class ApprovalInterceptor(BaseModel):
    """Tool-call hook policy; deny takes precedence over approval."""

    phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: Literal["hitl.approval"] = "hitl.approval"
    version: Literal["1"] = "1"
    config: ApprovalConfig = Field(default_factory=ApprovalConfig)

    @property
    def binding(self) -> dict[str, JsonValue]:
        return self.config.model_dump(mode="json")

    async def intercept(self, context: InterceptorContext) -> InterceptorDecision:
        operation = context.operation
        if operation.name in self.config.denied_tools:
            return Reject(reason=f"tool is denied: {operation.name}")
        if operation.name not in self.config.approval_tools:
            return Continue()
        request = context.request
        if request is None:
            if context.response is not None:
                raise ValueError("response requires the original pending request")
            request = InputRequest(
                kind="approval",
                prompt=f"Approve tool {operation.name}?",
                input_schema={"type": "boolean"},
                allowed_actors=self.config.allowed_actors,
            )
        if (
            request.kind != "approval"
            or request.input_schema != {"type": "boolean"}
            or request.allowed_actors != self.config.allowed_actors
        ):
            raise ValueError("pending request does not match the permission policy")
        if context.response is None:
            return Suspend(request=request)
        validate_response(request, context.response, now=context.responded_at)
        if context.response.value is True:
            return Continue()
        return Reject(reason=f"approval denied for tool: {operation.name}")
