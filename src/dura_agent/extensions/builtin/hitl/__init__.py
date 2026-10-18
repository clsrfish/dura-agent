"""Human-in-the-loop approval interception and the Client-executed ask_user tool."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, model_validator

from dura_agent.core.tools import BoundTool
from dura_agent.extensions.builtin.hitl.approval import ApprovalConfig, ApprovalInterceptor
from dura_agent.extensions.builtin.hitl.tool import AskUserTool, InputConfig
from dura_agent.extensions.contracts import CallContributions, Extension

__all__ = [
    "ApprovalConfig",
    "ApprovalInterceptor",
    "AskUserTool",
    "HitlConfig",
    "InputConfig",
    "hitl_extension",
]


class HitlConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    approval: ApprovalConfig | None = None
    input: InputConfig | None = None

    @model_validator(mode="after")
    def require_policy(self) -> HitlConfig:
        if self.approval is None and self.input is None:
            raise ValueError("HITL requires an approval or input policy")
        return self


def hitl_extension(config: HitlConfig) -> Extension:
    tool = AskUserTool(config.input) if config.input is not None else None
    return Extension(
        id="hitl",
        version="1",
        tools=(
            BoundTool(
                definition=tool.definition,
                arguments_type=tool.arguments_type,
                prepare=tool.prepare,
            ),
        )
        if tool is not None
        else (),
        tool_call=CallContributions(
            interceptors=(ApprovalInterceptor(config=config.approval),)
            if config.approval is not None
            else (),
        ),
    )
