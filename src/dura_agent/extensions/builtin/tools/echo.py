from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from dura_agent.runtime.tools import BoundTool
from dura_agent.runtime.tools.function import FunctionTool


class EchoArguments(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str


def echo_tool() -> BoundTool:
    return BoundTool.from_tool(
        FunctionTool(
            name="echo",
            description="Return the input text as-is.",
            arguments_type=EchoArguments,
            function=_echo,
        )
    )


def _echo(arguments: EchoArguments) -> str:
    return arguments.text
