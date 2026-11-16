"""Pure extension declarations shared by validation and execution scenarios."""

from dataclasses import dataclass

from duraagent.harness.extensions.api import BoundTool, ToolDefinition
from duraagent.harness.runtime import Continue


@dataclass(frozen=True)
class Settings:
    limit: int = 3

    def __post_init__(self):
        if type(self.limit) is not int or self.limit <= 0:
            raise ValueError("limit must be a positive integer")


@dataclass(frozen=True)
class Arguments:
    value: int


async def forward(context, call_next):
    return await call_next(context)


def tool(handler=None):
    return BoundTool(
        definition=ToolDefinition(
            name="calculate",
            description="Calculate",
            input_schema={
                "type": "object",
                "properties": {"value": {"type": "integer"}},
                "required": ["value"],
                "additionalProperties": False,
            },
        ),
        arguments_type=Arguments,
        handler=handler,
    )


class Rule:
    version = "1"
    phases = ("before", "after")

    def __init__(self, identity="rule", trace=None):
        self.id = identity
        self.trace = trace

    @property
    def binding(self):
        return {}

    async def intercept(self, session, call_id, point, *, report=None):
        if self.trace is not None:
            self.trace.append(f"{session.call(call_id).request.kind}:{point.phase}:{self.id}")
        return Continue()
