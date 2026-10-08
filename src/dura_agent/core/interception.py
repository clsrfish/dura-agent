from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from dura_agent.core.interaction import InputRequest, InputResponse
from dura_agent.core.operations import Operation


class Continue(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["continue"] = "continue"


class Reject(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["reject"] = "reject"
    reason: str


class Suspend(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["suspend"] = "suspend"
    request: InputRequest


InterceptorDecision = Annotated[Continue | Reject | Suspend, Field(discriminator="kind")]


@dataclass(frozen=True)
class InterceptorContext:
    """Read-only policy view; ``responded_at`` is the durable response receipt time.

    Interceptors must not mutate nested operation or input data.
    """

    session_id: str
    agent_id: str
    operation: Operation
    response: InputResponse | None = None
    request: InputRequest | None = None
    responded_at: datetime | None = None
    tool_calls_completed: int = 0


class Interceptor(Protocol):
    """Version pins implementation semantics; binding pins all policy configuration."""

    @property
    def id(self) -> str: ...

    @property
    def version(self) -> str: ...

    @property
    def binding(self) -> dict[str, JsonValue]:
        """Return a detached JSON configuration snapshot, without runtime state or callables."""
        ...

    async def intercept(self, context: InterceptorContext) -> InterceptorDecision: ...
