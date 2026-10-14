from dataclasses import dataclass
from typing import ClassVar

from pydantic import JsonValue

from dura_agent.core.execution import InterceptionPhase, InterceptorContext, InterceptorDecision


@dataclass(frozen=True, slots=True)
class ContextCompressionInterceptor:
    """Opt-in placeholder; request transformation is not implemented."""

    phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

    id: str = "context_compression"
    version: str = "1"

    @property
    def binding(self) -> dict[str, JsonValue]:
        return {}

    async def intercept(self, context: InterceptorContext) -> InterceptorDecision:
        raise NotImplementedError(
            "context_compression is a scaffold; context compression is not implemented"
        )
