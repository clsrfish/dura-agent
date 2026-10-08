from dataclasses import dataclass

from dura_agent.core.events import ReasoningEvent
from dura_agent.core.hooks.call import CallContext
from dura_agent.core.hooks.model_call import ModelCallHandler


@dataclass(frozen=True, slots=True)
class ContextCompressionWrapper:
    """Reserve the model-call hook without pretending to compress context."""

    async def __call__(
        self,
        context: CallContext,
        call_next: ModelCallHandler,
    ) -> ReasoningEvent:
        raise NotImplementedError(
            "context_compression is a scaffold; context compression is not implemented"
        )
