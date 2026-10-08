"""Context-compression scaffold; compression and durable summaries are not implemented."""

from pydantic import BaseModel, ConfigDict

from dura_agent.core.hooks.model_call import ModelCallExtensionPoint
from dura_agent.extensions.builtin.context_compression.wrapper import ContextCompressionWrapper
from dura_agent.extensions.contracts import Extension

__all__ = [
    "ContextCompressionConfig",
    "ContextCompressionWrapper",
    "context_compression_extension",
]


class ContextCompressionConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def context_compression_extension(config: ContextCompressionConfig) -> Extension:
    return Extension(
        id="context_compression",
        version="1",
        model_call=ModelCallExtensionPoint(control_wrappers=(ContextCompressionWrapper(),)),
    )
