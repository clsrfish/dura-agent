"""Context-compression scaffold; compression and durable summaries are not implemented."""

from pydantic import BaseModel, ConfigDict

from dura_agent.extensions.builtin.context_compression.interceptor import (
    ContextCompressionInterceptor,
)
from dura_agent.extensions.contracts import CallContributions, Extension

__all__ = [
    "ContextCompressionConfig",
    "ContextCompressionInterceptor",
    "context_compression_extension",
]


class ContextCompressionConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def context_compression_extension(config: ContextCompressionConfig) -> Extension:
    return Extension(
        id="context_compression",
        version="1",
        model_call=CallContributions(interceptors=(ContextCompressionInterceptor(),)),
    )
