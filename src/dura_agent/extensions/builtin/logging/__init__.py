"""Structured event logging through the committed-event pipeline."""

import logging
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from dura_agent.extensions.contracts import Extension
from dura_agent.runtime._async import best_effort
from dura_agent.runtime.pipeline import PipelineHandler
from dura_agent.runtime.storage import EventEnvelope


class LoggingConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    logger_name: str = Field(default="dura_agent.events", min_length=1)
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"


class LoggingMiddleware:
    def __init__(self, *, logger: logging.Logger, level: int = logging.INFO) -> None:
        self._logger = logger
        self._level = level

    async def __call__(
        self, envelope: EventEnvelope, call_next: PipelineHandler[EventEnvelope, None]
    ) -> None:
        event = envelope.event
        async with best_effort("event logging"):
            self._logger.log(
                self._level,
                "durable event committed: %s",
                event.event_type,
                extra={
                    "session_id": envelope.event.session_id,
                    "event_id": event.event_id,
                    "event_index": envelope.event_index,
                    "event_type": event.event_type,
                    "causation_id": event.causation_id,
                    "correlation_id": event.correlation_id,
                    "operation_id": getattr(event, "operation_id", None),
                },
            )
        await call_next(envelope)


def logging_extension(config: LoggingConfig) -> Extension:
    return Extension(
        id="logging",
        version="1",
        bind_to_session=False,
        event_commit=(
            LoggingMiddleware(
                logger=logging.getLogger(config.logger_name),
                level=logging.getLevelNamesMapping()[config.level],
            ),
        ),
    )
