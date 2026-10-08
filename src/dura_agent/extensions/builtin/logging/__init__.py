"""Structured event logging through the post-commit observation extension point."""

import logging
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from dura_agent.core.hooks.event_commit import EventCommitExtensionPoint
from dura_agent.core.session import EventEnvelope
from dura_agent.extensions.contracts import Extension


class LoggingConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    logger_name: str = Field(default="dura_agent.events", min_length=1)
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"


class LoggingObserver:
    def __init__(self, *, logger: logging.Logger, level: int = logging.INFO) -> None:
        self._logger = logger
        self._level = level

    async def __call__(self, envelope: EventEnvelope) -> None:
        event = envelope.event
        self._logger.log(
            self._level,
            "durable event committed: %s",
            event.event_type,
            extra={
                "session_id": envelope.session_id,
                "agent_id": envelope.agent_id,
                "event_id": event.event_id,
                "event_index": envelope.event_index,
                "event_type": event.event_type,
                "causation_id": event.causation_id,
                "correlation_id": event.correlation_id,
                "operation_id": event.operation_id,
            },
        )


def logging_extension(config: LoggingConfig) -> Extension:
    return Extension(
        id="logging",
        version="1",
        event_commit=EventCommitExtensionPoint(
            observers=(
                LoggingObserver(
                    logger=logging.getLogger(config.logger_name),
                    level=logging.getLevelNamesMapping()[config.level],
                ),
            )
        ),
    )
