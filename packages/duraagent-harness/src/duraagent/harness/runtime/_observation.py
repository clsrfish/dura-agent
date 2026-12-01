"""Process-local ownership of Runtime observation, never persisted with a Session."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace

from ._contracts import ObservationContext, RuntimeNotification, RuntimeSubscriber

logger = logging.getLogger(__name__)

_current: ContextVar[ObservationContext | None] = ContextVar(
    "duraagent_observation_context", default=None
)


def current_observation_context() -> ObservationContext | None:
    context = _current.get()
    return None if context is None else replace(context)


@contextmanager
def _bind_observation_context(context: ObservationContext) -> Iterator[None]:
    token = _current.set(context)
    try:
        yield
    finally:
        _current.reset(token)


class _RuntimeObservationHub:
    """Process-local best-effort hub for Runtime-level multi-session notifications."""

    def __init__(self) -> None:
        self._subscribers: list[RuntimeSubscriber] = []

    def subscribe(self, callback: RuntimeSubscriber) -> Callable[[], None]:
        if not callable(callback):
            raise TypeError("Runtime subscriber must be callable")
        self._subscribers.append(callback)
        active = True

        def unsubscribe() -> None:
            nonlocal active
            if not active:
                return
            active = False
            try:
                self._subscribers.remove(callback)
            except ValueError:
                return

        return unsubscribe

    def has_subscribers(self) -> bool:
        return bool(self._subscribers)

    def emit(self, notification: RuntimeNotification) -> None:
        if not self._subscribers:
            return
        for callback in tuple(self._subscribers):
            try:
                callback(notification)
            except Exception:
                logger.warning(
                    "Runtime subscriber failed for session %s (%s)",
                    notification.session_id,
                    notification.kind,
                    exc_info=True,
                )
