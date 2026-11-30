"""Process-local best-effort ephemeral progress streaming, never persisted with a Session."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from duraagent.harness.domain._validation import nonblank

from ._contracts import EphemeralSubscriber, EphemeralUpdate

logger = logging.getLogger(__name__)


class _EphemeralHub:
    def __init__(self) -> None:
        self._subscribers: dict[str, list[EphemeralSubscriber]] = {}

    def subscribe(self, session_id: str, callback: EphemeralSubscriber) -> Callable[[], None]:
        nonblank(session_id, "session identity")
        if not callable(callback):
            raise TypeError("Ephemeral subscriber must be callable")
        bucket = self._subscribers.setdefault(session_id, [])
        bucket.append(callback)
        active = True

        def unsubscribe() -> None:
            nonlocal active
            if not active:
                return
            active = False
            subscribers = self._subscribers.get(session_id)
            if subscribers is None:
                return
            try:
                subscribers.remove(callback)
            except ValueError:
                return
            if not subscribers:
                self._subscribers.pop(session_id, None)

        return unsubscribe

    def has_subscribers(self, session_id: str) -> bool:
        return bool(self._subscribers.get(session_id))

    def emit(self, update: EphemeralUpdate) -> None:
        subscribers = self._subscribers.get(update.session_id)
        if not subscribers:
            return
        for callback in tuple(subscribers):
            try:
                callback(update)
            except Exception:
                logger.warning(
                    "Ephemeral subscriber failed for session %s call %s",
                    update.session_id,
                    update.call_id,
                    exc_info=True,
                )


_current_hub: ContextVar[_EphemeralHub | None] = ContextVar("duraagent_ephemeral_hub", default=None)


def emit_ephemeral(update: EphemeralUpdate) -> None:
    if not isinstance(update, EphemeralUpdate):
        raise TypeError("Ephemeral update must be an EphemeralUpdate")
    hub = _current_hub.get()
    if hub is None:
        return
    hub.emit(update)


def has_ephemeral_subscribers(session_id: str) -> bool:
    hub = _current_hub.get()
    if hub is None:
        return False
    return hub.has_subscribers(session_id)


@contextmanager
def _bind_ephemeral_hub(hub: _EphemeralHub) -> Iterator[None]:
    token = _current_hub.set(hub)
    try:
        yield
    finally:
        _current_hub.reset(token)
