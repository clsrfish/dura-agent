"""Process-local ownership of Runtime observation, never persisted with a Session."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace

from ._contracts import ObservationContext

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
