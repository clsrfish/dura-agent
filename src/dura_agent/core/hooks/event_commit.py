from dataclasses import dataclass
from typing import Protocol

from dura_agent.core.session.models import EventEnvelope


class EventObserver(Protocol):
    async def __call__(self, envelope: EventEnvelope) -> None: ...


@dataclass(frozen=True, slots=True)
class EventCommitExtensionPoint:
    observers: tuple[EventObserver, ...] = ()

    def __post_init__(self) -> None:
        if any(not callable(observer) for observer in self.observers):
            raise TypeError("event observers must be callable")
