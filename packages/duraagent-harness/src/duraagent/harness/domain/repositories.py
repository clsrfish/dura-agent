"""Persistence contracts for the event-sourced Session aggregate."""

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from .events import Event, SessionCreatedEvent


@dataclass(frozen=True, kw_only=True)
class HistoryEntry:
    index: int
    event: Event
    recorded_at: datetime


class SessionRepository(Protocol):
    async def create_session(self, *, event: SessionCreatedEvent) -> bool:
        """Create atomically, or return False without changing an existing aggregate."""
        ...

    async def read_history(self, *, session_id: str) -> tuple[HistoryEntry, ...]:
        """Read detached, ordered committed history; return empty for an absent Session."""
        ...
