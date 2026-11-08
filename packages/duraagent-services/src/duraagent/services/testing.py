"""Real infrastructure composition for independent Harness contract tests."""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from .infrastructure.storage.sqlite import SqliteStore


def create_store(*, location: Path, now: Callable[[], datetime]) -> SqliteStore:
    return SqliteStore(location=location, now=now)
