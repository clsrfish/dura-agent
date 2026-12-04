"""Session lifecycle metadata conventions and helpers."""

from __future__ import annotations

from collections.abc import Mapping

from duraagent.harness.domain._validation import Json

from ._contracts import SessionSummary

TITLE_METADATA_KEY = "title"
ARCHIVED_METADATA_KEY = "archived"
ARCHIVED_AT_METADATA_KEY = "archived_at"
DEFAULT_AUTO_TITLE_MAX_LENGTH = 60


def session_title(metadata: Mapping[str, Json]) -> str | None:
    """Return the trimmed Session title from metadata, or None when unset/blank."""
    raw = metadata.get(TITLE_METADATA_KEY)
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped:
            return stripped
    return None


def session_archived_at(metadata: Mapping[str, Json]) -> str | None:
    """Return the ISO-8601 archive timestamp from metadata, or None when absent/blank."""
    raw = metadata.get(ARCHIVED_AT_METADATA_KEY)
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped:
            return stripped
    return None


def is_session_archived(metadata: Mapping[str, Json]) -> bool:
    """Return whether Session metadata marks the Session as archived."""
    archived = metadata.get(ARCHIVED_METADATA_KEY)
    if isinstance(archived, bool):
        return archived
    return session_archived_at(metadata) is not None


def derive_session_title(
    prompt: str,
    *,
    max_length: int = DEFAULT_AUTO_TITLE_MAX_LENGTH,
) -> str | None:
    """Derive a concise single-line initial title from a user prompt."""
    if not isinstance(prompt, str):
        raise TypeError("Prompt must be a string")
    if type(max_length) is not int or max_length < 4:
        raise ValueError("max_length must be an integer >= 4")
    normalized = " ".join(prompt.split())
    if not normalized:
        return None
    if len(normalized) <= max_length:
        return normalized
    budget = max_length - 3
    truncated = normalized[:budget]
    last_space = truncated.rfind(" ")
    if last_space >= budget // 2:
        truncated = truncated[:last_space]
    return truncated.rstrip() + "..."


def matches_session_query(summary: SessionSummary, query: str) -> bool:
    """Return whether a SessionSummary matches a case-insensitive title or ID query."""
    needle = query.strip().lower()
    if not needle:
        return True
    if needle in summary.session_id.lower():
        return True
    title = session_title(summary.metadata)
    return title is not None and needle in title.lower()
