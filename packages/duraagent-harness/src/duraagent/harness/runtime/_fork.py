"""Event-sourced Session forking boundary validation and history projection."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime

from duraagent.harness.domain import (
    CallReportTransformedEvent,
    Event,
    Session,
    SessionMetadataUpdatedEvent,
)
from duraagent.harness.domain._validation import (
    DEFAULT_SESSION_MODE,
    Json,
    aware_time,
    finite_json,
    nonblank,
)
from duraagent.harness.domain.repositories import HistoryEntry

from ._contracts import InvalidForkBoundaryError, SessionConfigurationError
from ._lifecycle import (
    ARCHIVED_AT_METADATA_KEY,
    ARCHIVED_METADATA_KEY,
    is_session_archived,
)

FORK_SOURCE_METADATA_KEY = "fork_source"


@dataclass(frozen=True, kw_only=True)
class ForkSource:
    parent_session_id: str
    fork_sequence: int

    def __post_init__(self) -> None:
        nonblank(self.parent_session_id, "parent session identity")
        if type(self.fork_sequence) is not int or self.fork_sequence < 0:
            raise ValueError("fork_sequence must be a nonnegative integer")

    def as_metadata(self) -> dict[str, Json]:
        return {
            "parent_session_id": self.parent_session_id,
            "fork_sequence": self.fork_sequence,
        }


def session_fork_source(metadata: Mapping[str, Json]) -> ForkSource | None:
    """Return parsed fork_source lineage from Session metadata, or None when absent/invalid."""
    raw = metadata.get(FORK_SOURCE_METADATA_KEY)
    if not isinstance(raw, Mapping):
        return None
    parent = raw.get("parent_session_id")
    seq = raw.get("fork_sequence")
    if (
        isinstance(parent, str)
        and parent.strip()
        and type(seq) is int
        and seq >= 0
    ):
        return ForkSource(parent_session_id=parent.strip(), fork_sequence=seq)
    return None


def _rebind_event(event: Event, *, target_session_id: str) -> Event:
    """Rebind a historical Event (and any embedded Call report) to target_session_id."""
    if isinstance(event, CallReportTransformedEvent):
        return replace(
            event,
            session_id=target_session_id,
            report=replace(event.report, session_id=target_session_id),
        )
    return replace(event, session_id=target_session_id)


def prepare_fork_history(
    *,
    source_history: tuple[HistoryEntry, ...],
    source_session_id: str,
    target_session_id: str,
    up_to_sequence: int | None,
    metadata: dict[str, Json] | None,
    recorded_at: datetime,
    fork_event_id: str,
) -> tuple[int, tuple[HistoryEntry, ...]]:
    """Validate fork boundary and construct deterministic forked history entries."""
    nonblank(source_session_id, "source session identity")
    nonblank(target_session_id, "target session identity")
    nonblank(fork_event_id, "fork metadata event identity")
    aware_time(recorded_at)

    if not source_history:
        raise InvalidForkBoundaryError("Source Session has no accepted history to fork")

    max_sequence = source_history[-1].index
    if up_to_sequence is None:
        resolved_sequence = max_sequence
    else:
        if type(up_to_sequence) is not int:
            raise InvalidForkBoundaryError("up_to_sequence must be an integer")
        if up_to_sequence < 0 or up_to_sequence > max_sequence:
            raise InvalidForkBoundaryError(
                f"Fork sequence {up_to_sequence} is out of range [0, {max_sequence}]"
            )
        resolved_sequence = up_to_sequence

    prefix = tuple(entry for entry in source_history if entry.index <= resolved_sequence)
    if not prefix or prefix[-1].index != resolved_sequence:
        raise InvalidForkBoundaryError(
            f"Fork sequence {resolved_sequence} does not exist in Session history"
        )

    try:
        prefix_session = Session.replay(entry.event for entry in prefix)
    except ValueError as error:
        raise InvalidForkBoundaryError(
            f"Fork sequence {resolved_sequence} does not form a valid Session aggregate: {error}"
        ) from error

    unfinished = [
        call.request.call_id for call in prefix_session.calls.values() if not call.finished
    ]
    if unfinished:
        raise InvalidForkBoundaryError(
            f"Cannot fork at sequence {resolved_sequence}: unfinished Call(s) {unfinished!r}"
        )

    for call in prefix_session.calls.values():
        if prefix_session._unaccepted_tool_calls(call):
            raise InvalidForkBoundaryError(
                f"Cannot fork at sequence {resolved_sequence}: "
                f"Model Call {call.request.call_id!r} has uncompleted tool call(s)"
            )

    if metadata is not None:
        if not isinstance(metadata, dict):
            raise SessionConfigurationError("Fork target metadata must be a JSON object")
        try:
            finite_json(metadata)
        except ValueError as error:
            raise SessionConfigurationError(str(error)) from error
        if FORK_SOURCE_METADATA_KEY in metadata:
            raise SessionConfigurationError(
                f"Metadata key {FORK_SOURCE_METADATA_KEY!r} is managed by Runtime"
            )
        if "mode" in metadata:
            current_mode = prefix_session.metadata.get("mode", DEFAULT_SESSION_MODE)
            if metadata["mode"] != current_mode:
                raise SessionConfigurationError(
                    f"Session mode is immutable across forks "
                    f"(cannot change from {current_mode!r} to {metadata['mode']!r})"
                )

    fork_metadata: dict[str, Json] = deepcopy(metadata) if metadata is not None else {}
    if is_session_archived(prefix_session.metadata) and ARCHIVED_METADATA_KEY not in fork_metadata:
        fork_metadata[ARCHIVED_METADATA_KEY] = None
        fork_metadata[ARCHIVED_AT_METADATA_KEY] = None
    fork_metadata[FORK_SOURCE_METADATA_KEY] = ForkSource(
        parent_session_id=source_session_id,
        fork_sequence=resolved_sequence,
    ).as_metadata()

    rebound_prefix = tuple(
        HistoryEntry(
            index=entry.index,
            event=_rebind_event(entry.event, target_session_id=target_session_id),
            recorded_at=entry.recorded_at,
        )
        for entry in prefix
    )
    fork_event = SessionMetadataUpdatedEvent(
        session_id=target_session_id,
        metadata=fork_metadata,
        event_id=fork_event_id,
    )
    forked_entries = (
        *rebound_prefix,
        HistoryEntry(
            index=resolved_sequence + 1,
            event=fork_event,
            recorded_at=recorded_at,
        ),
    )

    # Verify the full forked history replays cleanly before persisting.
    Session.replay(entry.event for entry in forked_entries)
    return resolved_sequence, forked_entries
