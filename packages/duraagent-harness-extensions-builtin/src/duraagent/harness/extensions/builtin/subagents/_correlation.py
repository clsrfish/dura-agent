"""Deterministic identity, correlation metadata, status classification, and outcome events."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal
from uuid import UUID, uuid5

from duraagent.harness.domain import Event, ExternalInputEvent, ModelResultEvent, Session
from duraagent.harness.domain._validation import Json, nonblank
from duraagent.harness.runtime._contracts import Activation

from ._config import (
    SUBAGENT_COMPLETED_EVENT_NAME,
    SUBAGENT_EVENT_SOURCE,
    SUBAGENT_FAILED_EVENT_NAME,
    SUBAGENT_METADATA_KEY,
)
from ._isolation import WorkspaceIsolation

type SubagentState = Literal["running", "idle", "waiting", "completed", "failed"]

_SUBAGENT_NAMESPACE = UUID("6e87b05f-51d2-4d7c-9b29-5e27f9d7e0a1")


def derive_child_session_id(parent_session_id: str, spawn_call_id: str) -> str:
    """Derive a deterministic child Session ID for idempotent spawn across crash recovery."""
    nonblank(parent_session_id, "parent session identity")
    nonblank(spawn_call_id, "spawn call identity")
    digest = uuid5(_SUBAGENT_NAMESPACE, f"child:{parent_session_id}:{spawn_call_id}").hex
    return f"subagent-{digest}"


def derive_initial_message_event_id(child_session_id: str) -> str:
    """Derive a deterministic Event ID for a child Session's initial prompt."""
    nonblank(child_session_id, "child session identity")
    return uuid5(_SUBAGENT_NAMESPACE, f"prompt:{child_session_id}").hex


def derive_outcome_event_id(parent_session_id: str, child_session_id: str) -> str:
    """Derive a deterministic Event ID for delivering a child outcome to its parent."""
    nonblank(parent_session_id, "parent session identity")
    nonblank(child_session_id, "child session identity")
    return uuid5(_SUBAGENT_NAMESPACE, f"outcome:{parent_session_id}:{child_session_id}").hex


@dataclass(frozen=True, kw_only=True)
class SubagentLink:
    """Durable parent/child correlation stored in child Session metadata."""

    parent_session_id: str
    spawn_call_id: str
    depth: int
    name: str | None = None
    isolation: WorkspaceIsolation | None = None

    def __post_init__(self) -> None:
        nonblank(self.parent_session_id, "parent session identity")
        nonblank(self.spawn_call_id, "spawn call identity")
        if type(self.depth) is not int or self.depth < 1:
            raise ValueError("Subagent depth must be an integer >= 1")
        if self.name is not None:
            nonblank(self.name, "subagent name")

    def to_metadata(self) -> dict[str, Json]:
        payload: dict[str, Json] = {
            "parent_session_id": self.parent_session_id,
            "spawn_call_id": self.spawn_call_id,
            "depth": self.depth,
        }
        if self.name is not None:
            payload["name"] = self.name
        if self.isolation is not None:
            payload["isolation"] = self.isolation.to_json()
        return payload

    @classmethod
    def from_session_metadata(cls, metadata: Mapping[str, Json]) -> SubagentLink | None:
        raw = metadata.get(SUBAGENT_METADATA_KEY)
        if not isinstance(raw, Mapping):
            return None
        parent_session_id = raw.get("parent_session_id")
        spawn_call_id = raw.get("spawn_call_id")
        depth = raw.get("depth")
        name = raw.get("name")
        if (
            not isinstance(parent_session_id, str)
            or not parent_session_id.strip()
            or not isinstance(spawn_call_id, str)
            or not spawn_call_id.strip()
            or type(depth) is not int
            or depth < 1
        ):
            return None
        if name is not None and (not isinstance(name, str) or not name.strip()):
            return None
        isolation = WorkspaceIsolation.from_json(raw.get("isolation"))
        return cls(
            parent_session_id=parent_session_id,
            spawn_call_id=spawn_call_id,
            depth=depth,
            name=name,
            isolation=isolation,
        )


def session_depth(metadata: Mapping[str, Json]) -> int:
    """Return the subagent nesting depth of a Session (0 for root Sessions)."""
    link = SubagentLink.from_session_metadata(metadata)
    return 0 if link is None else link.depth


@dataclass(frozen=True, kw_only=True)
class SubagentStatus:
    """Observable status snapshot of a child Session."""

    child_session_id: str
    parent_session_id: str
    spawn_call_id: str
    depth: int
    status: SubagentState
    name: str | None = None
    output: str | None = None
    error: str | None = None
    isolation: WorkspaceIsolation | None = None

    def to_json(self) -> dict[str, Json]:
        payload: dict[str, Json] = {
            "child_session_id": self.child_session_id,
            "parent_session_id": self.parent_session_id,
            "spawn_call_id": self.spawn_call_id,
            "depth": self.depth,
            "status": self.status,
        }
        if self.name is not None:
            payload["name"] = self.name
        if self.output is not None:
            payload["output"] = self.output
        if self.error is not None:
            payload["error"] = self.error
        if self.isolation is not None:
            payload["isolation"] = self.isolation.to_json()
        return payload


def classify_child_status(
    session: Session,
    pending_inputs: tuple[Event, ...],
    activation: Activation,
    *,
    link: SubagentLink,
) -> SubagentStatus:
    """Classify a child Session's observable status from durable state and activation."""
    base = {
        "child_session_id": session.session_id,
        "parent_session_id": link.parent_session_id,
        "spawn_call_id": link.spawn_call_id,
        "depth": link.depth,
        "name": link.name,
        "isolation": link.isolation,
    }
    if activation.state == "active" or pending_inputs:
        return SubagentStatus(**base, status="running")

    unfinished = [call for call in session.calls.values() if not call.finished]
    for call in unfinished:
        if call.attempt_failure is not None and call.retry is None:
            return SubagentStatus(**base, status="failed", error=call.attempt_failure.reason)
    for call in unfinished:
        if call.retry is not None:
            return SubagentStatus(**base, status="running")
    if unfinished or not session.quiescent:
        return SubagentStatus(**base, status="waiting")

    conversation_results = [
        event
        for event in session.history
        if isinstance(event, ModelResultEvent) and session.call_recipient(event.call_id) is None
    ]
    if conversation_results:
        last = conversation_results[-1]
        if last.outcome == "failed":
            return SubagentStatus(**base, status="failed", error=last.error)
        return SubagentStatus(**base, status="completed", output=last.content)
    return SubagentStatus(**base, status="idle")


def build_outcome_event(status: SubagentStatus) -> ExternalInputEvent:
    """Build the durable ExternalInputEvent delivered to a parent Session on child termination."""
    if status.status not in ("completed", "failed"):
        raise ValueError(f"Outcome event requires terminal status, got {status.status!r}")
    name = (
        SUBAGENT_COMPLETED_EVENT_NAME
        if status.status == "completed"
        else SUBAGENT_FAILED_EVENT_NAME
    )
    return ExternalInputEvent(
        session_id=status.parent_session_id,
        event_id=derive_outcome_event_id(status.parent_session_id, status.child_session_id),
        source=SUBAGENT_EVENT_SOURCE,
        name=name,
        value=status.to_json(),
    )


def is_outcome_delivered(
    parent_session: Session,
    parent_pending: tuple[Event, ...],
    *,
    outcome_event_id: str,
) -> bool:
    """Return True if the deterministic child outcome event is already accepted or queued."""
    return any(event.event_id == outcome_event_id for event in parent_session.history) or any(
        event.event_id == outcome_event_id for event in parent_pending
    )
