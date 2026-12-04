"""Unit contract tests for durable Session metadata updates and Runtime observation types."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from unittest.mock import Mock

import pytest

from duraagent.harness.codec import decode_event, encode_event
from duraagent.harness.domain import (
    Session,
    SessionChoices,
    SessionCreatedEvent,
    SessionMetadataUpdatedEvent,
)
from duraagent.harness.runtime import (
    RuntimeNotification,
    SessionSummary,
    create_runtime,
)

pytestmark = pytest.mark.contract


@pytest.mark.requirement("SES-007", "EVT-002", "SES-003", "SES-004")
def test_session_metadata_updated_event_validation_codec_and_replay():
    """Given metadata updates, when replayed or encoded, then shallow-merge deterministically."""
    raw_patch: dict[str, Any] = {"tags": ["a"], "status": "active", "obsolete": None}
    update = SessionMetadataUpdatedEvent(
        session_id="s1",
        event_id="meta-1",
        metadata=raw_patch,
    )
    raw_patch["tags"].append("mutated")
    assert update.metadata == {"tags": ["a"], "status": "active", "obsolete": None}

    decoded = decode_event(encode_event(update))
    assert decoded == update

    with pytest.raises(ValueError):
        SessionMetadataUpdatedEvent(session_id=" ", metadata={})
    with pytest.raises(ValueError):
        SessionMetadataUpdatedEvent(session_id="s1", metadata=["not-a-dict"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SessionMetadataUpdatedEvent(session_id="s1", metadata={"bad": float("nan")})

    created = SessionCreatedEvent(
        session_id="s1",
        event_id="create-1",
        config=SessionChoices(system_prompt="keep-fixed"),
        metadata={"keep": 1, "obsolete": "remove-me", "nested": {"k": "v"}},
    )
    update_2 = SessionMetadataUpdatedEvent(
        session_id="s1",
        event_id="meta-2",
        metadata={"status": "paused", "missing_key": None},
    )

    incremental = Session.replay((created,)).accept(update).accept(update_2)
    replayed = Session.replay((created, update, update_2))

    expected = {"keep": 1, "nested": {"k": "v"}, "tags": ["a"], "status": "paused"}
    assert incremental.metadata == expected
    assert replayed.metadata == expected
    assert replayed.config == created.config
    assert replayed.quiescent is True
    assert replayed.version == 3

    leaked = replayed.metadata
    leaked["tags"].append("external-mutation")  # type: ignore[union-attr]
    assert replayed.metadata["tags"] == ["a"]


@pytest.mark.requirement("RUN-015")
def test_session_summary_and_runtime_notification_validation_and_hub():
    """Given summaries and subscribers, when emitting, then isolate errors."""
    now = datetime(2030, 1, 1, tzinfo=UTC)
    raw_meta: dict[str, Any] = {"nested": [1, 2]}
    summary = SessionSummary(
        session_id="s1",
        model="mock/vendor/model",
        metadata=raw_meta,
        execution_state="waiting",
        activation_state="idle",
        waiting_call_count=1,
        pending_input_count=0,
        last_wake_source="external:webhook/pr.opened",
        needs_attention=True,
        history_version=4,
        created_at=now,
        updated_at=now,
    )
    raw_meta["nested"].append(3)
    assert summary.metadata == {"nested": [1, 2]}
    assert summary.last_wake_source == "external:webhook/pr.opened"
    assert summary.needs_attention is True

    with pytest.raises(ValueError):
        SessionSummary(
            session_id="s1",
            execution_state="invalid",  # type: ignore[arg-type]
            created_at=now,
            updated_at=now,
        )
    with pytest.raises(ValueError):
        SessionSummary(
            session_id="s1",
            waiting_call_count=-1,
            created_at=now,
            updated_at=now,
        )
    with pytest.raises(ValueError):
        SessionSummary(
            session_id="s1",
            last_wake_source="   ",
            created_at=now,
            updated_at=now,
        )
    with pytest.raises(ValueError):
        SessionSummary(
            session_id="s1",
            needs_attention="yes",  # type: ignore[arg-type]
            created_at=now,
            updated_at=now,
        )
    with pytest.raises(ValueError):
        SessionSummary(
            session_id="s1",
            can_resume="yes",  # type: ignore[arg-type]
            created_at=now,
            updated_at=now,
        )
    with pytest.raises(ValueError):
        SessionSummary(
            session_id="s1",
            created_at=datetime(2030, 1, 1),
            updated_at=now,
        )

    notification = RuntimeNotification(
        kind="session_metadata_updated",
        session_id="s1",
        summary=summary,
        timestamp=now,
    )
    assert notification.kind == "session_metadata_updated"
    assert notification.session_id == "s1"
    assert notification.summary == summary
    with pytest.raises(ValueError):
        RuntimeNotification(
            kind="session_created",
            session_id="other",
            summary=summary,
            timestamp=now,
        )

    runtime = create_runtime(
        store=Mock(spec_set=[]),
        tool_executions=Mock(spec_set=[]),
    )
    assert not runtime.has_runtime_subscribers()
    with pytest.raises(TypeError):
        runtime.subscribe_runtime("not-callable")  # type: ignore[arg-type]
    unsub = runtime.subscribe_runtime(lambda _n: None)
    assert runtime.has_runtime_subscribers()
    unsub()
    unsub()  # idempotent
    assert not runtime.has_runtime_subscribers()
