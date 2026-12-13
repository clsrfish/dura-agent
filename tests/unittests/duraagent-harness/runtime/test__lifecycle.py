"""Unit tests for Session lifecycle metadata helpers."""

from __future__ import annotations

from datetime import UTC, datetime

from duraagent.harness.runtime import (
    DEFAULT_AUTO_TITLE_MAX_LENGTH,
    SessionSummary,
    derive_session_title,
    is_session_archived,
    matches_session_query,
    session_archived_at,
    session_title,
)
from tests._support.spec import spec


@spec(
    given="user prompts of varying whitespace and length",
    when="derive_session_title runs",
    then="return concise readable titles",
)
def test_derive_session_title_normalizes_whitespace_and_truncates_cleanly():
    assert derive_session_title("") is None
    assert derive_session_title("   \n\t  ") is None
    assert derive_session_title("  Fix   login\n  bug  ") == "Fix login bug"

    long_prompt = "Investigate intermittent sqlite lock contention during concurrent session replay"
    derived = derive_session_title(long_prompt)
    assert derived is not None
    assert len(derived) <= DEFAULT_AUTO_TITLE_MAX_LENGTH
    assert derived.endswith("...")
    assert not derived[:-3].endswith(" ")


@spec(
    given="session metadata dictionaries",
    when="lifecycle accessors and query matchers run",
    then="extract title and archive flags and match queries accurately",
)
def test_lifecycle_metadata_accessors_and_query_matching():
    assert session_title({}) is None
    assert session_title({"title": "   "}) is None
    assert session_title({"title": "  Roadmap  "}) == "Roadmap"

    assert is_session_archived({}) is False
    assert is_session_archived({"archived": True}) is True
    assert is_session_archived({"archived": False, "archived_at": "2026-01-01T00:00:00Z"}) is False
    assert is_session_archived({"archived_at": "2026-01-01T00:00:00Z"}) is True
    assert session_archived_at({"archived_at": "2026-01-01T00:00:00Z"}) == "2026-01-01T00:00:00Z"

    now = datetime.now(tz=UTC)
    summary = SessionSummary(
        session_id="sess-42",
        model="mock/vendor/model",
        metadata={"title": "Billing Audit"},
        execution_state="idle",
        activation_state="absent",
        waiting_call_count=0,
        pending_input_count=0,
        last_wake_source=None,
        needs_attention=False,
        can_resume=False,
        created_at=now,
        updated_at=now,
    )
    assert matches_session_query(summary, "")
    assert matches_session_query(summary, "billing")
    assert matches_session_query(summary, "SESS-42")
    assert not matches_session_query(summary, "unrelated")
