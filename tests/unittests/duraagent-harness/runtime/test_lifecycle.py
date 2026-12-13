"""Unit tests for Session lifecycle metadata helpers."""

from __future__ import annotations

from datetime import UTC, datetime

from duraagent.harness.runtime import (
    DEFAULT_AUTO_TITLE_MAX_LENGTH,
    SessionSummary,
    derive_session_title,
    matches_session_query,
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
    given="a session summary with title and identifier metadata",
    when="matches_session_query runs",
    then="match queries case-insensitively across title and session id",
)
def test_lifecycle_metadata_accessors_and_query_matching():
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
