"""Unit tests for Harness best-effort ephemeral progress updates."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from unittest.mock import Mock

import pytest

from duraagent.harness.extensions.api import ToolContext
from duraagent.harness.runtime import (
    EphemeralUpdate,
    create_runtime,
    emit_ephemeral,
    has_ephemeral_subscribers,
)
from tests._support.spec import spec


@spec(
    given="an EphemeralUpdate",
    when="constructed with valid or invalid fields",
    then="defensive copies and validation rules hold",
)
def test_ephemeral_update_validation_and_immutability():
    data: dict[str, Any] = {"step": 1, "nested": ["a"]}
    update = EphemeralUpdate(
        session_id="s1",
        call_id="c1",
        kind="tool_progress",
        text="working",
        data=data,
    )
    data["nested"].append("mutated")
    assert update.data == {"step": 1, "nested": ["a"]}
    assert update.timestamp.tzinfo is not None

    with pytest.raises(ValueError):
        EphemeralUpdate(session_id=" ", call_id="c1", kind="model_delta", text="hi")
    with pytest.raises(ValueError):
        EphemeralUpdate(session_id="s1", call_id="", kind="model_delta", text="hi")
    with pytest.raises(ValueError):
        EphemeralUpdate(session_id="s1", call_id="c1", kind="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EphemeralUpdate(
            session_id="s1",
            call_id="c1",
            kind="model_delta",
            timestamp=datetime(2026, 1, 1),
        )
    with pytest.raises(ValueError):
        EphemeralUpdate(
            session_id="s1",
            call_id="c1",
            kind="tool_progress",
            data={"bad": float("nan")},
        )


@spec(
    given="no active Runtime execution context",
    when="emitting ephemeral updates or tool progress",
    then="calls are safe no-ops",
)
def test_ephemeral_emit_outside_runtime_is_safe_noop():
    assert not has_ephemeral_subscribers("s1")
    standalone_ctx = ToolContext(session_id="s1", call_id="c-standalone")
    standalone_ctx.emit_progress("ignored safely")
    emit_ephemeral(
        EphemeralUpdate(
            session_id="s1",
            call_id="m2",
            kind="model_delta",
            text="x",
            timestamp=datetime.now(UTC),
        )
    )


@spec(
    given="a Runtime",
    when="subscribing and unsubscribing ephemeral observers",
    then="subscriber presence is tracked cleanly",
)
def test_runtime_subscribe_ephemeral_tracks_subscribers():
    runtime = create_runtime(
        store=Mock(spec_set=[]),
        tool_executions=Mock(spec_set=[]),
    )
    assert not runtime.has_ephemeral_subscribers("s1")
    unsub = runtime.subscribe_ephemeral("s1", lambda _u: None)
    assert runtime.has_ephemeral_subscribers("s1")
    unsub()
    assert not runtime.has_ephemeral_subscribers("s1")
