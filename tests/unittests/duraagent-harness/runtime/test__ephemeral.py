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
from duraagent.harness.runtime._ephemeral import _bind_ephemeral_hub, _EphemeralHub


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


def test_ephemeral_hub_routes_updates_isolates_failures_and_cleans_up():
    hub = _EphemeralHub()
    received: list[EphemeralUpdate] = []
    other_session: list[EphemeralUpdate] = []

    def failing_subscriber(update: EphemeralUpdate) -> None:
        raise RuntimeError(f"boom on {update.call_id}")

    unsub_fail = hub.subscribe("s1", failing_subscriber)
    unsub_ok = hub.subscribe("s1", received.append)
    unsub_other = hub.subscribe("s2", other_session.append)

    assert hub.has_subscribers("s1")
    assert hub.has_subscribers("s2")
    assert not hub.has_subscribers("s3")

    with _bind_ephemeral_hub(hub):
        assert has_ephemeral_subscribers("s1")
        assert not has_ephemeral_subscribers("s3")

        emit_ephemeral(
            EphemeralUpdate(
                session_id="s1",
                call_id="m1",
                kind="model_delta",
                text="Hello ",
                timestamp=datetime.now(UTC),
            )
        )
        ctx = ToolContext(
            session_id="s1",
            call_id="t1",
            _emit=emit_ephemeral,
        )
        ctx.emit_progress("step 1", data={"percent": 50})

    # Subscriber errors never abort delivery to sibling subscribers
    assert len(received) == 2
    assert received[0].kind == "model_delta"
    assert received[0].text == "Hello "
    assert received[1].kind == "tool_progress"
    assert received[1].text == "step 1"
    assert received[1].data == {"percent": 50}
    assert other_session == []

    # Unsubscribing cleans up session subscription state
    unsub_fail()
    unsub_ok()
    unsub_other()
    assert not hub.has_subscribers("s1")
    assert not hub.has_subscribers("s2")

    # Calling emit_progress or emit_ephemeral outside a bound hub is a safe no-op
    standalone_ctx = ToolContext(session_id="s1", call_id="c-standalone")
    standalone_ctx.emit_progress("ignored safely")
    emit_ephemeral(EphemeralUpdate(session_id="s1", call_id="m2", kind="model_delta", text="x"))
    assert len(received) == 2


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
