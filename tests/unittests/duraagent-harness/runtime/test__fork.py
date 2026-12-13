"""Unit tests for event-sourced Session fork boundary validation and history projection."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from duraagent.harness.domain import (
    CallOrigin,
    CallReportTransformedEvent,
    CallStartedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelSettings,
    ModelToolCall,
    Session,
    SessionChoices,
    SessionCreatedEvent,
    SessionMetadataUpdatedEvent,
    ToolCallRequestEvent,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.domain.repositories import HistoryEntry
from duraagent.harness.domain.value_objects import (
    InterceptorBinding,
    SessionBinding,
    ToolResultSpec,
)
from duraagent.harness.runtime import (
    FORK_SOURCE_METADATA_KEY,
    InvalidForkBoundaryError,
    ModelResponse,
    prepare_fork_history,
    session_fork_source,
)
from tests._support.spec import spec

T0 = datetime(2026, 4, 1, 12, 0, tzinfo=UTC)


def _entries(events: list) -> tuple[HistoryEntry, ...]:
    return tuple(HistoryEntry(index=i, event=ev, recorded_at=T0) for i, ev in enumerate(events))


def _base_events(session_id: str = "src-1") -> list:
    return [
        SessionCreatedEvent(
            event_id="e-0",
            session_id=session_id,
            config=SessionChoices(model=ModelSettings(name="mock/vendor/m1")),
            metadata={"title": "Original", "tag": "alpha"},
        ),
        UserInputEvent(event_id="e-1", session_id=session_id, content="hello"),
        ModelCallRequestEvent(
            event_id="e-2",
            session_id=session_id,
            call_id="m-1",
            causation_id="e-1",
            correlation_id="e-1",
        ),
        CallStartedEvent(
            event_id="e-3",
            session_id=session_id,
            call_id="m-1",
            causation_id="e-2",
            correlation_id="e-1",
        ),
        ModelResultEvent(
            event_id="e-4",
            session_id=session_id,
            call_id="m-1",
            outcome="succeeded",
            content="hi there",
            causation_id="e-3",
            correlation_id="e-1",
        ),
    ]


@spec(
    given="a valid fork boundary",
    when="forked",
    then="events rebind and record fork lineage",
)
def test_prepare_fork_history_at_valid_boundary_rebinds_and_records_lineage():
    history = _entries(_base_events("src-1"))

    fork_seq, projected = prepare_fork_history(
        source_session_id="src-1",
        source_history=history,
        target_session_id="fork-1",
        up_to_sequence=4,
        metadata={"title": "Branch A"},
        fork_event_id="fork-meta-1",
        recorded_at=T0,
    )

    assert fork_seq == 4
    assert len(projected) == 6  # 0..4 copied + metadata event at 5
    assert all(entry.event.session_id == "fork-1" for entry in projected)
    assert [entry.index for entry in projected] == [0, 1, 2, 3, 4, 5]

    replayed = Session.replay(entry.event for entry in projected)
    assert replayed.session_id == "fork-1"
    assert replayed.metadata["title"] == "Branch A"
    assert replayed.metadata["tag"] == "alpha"
    source = session_fork_source(replayed.metadata)
    assert source is not None
    assert source.parent_session_id == "src-1"
    assert source.fork_sequence == 4
    assert replayed.metadata[FORK_SOURCE_METADATA_KEY] == {
        "parent_session_id": "src-1",
        "fork_sequence": 4,
    }


@spec(
    given="an unfinished call or bad index",
    when="forked",
    then="InvalidForkBoundaryError fires",
)
def test_prepare_fork_history_rejects_unfinished_call_and_out_of_range():
    history = _entries(_base_events("src-1"))

    # Sequence 2 is right after ModelCallRequestEvent (call not finished)
    with pytest.raises(InvalidForkBoundaryError, match="unfinished Call"):
        prepare_fork_history(
            source_session_id="src-1",
            source_history=history,
            target_session_id="fork-bad",
            up_to_sequence=2,
            metadata=None,
            fork_event_id="fm-1",
            recorded_at=T0,
        )

    # Out-of-range sequences
    for bad_seq in (-1, 5, 99):
        with pytest.raises(InvalidForkBoundaryError, match="out of range"):
            prepare_fork_history(
                source_session_id="src-1",
                source_history=history,
                target_session_id="fork-bad",
                up_to_sequence=bad_seq,
                metadata=None,
                fork_event_id="fm-2",
                recorded_at=T0,
            )


@spec(
    given="pending tool calls",
    when="forked",
    then="it fails until after the tool result",
)
def test_prepare_fork_history_rejects_unaccepted_tool_calls_and_allows_after_tool_result():
    events = [
        SessionCreatedEvent(
            event_id="e-0",
            session_id="src-2",
            config=SessionChoices(model=ModelSettings(name="mock/vendor/m1")),
        ),
        UserInputEvent(event_id="e-1", session_id="src-2", content="run tool"),
        ModelCallRequestEvent(
            event_id="e-2",
            session_id="src-2",
            call_id="m-1",
            causation_id="e-1",
            correlation_id="e-1",
        ),
        CallStartedEvent(
            event_id="e-3",
            session_id="src-2",
            call_id="m-1",
            causation_id="e-2",
            correlation_id="e-1",
        ),
        ModelResultEvent(
            event_id="e-4",
            session_id="src-2",
            call_id="m-1",
            outcome="succeeded",
            content="",
            tool_calls=(ModelToolCall(tool_call_id="t-1", name="echo", arguments={"x": 1}),),
            causation_id="e-3",
            correlation_id="e-1",
        ),
        ToolCallRequestEvent(
            event_id="e-5",
            session_id="src-2",
            call_id="t-1",
            origin=CallOrigin(call_id="m-1", status="completed", point="result", key="t-1"),
            name="echo",
            arguments={"x": 1},
            causation_id="e-4",
            correlation_id="e-1",
        ),
        CallStartedEvent(
            event_id="e-6",
            session_id="src-2",
            call_id="t-1",
            result_spec=ToolResultSpec(),
            causation_id="e-5",
            correlation_id="e-1",
        ),
        ToolResultEvent(
            event_id="e-7",
            session_id="src-2",
            call_id="t-1",
            outcome="succeeded",
            result={"ok": True},
            received_at=T0,
            causation_id="e-6",
            correlation_id="e-1",
        ),
    ]
    history = _entries(events)

    # Right after ModelResultEvent with tool_calls -> unaccepted tool calls
    with pytest.raises(InvalidForkBoundaryError, match="uncompleted tool call"):
        prepare_fork_history(
            source_session_id="src-2",
            source_history=history,
            target_session_id="fork-mid",
            up_to_sequence=4,
            metadata=None,
            fork_event_id="fm-3",
            recorded_at=T0,
        )

    # After ToolResultEvent (index 7) -> valid!
    fork_seq, projected = prepare_fork_history(
        source_session_id="src-2",
        source_history=history,
        target_session_id="fork-ok",
        up_to_sequence=7,
        metadata=None,
        fork_event_id="fm-4",
        recorded_at=T0,
    )
    assert fork_seq == 7
    replayed = Session.replay(entry.event for entry in projected)
    assert replayed.session_id == "fork-ok"
    assert replayed.calls["t-1"].finished


@spec(
    given="an archived source and transformed report",
    when="forked",
    then="it rebinds cleanly",
)
def test_prepare_fork_history_rebinds_transformed_report_and_unarchives_archived_source():
    base = _base_events("src-3")
    created_with_binding = SessionCreatedEvent(
        event_id="e-0",
        session_id="src-3",
        config=SessionChoices(model=ModelSettings(name="mock/vendor/m1")),
        binding=SessionBinding(
            interceptors=(
                InterceptorBinding(
                    hook="model_call",
                    id="ext-1",
                    version="1.0",
                    phases=("after",),
                ),
            )
        ),
        metadata={"title": "Original"},
    )
    # CallReportTransformedEvent occurs after CallStartedEvent and before ModelResultEvent
    events = [
        created_with_binding,
        *base[1:4],
        CallReportTransformedEvent(
            event_id="e-transform",
            session_id="src-3",
            call_id="m-1",
            origin_id="ext-1",
            origin_version="1.0",
            hook="model_call",
            report=ModelResponse(
                session_id="src-3",
                call_id="m-1",
                content="transformed hi",
            ),
            causation_id="e-3",
            correlation_id="e-1",
        ),
        base[4],
        SessionMetadataUpdatedEvent(
            event_id="e-6",
            session_id="src-3",
            metadata={"archived": True, "archived_at": "2026-04-01T12:00:00Z"},
        ),
    ]
    history = _entries(events)

    fork_seq, projected = prepare_fork_history(
        source_session_id="src-3",
        source_history=history,
        target_session_id="fork-active",
        up_to_sequence=None,
        metadata=None,
        fork_event_id="fm-5",
        recorded_at=T0,
    )
    assert fork_seq == 6
    replayed = Session.replay(entry.event for entry in projected)
    assert replayed.session_id == "fork-active"
    assert "archived" not in replayed.metadata
    assert "archived_at" not in replayed.metadata
    transformed = projected[4].event
    assert isinstance(transformed, CallReportTransformedEvent)
    assert transformed.report.session_id == "fork-active"
