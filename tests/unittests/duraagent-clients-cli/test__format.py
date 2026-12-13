"""Unit tests for CLI ephemeral stream rendering and reconciliation."""

from __future__ import annotations

import io
import json

from duraagent.clients.cli import StreamRenderer, parser
from duraagent.services.protocol import EphemeralUpdateItem, HistoryItem
from tests._support.spec import spec


@spec(
    given="deltas and durable events",
    when="rendered as text",
    then="output is not duplicated",
)
def test_stream_renderer_plain_text_reconciles_model_and_tool_without_duplication():
    out = io.StringIO()
    renderer = StreamRenderer(out=out, json_output=False)

    # Stream model deltas
    for chunk in ("Hel", "lo ", "world"):
        renderer.handle_ephemeral(
            EphemeralUpdateItem(
                session_id="s1",
                call_id="m1",
                kind="model_delta",
                text=chunk,
                data=None,
                timestamp="2026-01-01T00:00:00+00:00",
            )
        )

    # Durable ModelResultEvent in versioned codec wire envelope -> zero duplication
    renderer.handle_event(
        HistoryItem(
            index=1,
            recorded_at="2026-01-01T00:00:01+00:00",
            event={
                "version": 1,
                "record": {
                    "type": "ModelResultEvent",
                    "fields": {
                        "session_id": "s1",
                        "call_id": "m1",
                        "content": "Hello world",
                    },
                },
            },
        )
    )

    # Tool progress followed by durable ToolResultEvent with codec-wrapped result dict
    renderer.handle_ephemeral(
        EphemeralUpdateItem(
            session_id="s1",
            call_id="t1",
            kind="tool_progress",
            text="fetching",
            data={"pct": 50},
            timestamp="2026-01-01T00:00:02+00:00",
        )
    )
    renderer.handle_event(
        HistoryItem(
            index=2,
            recorded_at="2026-01-01T00:00:03+00:00",
            event={
                "version": 1,
                "record": {
                    "type": "ToolResultEvent",
                    "fields": {
                        "session_id": "s1",
                        "call_id": "t1",
                        "outcome": "succeeded",
                        "result": {"object": {"ok": True}},
                    },
                },
            },
        )
    )

    text = out.getvalue()
    # Plain text only: no ANSI escape sequences
    assert "\x1b[" not in text
    assert text.count("Hello world") == 1
    assert '[tool_progress t1] fetching {"pct": 50}\n' in text
    assert '[tool_result t1 succeeded] {"ok": true}\n' in text


@spec(
    given="watch --json args and stream items",
    when="rendered",
    then="NDJSON lines are emitted",
)
def test_stream_renderer_json_outputs_ndjson_and_watch_subcommand_parses():
    args = parser().parse_args(["session", "watch", "s1", "--json"])
    assert args.resource == "session"
    assert args.action == "watch"
    assert args.session == "s1"
    assert args.json_output is True

    out = io.StringIO()
    renderer = StreamRenderer(out=out, json_output=True)
    renderer.handle_ephemeral(
        EphemeralUpdateItem(
            session_id="s1",
            call_id="m1",
            kind="model_delta",
            text="hi",
            data=None,
            timestamp="2026-01-01T00:00:00+00:00",
        )
    )
    renderer.handle_event(
        HistoryItem(
            index=0,
            recorded_at="2026-01-01T00:00:01+00:00",
            event={
                "version": 1,
                "record": {
                    "type": "ModelResultEvent",
                    "fields": {"session_id": "s1", "call_id": "m1", "content": "hi"},
                },
            },
        )
    )
    lines = [json.loads(line) for line in out.getvalue().strip().splitlines()]
    assert lines[0]["type"] == "ephemeral"
    assert lines[0]["item"]["text"] == "hi"
    assert lines[1]["type"] == "event"
    assert lines[1]["item"]["index"] == 0


@spec(
    given="cancel args and a TurnCancelledEvent",
    when="rendered",
    then="the reason is printed",
)
def test_stream_renderer_plain_text_renders_turn_cancelled_and_cancel_subcommand_parses():
    args = parser().parse_args(["session", "cancel", "s1", "--reason", "User requested stop"])
    assert args.resource == "session"
    assert args.action == "cancel"
    assert args.session == "s1"
    assert args.reason == "User requested stop"

    out = io.StringIO()
    renderer = StreamRenderer(out=out, json_output=False)
    renderer.handle_event(
        HistoryItem(
            index=3,
            recorded_at="2026-01-01T00:00:03+00:00",
            event={
                "version": 1,
                "record": {
                    "type": "TurnCancelledEvent",
                    "fields": {
                        "session_id": "s1",
                        "reason": "User requested stop",
                        "cancelled_call_ids": {"tuple": ["c1"]},
                    },
                },
            },
        )
    )
    text = out.getvalue()
    assert "\x1b[" not in text
    assert text == "[cancelled] User requested stop\n"
