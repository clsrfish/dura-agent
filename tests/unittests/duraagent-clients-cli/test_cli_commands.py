"""CLI command parsing, help text, and plain-text/JSON output contracts."""

import argparse
import asyncio
import io
import json
import logging
import uuid
from contextlib import asynccontextmanager
from copy import deepcopy
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import ClientConnectionError
from jsonschema import ValidationError

from duraagent.clients import cli
from duraagent.clients.cli.transport import Connection, ServiceError
from duraagent.services.protocol import (
    EphemeralUpdateItem,
    HistoryItem,
    RequestError,
    RuntimeObservationItem,
    SessionSummary,
)
from tests._support.cli_resources import snapshot as snapshot
from tests._support.spec import spec


def _summary(
    session_id: str,
    *,
    state: str = "idle",
    metadata: dict | None = None,
    needs_attention: bool = False,
    last_wake_source: str | None = None,
) -> SessionSummary:
    return {
        "session_id": session_id,
        "model": "github-copilot/openai/model",
        "metadata": {} if metadata is None else metadata,
        "execution_state": state,  # type: ignore[typeddict-item]
        "waiting_call_count": 1 if needs_attention else 0,
        "pending_input_count": 0,
        "last_wake_source": last_wake_source,
        "needs_attention": needs_attention,
        "can_resume": False,
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
    }


@spec(
    given="a CLI command",
    when="executed",
    then="only the matching protocol method is called",
)
@pytest.mark.parametrize(
    ("arguments", "method", "parameters"),
    [
        (["model", "list", "--json"], "models", {}),
        (["session", "list", "--json"], "sessions", {}),
        (
            [
                "session",
                "create",
                "--session-id",
                "session",
                "--model",
                "github-copilot/openai/model",
            ],
            "create",
            {
                "session_id": "session",
                "model": "github-copilot/openai/model",
            },
        ),
        (
            [
                "session",
                "create",
                "--session-id",
                "explicit-id",
                "--model",
                "github-copilot/openai/model",
                "--title",
                "Research",
                "--metadata",
                '{"tag":"v1","title":"old"}',
            ],
            "create",
            {
                "session_id": "explicit-id",
                "model": "github-copilot/openai/model",
                "metadata": {"tag": "v1", "title": "Research"},
            },
        ),
        (
            [
                "session",
                "update",
                "session",
                "--title",
                "Renamed",
                "--metadata",
                '{"tag":"v2","old":null}',
                "--event-id",
                "evt-1",
            ],
            "update_metadata",
            {
                "session_id": "session",
                "metadata": {"tag": "v2", "old": None, "title": "Renamed"},
                "event_id": "evt-1",
            },
        ),
        (
            ["session", "send", "session", "message", "--event-id", "input"],
            "send",
            {"session_id": "session", "content": "message", "input_id": "input"},
        ),
        (
            ["session", "send", "session", "message", "--input-id", "input"],
            "send",
            {"session_id": "session", "content": "message", "input_id": "input"},
        ),
        (["session", "resume", "session"], "resume", {"session_id": "session", "input_id": None}),
        (["session", "status", "session"], "status", {"session_id": "session"}),
        (["session", "history", "session"], "history", {"session_id": "session"}),
        (
            ["session", "resume", "session", "--event-id", "resume-1"],
            "resume",
            {"session_id": "session", "input_id": "resume-1"},
        ),
        (
            ["session", "receipt", "session", "call", '{"total":5}'],
            "submit_tool_result",
            {
                "session_id": "session",
                "call_id": "call",
                "outcome": "succeeded",
                "result": {"total": 5},
            },
        ),
        (
            [
                "session",
                "external-event",
                "session",
                "webhook",
                "pr.opened",
                '{"pr":42}',
                "--event-id",
                "ext-1",
                "--causation-id",
                "cause-1",
                "--correlation-id",
                "corr-1",
            ],
            "submit_external_event",
            {
                "session_id": "session",
                "source": "webhook",
                "name": "pr.opened",
                "value": {"pr": 42},
                "event_id": "ext-1",
                "causation_id": "cause-1",
                "correlation_id": "corr-1",
            },
        ),
    ],
)
async def test_cli_uses_only_protocol_operations(arguments, method, parameters, snapshot, capsys):
    connection = Mock(spec_set=Connection)
    response = (
        []
        if method in {"models", "sessions", "history"}
        else snapshot
        if method in {"create", "status"}
        else _summary("session")
        if method == "update_metadata"
        else {"session_id": "session", "event_id": "input", "created": True}
    )
    getattr(connection, method).return_value = response
    assert await cli.execute(cli.parser().parse_args(arguments), connection) == 0
    assert json.loads(capsys.readouterr().out) == response
    getattr(connection, method).assert_awaited_once_with(**parameters)
    assert len(connection.mock_calls) == 1


@spec(
    given="session create without --session-id",
    when="run",
    then="a UUID4 session ID is used",
)
async def test_session_create_generates_uuid4_when_id_omitted(snapshot, capsys):
    connection = Mock(spec_set=Connection)
    connection.create.return_value = snapshot
    args = cli.parser().parse_args(["session", "create", "--model", "github-copilot/openai/model"])
    assert await cli.execute(args, connection) == 0
    called_id = connection.create.await_args.kwargs["session_id"]
    parsed = uuid.UUID(called_id)
    assert parsed.version == 4
    assert json.loads(capsys.readouterr().out) == snapshot


@spec(
    given="a positional session ID on session create",
    when="parsed",
    then="it exits with 2",
)
def test_session_create_rejects_positional_session_id():
    with pytest.raises(SystemExit) as caught:
        cli.parser().parse_args(["session", "create", "pos-id", "--model", "m/v/x"])
    assert caught.value.code == 2


@spec(
    given="session send without --event-id",
    when="run",
    then="a UUID4 input_id is generated",
)
async def test_session_send_generates_uuid4_event_id_when_omitted(capsys):
    connection = Mock(spec_set=Connection)
    connection.send.return_value = {"session_id": "s1", "event_id": "generated", "created": True}
    args = cli.parser().parse_args(["session", "send", "s1", "hello"])
    assert await cli.execute(args, connection) == 0
    called_event_id = connection.send.await_args.kwargs["input_id"]
    assert uuid.UUID(called_event_id).version == 4


@spec(
    given="session update without metadata flags",
    when="run",
    then="invalid_request is raised",
)
async def test_session_update_requires_at_least_one_metadata_field():
    connection = Mock(spec_set=Connection)
    args = cli.parser().parse_args(["session", "update", "s1"])
    with pytest.raises(RequestError) as caught:
        await cli.execute(args, connection)
    assert caught.value.code == "invalid_request"
    assert connection.mock_calls == []


@spec(
    given="--mode on session update",
    when="parsed",
    then="argparse exits with code 2",
)
def test_session_update_rejects_mode_flag():
    with pytest.raises(SystemExit) as caught:
        cli.parser().parse_args(["session", "update", "s1", "--mode", "background"])
    assert caught.value.code == 2


@spec(
    given="--mode or --system-prompt on session create",
    when="parsed",
    then="it exits with 2",
)
@pytest.mark.parametrize(
    "extra",
    [
        ["--mode", "background"],
        ["--system-prompt", "override"],
    ],
)
def test_session_create_rejects_mode_and_system_prompt_flags(extra):
    with pytest.raises(SystemExit) as caught:
        cli.parser().parse_args(["session", "create", "--model", "m/v/x", *extra])
    assert caught.value.code == 2


@spec(
    given="models from the connection",
    when="listing models",
    then="plain text or JSON prints",
)
async def test_model_list_outputs_plain_text_by_default_and_json_when_requested(capsys):
    models = [
        {
            "name": "work/openai/gpt-4.1",
            "provider_id": "work",
            "provider_type": "openai",
            "vendor": "openai",
            "model_id": "gpt-4.1",
        },
        {
            "name": "personal/anthropic/claude-sonnet",
            "provider_id": "personal",
            "provider_type": "anthropic",
            "vendor": "anthropic",
            "model_id": "claude-sonnet",
        },
    ]
    connection = Mock(spec_set=Connection)
    connection.models.return_value = models

    assert await cli.execute(cli.parser().parse_args(["model", "list"]), connection) == 0
    plain = capsys.readouterr().out
    assert "\x1b[" not in plain
    assert plain == "work/openai/gpt-4.1\npersonal/anthropic/claude-sonnet\n"

    assert await cli.execute(cli.parser().parse_args(["model", "list", "--json"]), connection) == 0
    assert json.loads(capsys.readouterr().out) == models


@spec(
    given="nested sessions",
    when="listing with tree or filter flags",
    then="output matches",
)
async def test_session_list_filters_and_renders_plain_text_and_tree(capsys):
    root = _summary(
        "root-1",
        state="running",
        metadata={"title": "Main Task", "mode": "foreground"},
        last_wake_source="user",
    )
    child = _summary(
        "child-1",
        state="waiting",
        metadata={
            "title": "Sub Worker",
            "mode": "background",
            "duraagent.subagent": {
                "parent_session_id": "root-1",
                "spawn_call_id": "call-1",
                "depth": 1,
                "name": "researcher",
            },
        },
        needs_attention=True,
        last_wake_source="builtin.subagents",
    )
    grandchild = _summary(
        "grandchild-1",
        state="idle",
        metadata={
            "mode": "background",
            "duraagent.subagent": {
                "parent_session_id": "child-1",
                "spawn_call_id": "call-2",
                "depth": 2,
            },
        },
    )
    connection = Mock(spec_set=Connection)
    connection.sessions.return_value = [root, child, grandchild]

    # Plain tree view
    assert (
        await cli.execute(cli.parser().parse_args(["session", "list", "--tree"]), connection) == 0
    )
    out = capsys.readouterr().out
    assert "\x1b[" not in out
    assert not any(ch in out for ch in "─│├└┌┐┘┴┬┼")
    lines = out.splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("root-1 state=running mode=foreground attention=no wake=user")
    assert 'title="Main Task"' in lines[0]
    assert lines[1].startswith("  - child-1 state=waiting mode=background attention=yes")
    assert "parent=root-1" in lines[1] and "subagent=researcher" in lines[1]
    assert lines[2].startswith("    - grandchild-1 state=idle mode=background attention=no")

    # Structured JSON tree view
    assert (
        await cli.execute(
            cli.parser().parse_args(["session", "list", "--tree", "--json"]), connection
        )
        == 0
    )
    tree = json.loads(capsys.readouterr().out)
    assert len(tree) == 1
    assert tree[0]["session"]["session_id"] == "root-1"
    assert tree[0]["children"][0]["session"]["session_id"] == "child-1"
    assert tree[0]["children"][0]["children"][0]["session"]["session_id"] == "grandchild-1"

    # --mode filter
    assert (
        await cli.execute(
            cli.parser().parse_args(["session", "list", "--mode", "background", "--json"]),
            connection,
        )
        == 0
    )
    bg = json.loads(capsys.readouterr().out)
    assert [item["session_id"] for item in bg] == ["child-1", "grandchild-1"]

    # --attention filter
    assert (
        await cli.execute(
            cli.parser().parse_args(["session", "list", "--attention", "--json"]), connection
        )
        == 0
    )
    attn = json.loads(capsys.readouterr().out)
    assert [item["session_id"] for item in attn] == ["child-1"]


@spec(
    given="runtime observations",
    when="running runtime watch",
    then="plain text or NDJSON prints",
)
async def test_runtime_watch_renders_plain_text_and_ndjson(capsys):
    observations: list[RuntimeObservationItem] = [
        {
            "kind": "session_created",
            "session_id": "s1",
            "summary": _summary(
                "s1", state="idle", metadata={"title": "Ops", "mode": "foreground"}
            ),
            "timestamp": "2026-01-01T00:00:00+00:00",
        },
        {
            "kind": "session_metadata_updated",
            "session_id": "s1",
            "summary": _summary(
                "s1", state="idle", metadata={"title": "Ops v2", "mode": "background"}
            ),
            "timestamp": "2026-01-01T00:00:01+00:00",
        },
        {
            "kind": "session_state_changed",
            "session_id": "s1",
            "summary": _summary(
                "s1",
                state="waiting",
                metadata={"title": "Ops v2", "mode": "background"},
                needs_attention=True,
                last_wake_source="user",
            ),
            "timestamp": "2026-01-01T00:00:02+00:00",
        },
    ]

    @asynccontextmanager
    async def runtime_events():
        async def stream():
            for item in observations:
                yield item

        yield stream()

    connection = Mock(spec_set=Connection)
    connection.runtime_events.side_effect = runtime_events

    assert await cli.execute(cli.parser().parse_args(["runtime", "watch"]), connection) == 0
    plain = capsys.readouterr().out
    assert "\x1b[" not in plain
    lines = plain.splitlines()
    assert len(lines) == 3
    assert "session_created s1 state=idle mode=foreground attention=no" in lines[0]
    assert "session_metadata_updated s1 state=idle mode=background" in lines[1]
    assert (
        "session_state_changed s1 state=waiting mode=background attention=yes wake=user" in lines[2]
    )

    assert (
        await cli.execute(cli.parser().parse_args(["runtime", "watch", "--json"]), connection) == 0
    )
    ndjson = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert ndjson == observations


@spec(
    given="a pending inquiry",
    when="chatting inline",
    then="replies resolve it then send input",
)
async def test_session_chat_handles_inline_inquiry_and_messages(snapshot):
    waiting_snapshot = deepcopy(snapshot)
    waiting_snapshot["calls"] = [
        {
            "call_id": "inq-initial",
            "kind": "tool",
            "status": "executing",
            "waiting": True,
            "request": {
                "version": 1,
                "record": {
                    "type": "ToolCallRequestEvent",
                    "fields": {
                        "call_id": "inq-initial",
                        "name": "inquire",
                        "arguments": {
                            "object": {"prompt": "Allow tool 'rm'? Answer true or false."}
                        },
                    },
                },
            },
            "start": {
                "version": 1,
                "record": {"type": "CallStartedEvent", "fields": {"call_id": "inq-initial"}},
            },
            "result": None,
            "attempt_failure": None,
            "retry": None,
        }
    ]

    @asynccontextmanager
    async def events(*, session_id: str, on_ephemeral=None):
        if on_ephemeral is not None:
            on_ephemeral(
                EphemeralUpdateItem(
                    session_id=session_id,
                    call_id="m1",
                    kind="model_delta",
                    text="Done",
                    data=None,
                    timestamp="2026-01-01T00:00:00+00:00",
                )
            )

        async def stream():
            yield HistoryItem(
                index=1,
                recorded_at="2026-01-01T00:00:01+00:00",
                event={
                    "version": 1,
                    "record": {
                        "type": "ModelResultEvent",
                        "fields": {"session_id": session_id, "call_id": "m1", "content": "Done"},
                    },
                },
            )

        yield stream()

    connection = Mock(spec_set=Connection)
    connection.status.return_value = waiting_snapshot
    connection.events.side_effect = events
    connection.submit_tool_result.return_value = {
        "session_id": "demo",
        "event_id": "e1",
        "created": True,
    }
    connection.send.return_value = {"session_id": "demo", "event_id": "e2", "created": True}

    async def user_lines():
        yield "true"
        yield "follow up question"
        yield "/quit"

    out, err = io.StringIO(), io.StringIO()
    code = await cli.run_chat(connection, session_id="demo", lines=user_lines(), out=out, err=err)
    assert code == 0
    output = out.getvalue()
    assert "[inquiry inq-initial] Allow tool 'rm'? Answer true or false." in output
    assert "Done" in output
    assert "\x1b[" not in output
    connection.submit_tool_result.assert_awaited_once_with(
        session_id="demo",
        call_id="inq-initial",
        result={"answer": True},
        outcome="succeeded",
    )
    connection.send.assert_awaited_once()
    assert connection.send.await_args.kwargs["session_id"] == "demo"
    assert connection.send.await_args.kwargs["content"] == "follow up question"
    assert uuid.UUID(connection.send.await_args.kwargs["input_id"]).version == 4


@spec(
    given="inflight and live inquiries",
    when="chatting",
    then="events subscribe first and resolve",
)
async def test_session_chat_handles_live_and_inflight_inquiries(snapshot):
    call_order: list[str] = []
    inflight_snapshot = deepcopy(snapshot)
    inflight_snapshot["calls"] = [
        {
            "call_id": "inq-inflight",
            "kind": "tool",
            "status": "requested",
            "waiting": False,
            "request": {
                "version": 1,
                "record": {
                    "type": "ToolCallRequestEvent",
                    "fields": {
                        "call_id": "inq-inflight",
                        "name": "inquire",
                        "arguments": {"object": {"prompt": "Confirm inflight step?"}},
                    },
                },
            },
            "start": None,
            "result": None,
            "attempt_failure": None,
            "retry": None,
        }
    ]
    delivered = asyncio.Event()

    async def status(*, session_id: str):
        call_order.append("status")
        return inflight_snapshot

    @asynccontextmanager
    async def events(*, session_id: str, on_ephemeral=None):
        call_order.append("events")

        async def stream():
            yield HistoryItem(
                index=1,
                recorded_at="2026-01-01T00:00:01+00:00",
                event={
                    "version": 1,
                    "record": {
                        "type": "CallStartedEvent",
                        "fields": {"session_id": session_id, "call_id": "inq-inflight"},
                    },
                },
            )
            yield HistoryItem(
                index=2,
                recorded_at="2026-01-01T00:00:02+00:00",
                event={
                    "version": 1,
                    "record": {
                        "type": "ToolCallRequestEvent",
                        "fields": {
                            "session_id": session_id,
                            "call_id": "inq-live",
                            "name": "inquire",
                            "arguments": {"object": {"prompt": "Approve live deploy?"}},
                        },
                    },
                },
            )
            yield HistoryItem(
                index=3,
                recorded_at="2026-01-01T00:00:03+00:00",
                event={
                    "version": 1,
                    "record": {
                        "type": "CallStartedEvent",
                        "fields": {"session_id": session_id, "call_id": "inq-live"},
                    },
                },
            )
            delivered.set()

        yield stream()

    connection = Mock(spec_set=Connection)
    connection.status.side_effect = status
    connection.events.side_effect = events
    connection.submit_tool_result.return_value = {
        "session_id": "demo",
        "event_id": "e1",
        "created": True,
    }

    async def user_lines():
        await delivered.wait()
        yield "yes"
        yield "false"
        yield "/quit"

    out, err = io.StringIO(), io.StringIO()
    code = await cli.run_chat(connection, session_id="demo", lines=user_lines(), out=out, err=err)
    assert code == 0
    assert call_order == ["events", "status"]
    output = out.getvalue()
    assert "[inquiry inq-inflight] Confirm inflight step?" in output
    assert "[inquiry inq-live] Approve live deploy?" in output
    assert connection.submit_tool_result.await_count == 2
    assert connection.submit_tool_result.await_args_list[0].kwargs == {
        "session_id": "demo",
        "call_id": "inq-inflight",
        "result": {"answer": "yes"},
        "outcome": "succeeded",
    }
    assert connection.submit_tool_result.await_args_list[1].kwargs == {
        "session_id": "demo",
        "call_id": "inq-live",
        "result": {"answer": False},
        "outcome": "succeeded",
    }


@spec(
    given="session resume",
    when="executed",
    then="the receipt prints without extra calls",
)
@pytest.mark.parametrize("created", [False, True])
async def test_client_reports_admission_without_querying_or_waiting(created, capsys):
    connection = Mock(spec_set=Connection)
    receipt = {"session_id": "session", "event_id": "resume", "created": created}
    connection.resume.return_value = receipt
    assert (
        await cli.execute(cli.parser().parse_args(["session", "resume", "session"]), connection)
        == 0
    )
    assert json.loads(capsys.readouterr().out) == receipt
    assert len(connection.mock_calls) == 1


@spec(
    given="two protocol connections",
    when="switching endpoints",
    then="each call uses its target",
)
async def test_client_can_change_protocol_endpoints_without_a_core(snapshot, capsys):
    first, second = Mock(spec_set=Connection), Mock(spec_set=Connection)
    first.status.return_value = deepcopy(snapshot)
    second.status.return_value = deepcopy(snapshot)
    second.status.return_value["config"]["model"]["name"] = "github-copilot/openai/second"
    arguments = cli.parser().parse_args(["session", "status", "session"])
    for connection in (first, second, first):
        assert await cli.execute(arguments, connection) == 0
        assert json.loads(capsys.readouterr().out) == connection.status.return_value
    assert first.status.await_count == 2 and second.status.await_count == 1


@spec(
    given="a connection raising LookupError",
    when="executed",
    then="it raises with no stdout",
)
async def test_protocol_errors_are_not_replaced_by_success_output(capsys):
    connection = Mock(spec_set=Connection)
    connection.resume.side_effect = LookupError("Unknown Session")
    with pytest.raises(LookupError, match="Unknown Session"):
        await cli.execute(cli.parser().parse_args(["session", "resume", "missing"]), connection)
    assert capsys.readouterr().out == ""


@spec(
    given="a request failure in cli.run",
    when="run",
    then="it logs the error and returns 1",
)
@pytest.mark.parametrize(
    "failure",
    [
        RequestError(code="session_not_found", message="Unknown Session"),
        ServiceError("HTTP 500: Internal service failure"),
        ClientConnectionError("Connection lost"),
        ValueError("Invalid response"),
        ValidationError("Invalid resource"),
        OSError("Socket unavailable"),
        TimeoutError(),
    ],
)
async def test_cli_request_failures_are_logged_without_success_output(
    failure, monkeypatch, capsys, caplog
):
    connection = Mock(spec_set=Connection)
    connection.models.side_effect = failure
    monkeypatch.setattr(cli, "HttpConnection", Mock(return_value=connection))
    assert await cli.run(cli.parser().parse_args(["model", "list"])) == 1
    assert caplog.record_tuples == [
        (cli.__name__, logging.ERROR, f"error: {str(failure) or type(failure).__name__}")
    ]
    assert capsys.readouterr() == ("", "")
    connection.models.assert_awaited_once_with()


@spec(
    given="cli.run raises KeyboardInterrupt",
    when="cli.main runs",
    then="it returns 130",
)
def test_cli_interrupt_preserves_exit_code(monkeypatch, capsys):
    run = AsyncMock(side_effect=KeyboardInterrupt)
    monkeypatch.setattr(cli, "run", run)
    assert cli.main(["model", "list"]) == 130
    run.assert_awaited_once()
    assert capsys.readouterr() == ("", "")


@spec(
    given="an unsupported command namespace",
    when="executed",
    then="RequestError is raised",
)
@pytest.mark.parametrize("resource,action", [("login", None), ("session", "unsupported")])
async def test_non_protocol_commands_cannot_trigger_execution(resource, action, capsys):
    connection = Mock(spec_set=Connection)
    with pytest.raises(RequestError):
        await cli.execute(argparse.Namespace(resource=resource, action=action), connection)
    assert connection.mock_calls == []
    assert capsys.readouterr().out == ""


@spec(
    given="extension list and update commands",
    when="run",
    then="output formats and empty fails",
)
async def test_extension_list_and_update_commands(capsys):
    connection = Mock(spec_set=Connection)
    connection.list_extensions.return_value = [
        {
            "id": "policy",
            "version": "1",
            "status": "active",
            "enabled": True,
            "config_schema": {},
            "defaults": {},
            "config": {"mode": "strict"},
            "reload_policy": "restart_required",
            "pending_restart": True,
        },
        {
            "id": "ghost",
            "version": None,
            "status": "missing",
            "enabled": True,
            "warning": "Extension not installed",
            "config_schema": {},
            "defaults": {},
            "config": {},
            "reload_policy": "restart_required",
            "pending_restart": False,
        },
    ]
    assert await cli.execute(cli.parser().parse_args(["extension", "list"]), connection) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0] == "policy status=active enabled=yes version=1 pending_restart=yes"
    assert lines[1] == 'ghost status=missing enabled=yes warning="Extension not installed"'

    connection.update_extension.return_value = {
        "extension": {
            "id": "policy",
            "version": "1",
            "status": "disabled",
            "enabled": False,
            "config_schema": {},
            "defaults": {},
            "config": {"mode": "relaxed"},
            "reload_policy": "restart_required",
            "pending_restart": True,
        },
        "removed": False,
        "restart_required": True,
    }
    assert (
        await cli.execute(
            cli.parser().parse_args(
                ["extension", "update", "policy", "--disable", "--config", '{"mode":"relaxed"}']
            ),
            connection,
        )
        == 0
    )
    assert (
        capsys.readouterr().out.strip() == "policy status=disabled enabled=no restart_required=yes"
    )
    connection.update_extension.assert_awaited_once_with(
        extension_id="policy",
        enabled=False,
        config={"mode": "relaxed"},
    )

    with pytest.raises(RequestError, match="Specify at least one"):
        await cli.execute(
            cli.parser().parse_args(["extension", "update", "policy"]),
            connection,
        )


@spec(
    given="binding and inbox-update commands",
    when="run",
    then="params forward and print cleanly",
)
async def test_session_binding_and_inbox_commands(snapshot, capsys):
    connection = Mock(spec_set=Connection)
    updated = deepcopy(snapshot)
    updated["version"] = 2
    updated["config"]["extension_config"] = {"builtin": {"require_approval": []}}
    connection.update_binding.return_value = updated

    assert (
        await cli.execute(
            cli.parser().parse_args(
                [
                    "session",
                    "binding",
                    "demo",
                    "--extension-config",
                    '{"builtin":{"require_approval":[]}}',
                    "--event-id",
                    "bind-1",
                ]
            ),
            connection,
        )
        == 0
    )
    assert capsys.readouterr().out.strip() == "session version=2 extensions=builtin"
    connection.update_binding.assert_awaited_once_with(
        session_id="demo",
        extension_config={"builtin": {"require_approval": []}},
        event_id="bind-1",
    )

    connection.update_pending_input.return_value = {
        "session_id": "demo",
        "event_id": "ev-1",
        "content": "revised text",
    }
    assert (
        await cli.execute(
            cli.parser().parse_args(["session", "inbox-update", "demo", "ev-1", "revised text"]),
            connection,
        )
        == 0
    )
    assert capsys.readouterr().out.strip() == 'demo event_id=ev-1 content="revised text"'
    connection.update_pending_input.assert_awaited_once_with(
        session_id="demo",
        event_id="ev-1",
        content="revised text",
    )

    connection.delete_pending_input.return_value = {
        "session_id": "demo",
        "event_id": "ev-1",
        "deleted": True,
    }
    assert (
        await cli.execute(
            cli.parser().parse_args(["session", "inbox-delete", "demo", "ev-1"]),
            connection,
        )
        == 0
    )
    assert capsys.readouterr().out.strip() == "demo event_id=ev-1 deleted=yes"
    connection.delete_pending_input.assert_awaited_once_with(
        session_id="demo",
        event_id="ev-1",
    )
