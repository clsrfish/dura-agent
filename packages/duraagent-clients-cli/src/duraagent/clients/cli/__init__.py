"""Connect to a DuraAgent Service from the command line."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager
from typing import TextIO, cast

from aiohttp import ClientError
from jsonschema import ValidationError

from duraagent.services.protocol import EphemeralUpdateItem, HistoryItem, Json, RequestError

from ._wire import load_json
from .transport import Connection, HttpConnection, ServiceError

logger = logging.getLogger(__name__)


def _json_value(text: str) -> Json:
    try:
        return load_json(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _model_name(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("Model name must be nonblank")
    return value


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dura-agent", description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--runtime", default="main")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "models", help="Query models available from the selected Runtime's provider"
    )
    commands.add_parser(
        "sessions", help="List persisted Session identities in the selected Runtime"
    )
    create = commands.add_parser("create", help="Create a Session with fixed model choices")
    create.add_argument("session")
    create.add_argument("--model", required=True, type=_model_name)
    create.add_argument("--system-prompt", default=argparse.SUPPRESS)
    create.add_argument(
        "--reasoning-effort",
        default=argparse.SUPPRESS,
        type=lambda value: None if value == "null" else value,
        help="Override reasoning effort; null explicitly clears the global value",
    )
    create.add_argument(
        "--context-window-tokens",
        default=argparse.SUPPRESS,
        type=_json_value,
        help="Positive integer or null to clear the global value",
    )
    create.add_argument("--max-operations-per-run", default=argparse.SUPPRESS, type=int)
    create.add_argument(
        "--tools",
        default=argparse.SUPPRESS,
        type=_json_value,
        help="JSON tool-name list; [] selects none, null selects all available tools",
    )
    create.add_argument(
        "--extension-config",
        default=argparse.SUPPRESS,
        type=_json_value,
        help='Session overrides as JSON, e.g. {"builtin":{"require_approval":[]}}',
    )
    create.add_argument(
        "--metadata",
        default=argparse.SUPPRESS,
        type=_json_value,
        help='Initial Session metadata as JSON object, e.g. {"tag":"demo"}',
    )
    metadata = commands.add_parser(
        "metadata", help="Durably merge metadata into an existing Session"
    )
    metadata.add_argument("session")
    metadata.add_argument(
        "metadata",
        type=_json_value,
        help='Metadata patch as JSON object; null removes a key, e.g. {"tag":"v2","old":null}',
    )
    metadata.add_argument("--event-id", help="Stable identity for idempotent metadata update")
    send = commands.add_parser("send", help="Durably admit a message without waiting for execution")
    send.add_argument("session")
    send.add_argument("message")
    send.add_argument("--input-id", help="Stable identity for idempotent submission")
    for name, help_text in (
        ("resume", "Continue existing work without submitting a new message"),
        ("status", "View Session configuration, Calls and pending inputs"),
        ("history", "Read accepted Event history"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("session")
        if name == "resume":
            command.add_argument("--input-id", help="Stable identity for idempotent resume")
    receipt = commands.add_parser("receipt", help="Submit an external tool result")
    receipt.add_argument("session")
    receipt.add_argument("call_id")
    receipt.add_argument(
        "result", type=_json_value, help='Tool result as JSON; inquiry uses {"answer": ...}'
    )
    receipt.add_argument("--outcome", default="succeeded", choices=("succeeded", "failed"))
    external_event = commands.add_parser(
        "external-event",
        help="Durably admit a named external event into a Session's Agent Inbox",
    )
    external_event.add_argument("session")
    external_event.add_argument("source", help="External event source identifier")
    external_event.add_argument("name", help="External event name")
    external_event.add_argument("value", type=_json_value, help="External event payload as JSON")
    external_event.add_argument("--event-id", help="Stable identity for idempotent delivery")
    external_event.add_argument("--causation-id", help="Optional causing Event identity")
    external_event.add_argument("--correlation-id", help="Optional correlation identity")
    watch = commands.add_parser(
        "watch", help="Stream live ephemeral progress and committed Events for a Session"
    )
    watch.add_argument("session")
    watch.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit one JSON object per line instead of plain text",
    )
    return parser


def _unwrap_codec_value(value: object) -> object:
    if isinstance(value, list):
        return [_unwrap_codec_value(item) for item in value]
    if not isinstance(value, dict):
        return value
    keys = set(value)
    if keys == {"object"} and isinstance(value["object"], dict):
        return {k: _unwrap_codec_value(v) for k, v in value["object"].items()}
    if keys == {"tuple"} and isinstance(value["tuple"], list):
        return [_unwrap_codec_value(item) for item in value["tuple"]]
    if keys == {"datetime"} and isinstance(value["datetime"], str):
        return value["datetime"]
    if keys == {"type", "fields"} and isinstance(value["fields"], dict):
        return {k: _unwrap_codec_value(v) for k, v in value["fields"].items()}
    return {k: _unwrap_codec_value(v) for k, v in value.items()}


class StreamRenderer:
    """Plain-text or NDJSON live stream renderer that reconciles ephemeral deltas on commit."""

    def __init__(self, *, out: TextIO | None = None, json_output: bool = False) -> None:
        self._out = sys.stdout if out is None else out
        self._json_output = json_output
        self._streamed_model_text: dict[str, str] = {}
        self._open_line = False

    def reset_ephemeral(self) -> None:
        if self._open_line:
            self._out.write("\n")
            self._out.flush()
            self._open_line = False
        self._streamed_model_text.clear()

    def _finish_open_line(self) -> None:
        if self._open_line:
            self._out.write("\n")
            self._open_line = False

    def handle_ephemeral(self, item: EphemeralUpdateItem) -> None:
        if self._json_output:
            self._out.write(
                json.dumps({"type": "ephemeral", "item": item}, ensure_ascii=False, allow_nan=False)
                + "\n"
            )
            self._out.flush()
            return
        call_id = item["call_id"]
        if item["kind"] == "model_delta":
            text = item["text"] or ""
            if not text:
                return
            self._streamed_model_text[call_id] = self._streamed_model_text.get(call_id, "") + text
            self._out.write(text)
            self._out.flush()
            self._open_line = not text.endswith("\n")
        elif item["kind"] == "tool_progress":
            self._finish_open_line()
            parts: list[str] = []
            if item["text"]:
                parts.append(item["text"])
            if item["data"] is not None:
                parts.append(json.dumps(item["data"], ensure_ascii=False, allow_nan=False))
            detail = " ".join(parts) if parts else "in progress"
            self._out.write(f"[tool_progress {call_id}] {detail}\n")
            self._out.flush()

    def handle_event(self, item: HistoryItem) -> None:
        if self._json_output:
            self._out.write(
                json.dumps({"type": "event", "item": item}, ensure_ascii=False, allow_nan=False)
                + "\n"
            )
            self._out.flush()
            return
        event = item["event"]
        record = event.get("record")
        if not isinstance(record, dict):
            return
        event_type = record.get("type")
        fields = record.get("fields")
        if not isinstance(fields, dict):
            return
        if event_type == "ModelResultEvent":
            call_id = str(fields.get("call_id", ""))
            streamed = self._streamed_model_text.pop(call_id, "")
            content = fields.get("content")
            if isinstance(content, str):
                if streamed:
                    if content.startswith(streamed):
                        remaining = content[len(streamed) :]
                        if remaining:
                            self._out.write(remaining)
                            self._open_line = not remaining.endswith("\n")
                        self._finish_open_line()
                    else:
                        self._finish_open_line()
                        if content:
                            self._out.write(content)
                            if not content.endswith("\n"):
                                self._out.write("\n")
                elif content:
                    self._finish_open_line()
                    self._out.write(content)
                    if not content.endswith("\n"):
                        self._out.write("\n")
                self._out.flush()
            else:
                self._finish_open_line()
                self._out.flush()
        elif event_type == "ToolResultEvent":
            self._finish_open_line()
            call_id = str(fields.get("call_id", ""))
            outcome = str(fields.get("outcome", ""))
            unwrapped_result = _unwrap_codec_value(fields.get("result"))
            payload = json.dumps(unwrapped_result, ensure_ascii=False, allow_nan=False)
            self._out.write(f"[tool_result {call_id} {outcome}] {payload}\n")
            self._out.flush()


def _print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))


async def execute(args: argparse.Namespace, connection: Connection) -> int:
    """Run one command through the supplied connection."""
    if args.command == "models":
        _print(await connection.models())
        return 0
    if args.command == "sessions":
        _print(await connection.sessions())
        return 0
    if args.command == "history":
        _print(await connection.history(session_id=args.session))
        return 0
    if args.command == "status":
        _print(await connection.status(session_id=args.session))
        return 0
    if args.command == "watch":
        events_fn = getattr(connection, "events", None)
        if not callable(events_fn):
            raise RequestError(
                code="invalid_request",
                message="Configured connection does not support live event subscriptions",
            )
        subscribe = cast(
            Callable[..., AbstractAsyncContextManager[AsyncIterator[HistoryItem]]],
            events_fn,
        )
        renderer = StreamRenderer(json_output=bool(getattr(args, "json_output", False)))
        async with subscribe(
            session_id=args.session, on_ephemeral=renderer.handle_ephemeral
        ) as stream:
            async for item in stream:
                renderer.handle_event(item)
        return 0
    if args.command == "create":
        report = await connection.create(
            session_id=args.session,
            model=args.model,
            **{
                key: getattr(args, key)
                for key in (
                    "system_prompt",
                    "reasoning_effort",
                    "context_window_tokens",
                    "max_operations_per_run",
                    "tools",
                    "extension_config",
                    "metadata",
                )
                if hasattr(args, key)
            },
        )
    elif args.command == "metadata":
        report = await connection.update_metadata(
            session_id=args.session,
            metadata=args.metadata,
            event_id=args.event_id,
        )
    elif args.command == "send":
        report = await connection.send(
            session_id=args.session, content=args.message, input_id=args.input_id
        )
    elif args.command == "resume":
        report = await connection.resume(session_id=args.session, input_id=args.input_id)
    elif args.command == "receipt":
        report = await connection.submit_tool_result(
            session_id=args.session,
            call_id=args.call_id,
            outcome=args.outcome,
            result=args.result,
        )
    elif args.command == "external-event":
        report = await connection.submit_external_event(
            session_id=args.session,
            source=args.source,
            name=args.name,
            value=args.value,
            event_id=args.event_id,
            causation_id=args.causation_id,
            correlation_id=args.correlation_id,
        )
    else:
        raise RequestError(
            code="invalid_request", message=f"Unsupported client command: {args.command}"
        )
    _print(report)
    return 0


async def run(args: argparse.Namespace) -> int:
    try:
        connection = HttpConnection(
            args.url,
            runtime=args.runtime,
            token=os.environ.get("DURA_AGENT_TOKEN", ""),
        )
        return await execute(args, connection)
    except (RequestError, ServiceError, ClientError, ValueError, ValidationError, OSError) as error:
        logger.error("error: %s", str(error) or type(error).__name__)
        return 1


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        return 130
