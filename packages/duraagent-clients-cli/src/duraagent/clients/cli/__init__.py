"""Connect to a DuraAgent Service from the command line."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager
from typing import cast

from aiohttp import ClientError
from jsonschema import ValidationError

from duraagent.services.protocol import (
    HistoryItem,
    Json,
    RequestError,
    RuntimeObservationItem,
)

from ._chat import run_chat
from ._format import (
    RuntimeObservationRenderer,
    StreamRenderer,
    build_session_tree,
    filter_sessions,
    format_session_summary,
    format_session_tree,
)
from ._wire import load_json
from .transport import Connection, HttpConnection, ServiceError

logger = logging.getLogger(__name__)

__all__ = [
    "Connection",
    "HttpConnection",
    "RuntimeObservationRenderer",
    "ServiceError",
    "StreamRenderer",
    "execute",
    "main",
    "parser",
    "run",
    "run_chat",
]


def _json_value(text: str) -> Json:
    try:
        return load_json(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _json_object(text: str) -> dict[str, Json]:
    value = _json_value(text)
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("Expected a JSON object")
    return value


def _nonblank(label: str) -> Callable[[str], str]:
    def parse(value: str) -> str:
        if not value.strip():
            raise argparse.ArgumentTypeError(f"{label} must be nonblank")
        return value

    return parse


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="dura-agent", description=__doc__)
    root.add_argument("--url", default="http://127.0.0.1:8765")
    root.add_argument("--runtime", default="main")
    resources = root.add_subparsers(dest="resource", required=True)

    runtime_parser = resources.add_parser("runtime", help="Inspect or watch Runtime activity")
    runtime_actions = runtime_parser.add_subparsers(dest="action", required=True)
    runtime_list = runtime_actions.add_parser("list", help="List available Runtimes on the Service")
    runtime_list.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit JSON array instead of plain text lines",
    )
    runtime_watch = runtime_actions.add_parser(
        "watch", help="Stream live Runtime-level Session and sub-agent observations"
    )
    runtime_watch.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit one JSON object per line instead of plain text",
    )

    model_parser = resources.add_parser("model", help="Query available models")
    model_actions = model_parser.add_subparsers(dest="action", required=True)
    model_list = model_actions.add_parser(
        "list", help="Query models available from the selected Runtime's provider"
    )
    model_list.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit JSON array (default output format for model list)",
    )

    session_parser = resources.add_parser(
        "session", help="Create, inspect, and interact with Sessions"
    )
    session_actions = session_parser.add_subparsers(dest="action", required=True)

    session_list = session_actions.add_parser(
        "list", help="List persisted Sessions in the selected Runtime"
    )
    session_list.add_argument(
        "--tree",
        action="store_true",
        help="Render parent-to-child sub-agent hierarchy",
    )
    session_list.add_argument(
        "--mode",
        choices=("foreground", "background"),
        default=None,
        help="Filter by metadata.mode",
    )
    session_list.add_argument(
        "--attention",
        action="store_true",
        help="Filter to Sessions requiring attention",
    )
    session_list.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit structured JSON instead of plain text",
    )

    session_create = session_actions.add_parser(
        "create", help="Create a Session with fixed model choices"
    )
    session_create.add_argument(
        "session",
        nargs="?",
        default=None,
        type=_nonblank("Session ID"),
        help="Optional Session ID (defaults to a client-generated UUID v4)",
    )
    session_create.add_argument(
        "--session-id",
        dest="session_id_flag",
        default=None,
        type=_nonblank("Session ID"),
        help="Explicit Session ID for idempotent creation",
    )
    session_create.add_argument("--model", required=True, type=_nonblank("Model name"))
    session_create.add_argument(
        "--title",
        default=argparse.SUPPRESS,
        type=_nonblank("Title"),
        help="Optional human-readable title stored in metadata.title",
    )
    session_create.add_argument(
        "--mode",
        default=argparse.SUPPRESS,
        choices=("foreground", "background"),
        help="Optional mode stored in metadata.mode",
    )
    session_create.add_argument("--system-prompt", default=argparse.SUPPRESS)
    session_create.add_argument(
        "--reasoning-effort",
        default=argparse.SUPPRESS,
        type=lambda value: None if value == "null" else value,
        help="Override reasoning effort; null explicitly clears the global value",
    )
    session_create.add_argument(
        "--context-window-tokens",
        default=argparse.SUPPRESS,
        type=_json_value,
        help="Positive integer or null to clear the global value",
    )
    session_create.add_argument("--max-operations-per-run", default=argparse.SUPPRESS, type=int)
    session_create.add_argument(
        "--tools",
        default=argparse.SUPPRESS,
        type=_json_value,
        help="JSON tool-name list; [] selects none, null selects all available tools",
    )
    session_create.add_argument(
        "--extension-config",
        default=argparse.SUPPRESS,
        type=_json_value,
        help='Session overrides as JSON, e.g. {"builtin":{"require_approval":[]}}',
    )
    session_create.add_argument(
        "--metadata",
        default=argparse.SUPPRESS,
        type=_json_object,
        help='Initial Session metadata as JSON object, e.g. {"tag":"demo"}',
    )

    session_update = session_actions.add_parser(
        "update", help="Durably merge metadata into an existing Session"
    )
    session_update.add_argument("session")
    session_update.add_argument(
        "--title",
        default=argparse.SUPPRESS,
        type=_nonblank("Title"),
        help="Set metadata.title",
    )
    session_update.add_argument(
        "--mode",
        default=argparse.SUPPRESS,
        choices=("foreground", "background"),
        help="Set metadata.mode",
    )
    session_update.add_argument(
        "--metadata",
        default=argparse.SUPPRESS,
        type=_json_object,
        help='Metadata patch as JSON object; null removes a key, e.g. {"tag":"v2","old":null}',
    )
    session_update.add_argument(
        "--event-id",
        default=None,
        type=_nonblank("Event ID"),
        help="Stable identity for idempotent metadata update",
    )

    session_status = session_actions.add_parser(
        "status", help="View Session configuration, Calls and pending inputs"
    )
    session_status.add_argument("session")

    session_history = session_actions.add_parser("history", help="Read accepted Event history")
    session_history.add_argument("session")

    session_send = session_actions.add_parser(
        "send", help="Durably admit a message without waiting for execution"
    )
    session_send.add_argument("session")
    session_send.add_argument("message")
    session_send.add_argument(
        "--event-id",
        "--input-id",
        dest="event_id",
        default=None,
        type=_nonblank("Event ID"),
        help="Stable identity for idempotent submission (defaults to a client-generated UUID v4)",
    )

    session_external = session_actions.add_parser(
        "external-event",
        help="Durably admit a named external event into a Session's Agent Inbox",
    )
    session_external.add_argument("session")
    session_external.add_argument("source", help="External event source identifier")
    session_external.add_argument("name", help="External event name")
    session_external.add_argument("value", type=_json_value, help="External event payload as JSON")
    session_external.add_argument("--event-id", help="Stable identity for idempotent delivery")
    session_external.add_argument("--causation-id", help="Optional causing Event identity")
    session_external.add_argument("--correlation-id", help="Optional correlation identity")

    session_resume = session_actions.add_parser(
        "resume", help="Continue existing work without submitting a new message"
    )
    session_resume.add_argument("session")
    session_resume.add_argument(
        "--event-id",
        "--input-id",
        dest="event_id",
        default=None,
        type=_nonblank("Event ID"),
        help="Stable identity for idempotent resume",
    )

    session_watch = session_actions.add_parser(
        "watch", help="Stream live ephemeral progress and committed Events for a Session"
    )
    session_watch.add_argument("session")
    session_watch.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit one JSON object per line instead of plain text",
    )

    session_receipt = session_actions.add_parser("receipt", help="Submit an external tool result")
    session_receipt.add_argument("session")
    session_receipt.add_argument("call_id")
    session_receipt.add_argument(
        "result", type=_json_value, help='Tool result as JSON; inquiry uses {"answer": ...}'
    )
    session_receipt.add_argument("--outcome", default="succeeded", choices=("succeeded", "failed"))

    session_chat = session_actions.add_parser(
        "chat", help="Interactive chat session with inline inquiry and approval handling"
    )
    session_chat.add_argument("session")

    return root


def _print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))


def _merge_metadata(args: argparse.Namespace) -> dict[str, Json] | None:
    has_metadata = hasattr(args, "metadata")
    has_title = hasattr(args, "title")
    has_mode = hasattr(args, "mode")
    if not (has_metadata or has_title or has_mode):
        return None
    merged: dict[str, Json] = dict(args.metadata) if has_metadata else {}
    if has_title:
        merged["title"] = args.title
    if has_mode:
        merged["mode"] = args.mode
    return merged


def _resolve_create_session_id(args: argparse.Namespace) -> str:
    positional = getattr(args, "session", None)
    flag = getattr(args, "session_id_flag", None)
    if positional is not None and flag is not None and positional != flag:
        raise RequestError(
            code="invalid_request",
            message="Specify session_id either positionally or with --session-id, not both",
        )
    if flag is not None:
        return flag
    if positional is not None:
        return positional
    return str(uuid.uuid4())


async def execute(args: argparse.Namespace, connection: Connection) -> int:
    """Run one command through the supplied connection."""
    resource = getattr(args, "resource", None)
    action = getattr(args, "action", None)

    if resource == "runtime":
        if action == "list":
            runtimes = await connection.runtimes()
            if getattr(args, "json_output", False):
                _print(runtimes)
            else:
                for name in runtimes:
                    print(name)
            return 0
        if action == "watch":
            runtime_events_fn = getattr(connection, "runtime_events", None)
            if not callable(runtime_events_fn):
                raise RequestError(
                    code="invalid_request",
                    message="Configured connection does not support runtime observation streams",
                )
            subscribe_runtime = cast(
                Callable[[], AbstractAsyncContextManager[AsyncIterator[RuntimeObservationItem]]],
                runtime_events_fn,
            )
            renderer = RuntimeObservationRenderer(
                json_output=bool(getattr(args, "json_output", False))
            )
            async with subscribe_runtime() as stream:
                async for item in stream:
                    renderer.handle_observation(item)
            return 0

    if resource == "model" and action == "list":
        _print(await connection.models())
        return 0

    if resource == "session":
        if action == "list":
            summaries = filter_sessions(
                await connection.sessions(),
                mode=getattr(args, "mode", None),
                attention_only=bool(getattr(args, "attention", False)),
            )
            use_tree = bool(getattr(args, "tree", False))
            use_json = bool(getattr(args, "json_output", False))
            if use_json:
                _print(build_session_tree(summaries) if use_tree else summaries)
            elif use_tree:
                for line in format_session_tree(build_session_tree(summaries)):
                    print(line)
            else:
                for summary in summaries:
                    print(format_session_summary(summary))
            return 0

        if action == "create":
            session_id = _resolve_create_session_id(args)
            overrides: dict[str, object] = {
                key: getattr(args, key)
                for key in (
                    "system_prompt",
                    "reasoning_effort",
                    "context_window_tokens",
                    "max_operations_per_run",
                    "tools",
                    "extension_config",
                )
                if hasattr(args, key)
            }
            metadata = _merge_metadata(args)
            if metadata is not None:
                overrides["metadata"] = metadata
            report = await connection.create(
                session_id=session_id,
                model=args.model,
                **overrides,  # type: ignore[arg-type]
            )
            _print(report)
            return 0

        if action == "update":
            metadata = _merge_metadata(args)
            if metadata is None:
                raise RequestError(
                    code="invalid_request",
                    message="Specify at least one of --title, --mode, or --metadata",
                )
            report = await connection.update_metadata(
                session_id=args.session,
                metadata=metadata,
                event_id=args.event_id,
            )
            _print(report)
            return 0

        if action == "status":
            _print(await connection.status(session_id=args.session))
            return 0

        if action == "history":
            _print(await connection.history(session_id=args.session))
            return 0

        if action == "send":
            event_id = args.event_id if args.event_id is not None else str(uuid.uuid4())
            report = await connection.send(
                session_id=args.session,
                content=args.message,
                input_id=event_id,
            )
            _print(report)
            return 0

        if action == "external-event":
            report = await connection.submit_external_event(
                session_id=args.session,
                source=args.source,
                name=args.name,
                value=args.value,
                event_id=args.event_id,
                causation_id=args.causation_id,
                correlation_id=args.correlation_id,
            )
            _print(report)
            return 0

        if action == "resume":
            report = await connection.resume(session_id=args.session, input_id=args.event_id)
            _print(report)
            return 0

        if action == "watch":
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

        if action == "receipt":
            report = await connection.submit_tool_result(
                session_id=args.session,
                call_id=args.call_id,
                outcome=args.outcome,
                result=args.result,
            )
            _print(report)
            return 0

        if action == "chat":
            return await run_chat(connection, session_id=args.session)

    command_label = f"{resource} {action}".strip() if resource or action else str(args)
    raise RequestError(
        code="invalid_request", message=f"Unsupported client command: {command_label}"
    )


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
