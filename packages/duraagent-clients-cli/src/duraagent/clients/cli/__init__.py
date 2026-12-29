"""Connect to a DuraAgent Service from the command line."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import cast

from aiohttp import ClientError, web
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
from .bridge import (
    BridgeConfigError,
    ChannelBridge,
    InMemoryBridgeStore,
    JsonFileBridgeStore,
    load_bridge_config,
)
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
    resources = root.add_subparsers(dest="resource", required=True)

    runtime_parser = resources.add_parser("runtime", help="Watch Runtime activity")
    runtime_actions = runtime_parser.add_subparsers(dest="action", required=True)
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
        "list", help="Query models available from the Service Runtime's provider"
    )
    model_list.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit JSON array instead of plain text lines",
    )

    extension_parser = resources.add_parser(
        "extension", help="Inspect and configure Runtime extensions"
    )
    extension_actions = extension_parser.add_subparsers(dest="action", required=True)
    extension_list = extension_actions.add_parser(
        "list", help="List discovered, active, disabled, and missing Runtime extensions"
    )
    extension_list.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit structured JSON instead of plain text",
    )
    extension_update = extension_actions.add_parser(
        "update",
        help="Enable, disable, or update persisted configuration for a Runtime extension",
        allow_abbrev=False,
    )
    extension_update.add_argument("extension_id", type=_nonblank("Extension ID"))
    ext_toggle = extension_update.add_mutually_exclusive_group()
    ext_toggle.add_argument("--enable", action="store_true", help="Enable the extension")
    ext_toggle.add_argument(
        "--disable", action="store_true", help="Disable (or remove missing) extension"
    )
    extension_update.add_argument(
        "--config",
        default=None,
        type=_json_object,
        help="Extension configuration JSON object",
    )
    extension_update.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit structured JSON instead of plain text",
    )
    extension_action = extension_actions.add_parser(
        "action",
        help="Invoke a control-plane action exposed by an active Runtime extension",
        allow_abbrev=False,
    )
    extension_action.add_argument("extension_id", type=_nonblank("Extension ID"))
    extension_action.add_argument("action_name", type=_nonblank("Action name"))
    extension_action.add_argument(
        "--arguments",
        default=None,
        type=_json_object,
        help="Action arguments as a JSON object",
    )

    session_parser = resources.add_parser(
        "session", help="Create, inspect, and interact with Sessions"
    )
    session_actions = session_parser.add_subparsers(dest="action", required=True)

    session_list = session_actions.add_parser(
        "list", help="List persisted Sessions in the Service Runtime"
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
        "--include-archived",
        action="store_true",
        help="Include soft-archived Sessions in results",
    )
    session_list.add_argument(
        "-q",
        "--query",
        default=None,
        help="Filter Sessions by title or Session ID substring",
    )
    session_list.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit structured JSON instead of plain text",
    )

    session_create = session_actions.add_parser(
        "create", help="Create a Session with fixed model choices", allow_abbrev=False
    )
    session_create.add_argument(
        "--session-id",
        default=None,
        type=_nonblank("Session ID"),
        help="Optional Session ID (defaults to a client-generated UUID v4)",
    )
    session_create.add_argument("--model", required=True, type=_nonblank("Model name"))
    session_create.add_argument(
        "--title",
        default=argparse.SUPPRESS,
        type=_nonblank("Title"),
        help="Optional human-readable title stored in metadata.title",
    )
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

    session_rename = session_actions.add_parser(
        "rename", help="Rename a Session by setting metadata.title"
    )
    session_rename.add_argument("session")
    session_rename.add_argument("title", type=_nonblank("Title"))
    session_rename.add_argument(
        "--event-id",
        default=None,
        type=_nonblank("Event ID"),
        help="Stable identity for idempotent rename",
    )
    session_rename.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit structured JSON instead of plain text",
    )

    session_archive = session_actions.add_parser(
        "archive", help="Soft-archive a Session without deleting its history"
    )
    session_archive.add_argument("session")
    session_archive.add_argument(
        "--event-id",
        default=None,
        type=_nonblank("Event ID"),
        help="Stable identity for idempotent archive",
    )
    session_archive.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit structured JSON instead of plain text",
    )

    session_unarchive = session_actions.add_parser(
        "unarchive", help="Restore a soft-archived Session"
    )
    session_unarchive.add_argument("session")
    session_unarchive.add_argument(
        "--event-id",
        default=None,
        type=_nonblank("Event ID"),
        help="Stable identity for idempotent unarchive",
    )
    session_unarchive.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit structured JSON instead of plain text",
    )

    session_fork = session_actions.add_parser(
        "fork",
        help="Fork a new independent Session from a historical sequence checkpoint",
        allow_abbrev=False,
    )
    session_fork.add_argument("session", help="Source Session ID to fork from")
    session_fork.add_argument(
        "--target-session-id",
        default=None,
        type=_nonblank("Target Session ID"),
        help="Optional target Session ID (defaults to a server-generated ID)",
    )
    session_fork.add_argument(
        "--up-to-sequence",
        default=None,
        type=int,
        help="Optional inclusive history sequence index to fork at (defaults to latest)",
    )
    session_fork.add_argument(
        "--title",
        default=argparse.SUPPRESS,
        type=_nonblank("Title"),
        help="Optional title for the forked Session (stored in metadata.title)",
    )
    session_fork.add_argument(
        "--metadata",
        default=argparse.SUPPRESS,
        type=_json_object,
        help='Optional target metadata as JSON object, e.g. {"branch":"alt"}',
    )
    session_fork.add_argument(
        "--request-id",
        default=None,
        type=_nonblank("Request ID"),
        help="Optional stable client request ID for idempotent retries",
    )
    session_fork.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit structured JSON instead of plain text",
    )

    session_config = session_actions.add_parser(
        "config",
        help="Update a Session's model, reasoning effort, context window, or turn budget",
        allow_abbrev=False,
    )
    session_config.add_argument("session", help="Session ID to update")
    session_config.add_argument(
        "--model",
        default=argparse.SUPPRESS,
        type=_nonblank("Model name"),
        help="Model selector (provider_id/vendor/model_id)",
    )
    session_config.add_argument(
        "--reasoning-effort",
        default=argparse.SUPPRESS,
        type=lambda value: None if value == "null" else value,
        help="Reasoning effort level; pass null to clear",
    )
    session_config.add_argument(
        "--context-window-tokens",
        default=argparse.SUPPRESS,
        type=_json_value,
        help="Positive integer context window or null to clear",
    )
    session_config.add_argument(
        "--max-operations-per-run",
        default=argparse.SUPPRESS,
        type=int,
        help="Positive integer max operations per turn",
    )
    session_config.add_argument(
        "--event-id",
        default=None,
        type=_nonblank("Event ID"),
        help="Stable identity for idempotent config update",
    )
    session_config.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit structured JSON instead of plain text",
    )

    session_binding = session_actions.add_parser(
        "binding",
        help="Update a Session's extension configuration binding (event-sourced)",
        allow_abbrev=False,
    )
    session_binding.add_argument("session", help="Session ID to update")
    session_binding.add_argument(
        "--extension-config",
        required=True,
        type=_json_object,
        help='Extension config mapping as JSON, e.g. {"builtin":{"require_approval":[]}}',
    )
    session_binding.add_argument(
        "--event-id",
        default=None,
        type=_nonblank("Event ID"),
        help="Stable identity for idempotent binding update",
    )
    session_binding.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit structured JSON instead of plain text",
    )

    session_inbox_update = session_actions.add_parser(
        "inbox-update",
        help="Update an unconsumed pending user message in a Session's Agent Inbox",
    )
    session_inbox_update.add_argument("session", help="Session ID")
    session_inbox_update.add_argument(
        "event_id", type=_nonblank("Event ID"), help="Pending input Event ID"
    )
    session_inbox_update.add_argument(
        "content", type=_nonblank("Message content"), help="Replacement message content"
    )
    session_inbox_update.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit structured JSON instead of plain text",
    )

    session_inbox_delete = session_actions.add_parser(
        "inbox-delete",
        help="Delete an unconsumed pending user message from a Session's Agent Inbox",
    )
    session_inbox_delete.add_argument("session", help="Session ID")
    session_inbox_delete.add_argument(
        "event_id", type=_nonblank("Event ID"), help="Pending input Event ID"
    )
    session_inbox_delete.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit structured JSON instead of plain text",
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

    session_cancel = session_actions.add_parser(
        "cancel", help="Gracefully cancel an active or waiting turn in a Session"
    )
    session_cancel.add_argument("session")
    session_cancel.add_argument(
        "--reason",
        default=None,
        type=_nonblank("Cancellation reason"),
        help="Optional human-readable cancellation reason",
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

    trigger_parser = resources.add_parser(
        "trigger", help="Register, list, pause, resume, and delete durable triggers"
    )
    trigger_actions = trigger_parser.add_subparsers(dest="action", required=True)

    trigger_list = trigger_actions.add_parser("list", help="List persisted durable triggers")
    trigger_list.add_argument("--namespace", default=None, type=_nonblank("Namespace"))
    trigger_list.add_argument("--session", default=None, type=_nonblank("Session ID"))
    trigger_list.add_argument(
        "--kind", default=None, choices=("cron", "interval", "once", "webhook")
    )
    trigger_list.add_argument("--status", default=None, choices=("active", "paused", "completed"))
    trigger_list.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit structured JSON instead of plain text",
    )

    trigger_create = trigger_actions.add_parser(
        "create", help="Register a durable cron, interval, one-shot, or webhook trigger"
    )
    trigger_create.add_argument("session", type=_nonblank("Session ID"))
    trigger_create.add_argument(
        "--kind", required=True, choices=("cron", "interval", "once", "webhook")
    )
    trigger_create.add_argument("--name", required=True, type=_nonblank("Trigger name"))
    trigger_create.add_argument("--trigger-id", default=None, type=_nonblank("Trigger ID"))
    trigger_create.add_argument("--namespace", default=None, type=_nonblank("Namespace"))
    trigger_create.add_argument("--event-name", default=None, type=_nonblank("Event name"))
    trigger_create.add_argument("--payload", default=None, type=_json_value)
    trigger_create.add_argument("--cron", default=None, type=_nonblank("Cron expression"))
    trigger_create.add_argument("--timezone", default="UTC", type=_nonblank("Timezone"))
    trigger_create.add_argument("--interval", dest="interval_seconds", default=None, type=float)
    trigger_create.add_argument("--run-at", default=None, type=_nonblank("Run-at ISO timestamp"))
    trigger_create.add_argument(
        "--misfire",
        dest="misfire_policy",
        default="fire_once",
        choices=("skip", "fire_once", "catch_up"),
    )
    trigger_create.add_argument("--secret", dest="webhook_secret", default=None)
    trigger_create.add_argument(
        "--signature-header", default="X-DuraAgent-Signature", type=_nonblank("Signature header")
    )

    trigger_get = trigger_actions.add_parser("get", help="Inspect a durable trigger")
    trigger_get.add_argument("trigger_id", type=_nonblank("Trigger ID"))
    trigger_get.add_argument("--namespace", default=None, type=_nonblank("Namespace"))

    trigger_pause = trigger_actions.add_parser("pause", help="Pause a durable trigger")
    trigger_pause.add_argument("trigger_id", type=_nonblank("Trigger ID"))
    trigger_pause.add_argument("--namespace", default=None, type=_nonblank("Namespace"))

    trigger_resume = trigger_actions.add_parser("resume", help="Resume a paused durable trigger")
    trigger_resume.add_argument("trigger_id", type=_nonblank("Trigger ID"))
    trigger_resume.add_argument("--namespace", default=None, type=_nonblank("Namespace"))

    trigger_delete = trigger_actions.add_parser("delete", help="Delete a durable trigger")
    trigger_delete.add_argument("trigger_id", type=_nonblank("Trigger ID"))
    trigger_delete.add_argument("--namespace", default=None, type=_nonblank("Namespace"))

    bridge_parser = resources.add_parser(
        "bridge",
        help="Run or validate the external Webhook / Telegram / Feishu channel bridge",
    )
    bridge_actions = bridge_parser.add_subparsers(dest="action", required=True)

    bridge_validate = bridge_actions.add_parser(
        "validate",
        help="Validate [bridge] configuration in duraagent.toml",
    )
    bridge_validate.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Path to duraagent.toml or standalone bridge TOML configuration",
    )
    bridge_validate.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit machine-readable JSON output",
    )

    bridge_serve = bridge_actions.add_parser(
        "serve",
        help="Start the external channel bridge HTTP server and Runtime watcher",
    )
    bridge_serve.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Path to duraagent.toml or standalone bridge TOML configuration",
    )
    bridge_serve.add_argument(
        "--host",
        default=None,
        type=_nonblank("Host"),
        help="Bind host override for the bridge HTTP server",
    )
    bridge_serve.add_argument(
        "--port",
        default=None,
        type=int,
        help="Bind TCP port override for the bridge HTTP server",
    )

    return root


def _print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))


def _merge_metadata(args: argparse.Namespace) -> dict[str, Json] | None:
    has_metadata = hasattr(args, "metadata")
    has_title = hasattr(args, "title")
    if not (has_metadata or has_title):
        return None
    merged: dict[str, Json] = dict(args.metadata) if has_metadata else {}
    if has_title:
        merged["title"] = args.title
    return merged


async def execute(args: argparse.Namespace, connection: Connection) -> int:
    """Run one command through the supplied connection."""
    resource = getattr(args, "resource", None)
    action = getattr(args, "action", None)

    if resource == "runtime" and action == "watch":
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
        renderer = RuntimeObservationRenderer(json_output=bool(getattr(args, "json_output", False)))
        async with subscribe_runtime() as stream:
            async for item in stream:
                renderer.handle_observation(item)
        return 0

    if resource == "model" and action == "list":
        models = await connection.models()
        if getattr(args, "json_output", False):
            _print(models)
        else:
            for model in models:
                print(model["name"])
        return 0

    if resource == "extension":
        if action == "list":
            extensions = await connection.list_extensions()
            if getattr(args, "json_output", False):
                _print(extensions)
            else:
                for ext in extensions:
                    parts = [
                        ext["id"],
                        f"status={ext['status']}",
                        f"enabled={'yes' if ext['enabled'] else 'no'}",
                    ]
                    if ext["version"] is not None:
                        parts.append(f"version={ext['version']}")
                    if ext.get("pending_restart"):
                        parts.append("pending_restart=yes")
                    warning = ext.get("warning")
                    if warning:
                        parts.append(f"warning={json.dumps(warning, ensure_ascii=False)}")
                    print(" ".join(parts))
            return 0

        if action == "update":
            enabled: bool | None = None
            if getattr(args, "enable", False):
                enabled = True
            elif getattr(args, "disable", False):
                enabled = False
            config = getattr(args, "config", None)
            if enabled is None and config is None:
                raise RequestError(
                    code="invalid_request",
                    message="Specify at least one of --enable, --disable, or --config",
                )
            result = await connection.update_extension(
                extension_id=args.extension_id,
                enabled=enabled,
                config=config,
            )
            if getattr(args, "json_output", False):
                _print(result)
            elif result["removed"]:
                print(f"{args.extension_id} removed=yes")
            else:
                ext = result["extension"]
                assert ext is not None
                restart = "yes" if result["restart_required"] else "no"
                print(
                    f"{ext['id']} status={ext['status']} "
                    f"enabled={'yes' if ext['enabled'] else 'no'} restart_required={restart}"
                )
            return 0
        if action == "action":
            result = await connection.invoke_extension_action(
                extension_id=args.extension_id,
                action=args.action_name,
                arguments=args.arguments,
            )
            _print(result)
            return 0

    if resource == "session":
        if action == "list":
            include_archived = bool(getattr(args, "include_archived", False))
            query = getattr(args, "query", None)
            if include_archived or (isinstance(query, str) and query.strip()):
                raw_sessions = await connection.sessions(
                    include_archived=include_archived,
                    query=query,
                )
            else:
                raw_sessions = await connection.sessions()
            summaries = filter_sessions(
                raw_sessions,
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
            session_id = args.session_id if args.session_id is not None else str(uuid.uuid4())
            overrides: dict[str, object] = {
                key: getattr(args, key)
                for key in (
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
                    message="Specify at least one of --title or --metadata",
                )
            report = await connection.update_metadata(
                session_id=args.session,
                metadata=metadata,
                event_id=args.event_id,
            )
            _print(report)
            return 0

        if action == "config":
            config_kwargs: dict[str, object] = {
                key: getattr(args, key)
                for key in (
                    "model",
                    "reasoning_effort",
                    "context_window_tokens",
                    "max_operations_per_run",
                )
                if hasattr(args, key)
            }
            if not config_kwargs:
                raise RequestError(
                    code="invalid_request",
                    message=(
                        "Specify at least one of --model, --reasoning-effort, "
                        "--context-window-tokens, or --max-operations-per-run"
                    ),
                )
            report = await connection.update_config(
                session_id=args.session,
                event_id=args.event_id,
                **config_kwargs,  # type: ignore[arg-type]
            )
            if getattr(args, "json_output", False):
                _print(report)
            else:
                cfg = report["config"]
                m = cfg["model"]
                effort = m["reasoning_effort"] if m["reasoning_effort"] is not None else "-"
                ctx = (
                    str(m["context_window_tokens"])
                    if m["context_window_tokens"] is not None
                    else "-"
                )
                print(
                    f"{report['session_id']} model={m['name']} reasoning={effort} "
                    f"context={ctx} max_ops={cfg['max_operations_per_run']}"
                )
            return 0

        if action == "binding":
            ext_cfg = args.extension_config
            if not all(isinstance(v, dict) for v in ext_cfg.values()):
                raise RequestError(
                    code="invalid_request",
                    message="--extension-config values must be JSON objects keyed by extension id",
                )
            report = await connection.update_binding(
                session_id=args.session,
                extension_config=cast(dict[str, dict[str, Json]], ext_cfg),
                event_id=args.event_id,
            )
            if getattr(args, "json_output", False):
                _print(report)
            else:
                keys = ",".join(sorted(report["config"]["extension_config"])) or "-"
                print(f"{report['session_id']} version={report['version']} extensions={keys}")
            return 0

        if action == "inbox-update":
            report = await connection.update_pending_input(
                session_id=args.session,
                event_id=args.event_id,
                content=args.content,
            )
            if getattr(args, "json_output", False):
                _print(report)
            else:
                print(
                    f"{report['session_id']} event_id={report['event_id']} "
                    f"content={json.dumps(report['content'], ensure_ascii=False)}"
                )
            return 0

        if action == "inbox-delete":
            report = await connection.delete_pending_input(
                session_id=args.session,
                event_id=args.event_id,
            )
            if getattr(args, "json_output", False):
                _print(report)
            else:
                print(
                    f"{report['session_id']} event_id={report['event_id']} "
                    f"deleted={'yes' if report['deleted'] else 'no'}"
                )
            return 0

        if action == "rename":
            report = await connection.rename(
                session_id=args.session,
                title=args.title,
                event_id=args.event_id,
            )
            if getattr(args, "json_output", False):
                _print(report)
            else:
                print(format_session_summary(report))
            return 0

        if action == "archive":
            report = await connection.archive(
                session_id=args.session,
                event_id=args.event_id,
            )
            if getattr(args, "json_output", False):
                _print(report)
            else:
                print(format_session_summary(report))
            return 0

        if action == "unarchive":
            report = await connection.unarchive(
                session_id=args.session,
                event_id=args.event_id,
            )
            if getattr(args, "json_output", False):
                _print(report)
            else:
                print(format_session_summary(report))
            return 0

        if action == "fork":
            metadata = _merge_metadata(args)
            request_id = args.request_id if args.request_id is not None else str(uuid.uuid4())
            report = await connection.fork(
                session_id=args.session,
                target_session_id=args.target_session_id,
                up_to_sequence=args.up_to_sequence,
                metadata=metadata,
                request_id=request_id,
            )
            if getattr(args, "json_output", False):
                _print(report)
            else:
                fork_meta = report.get("metadata", {}).get("fork_source")
                seq_part = (
                    f" seq={fork_meta['fork_sequence']}"
                    if isinstance(fork_meta, dict)
                    and isinstance(fork_meta.get("fork_sequence"), int)
                    else ""
                )
                print(f"{report['session_id']} parent={args.session}{seq_part}")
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

        if action == "cancel":
            report = await connection.cancel(session_id=args.session, reason=args.reason)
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

    if resource == "trigger":
        if action == "list":
            items = await connection.list_triggers(
                namespace=args.namespace,
                session_id=args.session,
                kind=args.kind,
                status=args.status,
            )
            if getattr(args, "json_output", False):
                _print(items)
            else:
                for item in items:
                    print(
                        f"{item['trigger_id']}\t{item['namespace']}\t{item['kind']}\t"
                        f"{item['status']}\t{item['session_id']}\t{item['name']}"
                    )
            return 0

        if action == "create":
            report = await connection.create_trigger(
                session_id=args.session,
                kind=args.kind,
                name=args.name,
                trigger_id=args.trigger_id,
                namespace=args.namespace,
                event_name=args.event_name,
                payload=args.payload,
                cron=args.cron,
                timezone=args.timezone,
                interval_seconds=args.interval_seconds,
                run_at=args.run_at,
                misfire_policy=args.misfire_policy,
                webhook_secret=args.webhook_secret,
                signature_header=args.signature_header,
            )
            _print(report)
            return 0

        if action == "get":
            _print(
                await connection.get_trigger(
                    trigger_id=args.trigger_id,
                    namespace=args.namespace,
                )
            )
            return 0

        if action == "pause":
            _print(
                await connection.pause_trigger(
                    trigger_id=args.trigger_id,
                    namespace=args.namespace,
                )
            )
            return 0

        if action == "resume":
            _print(
                await connection.resume_trigger(
                    trigger_id=args.trigger_id,
                    namespace=args.namespace,
                )
            )
            return 0

        if action == "delete":
            _print(
                await connection.delete_trigger(
                    trigger_id=args.trigger_id,
                    namespace=args.namespace,
                )
            )
            return 0

    command_label = f"{resource} {action}".strip() if resource or action else str(args)
    raise RequestError(
        code="invalid_request", message=f"Unsupported client command: {command_label}"
    )


async def _run_bridge_command(args: argparse.Namespace) -> int:
    action = getattr(args, "action", None)
    if action == "validate":
        try:
            config = load_bridge_config(args.config)
        except (BridgeConfigError, ValueError, OSError) as error:
            message = str(error) or type(error).__name__
            if getattr(args, "json_output", False):
                print(json.dumps({"ok": False, "error": message}))
            else:
                print(f"error: {message}", file=sys.stderr)
            return 1
        if getattr(args, "json_output", False):
            print(
                json.dumps(
                    {
                        "ok": True,
                        "service_url": config.service_url,
                        "host": config.host,
                        "port": config.port,
                        "state_path": str(config.state_path) if config.state_path else None,
                        "webhooks": [item.channel_id for item in config.webhooks],
                        "telegram": [item.account_id for item in config.telegram],
                    }
                )
            )
        return 0

    if action == "serve":
        config = load_bridge_config(args.config)
        service_url = args.url if args.url != "http://127.0.0.1:8765" else config.service_url
        host = args.host if args.host is not None else config.host
        port = args.port if args.port is not None else config.port
        token = config.resolve_service_token(os.environ)
        connection = HttpConnection(service_url, token=token)
        store = (
            JsonFileBridgeStore(config.state_path)
            if config.state_path is not None
            else InMemoryBridgeStore()
        )
        bridge = ChannelBridge(connection=connection, config=config, store=store)
        app = bridge.create_web_app(start_background_tasks=True)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, host=host, port=port)
        await site.start()
        try:
            await asyncio.Event().wait()
        finally:
            await runner.cleanup()
        return 0

    raise RequestError(code="invalid_request", message=f"Unsupported bridge command: {action}")


async def run(args: argparse.Namespace) -> int:
    try:
        if getattr(args, "resource", None) == "bridge":
            return await _run_bridge_command(args)
        connection = HttpConnection(
            args.url,
            token=os.environ.get("DURA_AGENT_TOKEN", ""),
        )
        return await execute(args, connection)
    except (
        BridgeConfigError,
        RequestError,
        ServiceError,
        ClientError,
        ValueError,
        ValidationError,
        OSError,
    ) as error:
        logger.error("error: %s", str(error) or type(error).__name__)
        return 1


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        return 130
