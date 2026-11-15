"""Command-line input/output through client connections to Service operations."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os

from aiohttp import ClientError
from jsonschema import ValidationError

from duraagent.services.protocol import Json, RequestError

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
        help='Session overrides as JSON, e.g. {"builtin":{"require_approval":["add"]}}',
    )
    send = commands.add_parser("send", help="Durably admit a message without waiting for execution")
    send.add_argument("session")
    send.add_argument("message")
    send.add_argument("--input-id", help="Stable identity for idempotent submission")
    for name, help_text in (
        ("resume", "Continue existing work without submitting a new message"),
        ("status", "Inspect configuration, current Calls and pending input dispositions"),
        ("history", "Read accepted Event history"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("session")
        if name == "resume":
            command.add_argument("--input-id", help="Stable identity for idempotent resume")
    receipt = commands.add_parser("receipt", help="Submit a result for an external Call start")
    receipt.add_argument("session")
    receipt.add_argument("call_id")
    receipt.add_argument(
        "result", type=_json_value, help='Tool result as JSON; inquiry uses {"answer": ...}'
    )
    receipt.add_argument("--outcome", default="succeeded", choices=("succeeded", "failed"))
    return parser


def _print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))


async def execute(args: argparse.Namespace, connection: Connection) -> int:
    """Use a selected protocol endpoint; no core ownership or permanent binding."""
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
                )
                if hasattr(args, key)
            },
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
