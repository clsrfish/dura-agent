"""Command-line input/output using only the public interaction protocol."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

from aiohttp import ClientError
from jsonschema import ValidationError

from duraagent.services.protocol import Json, RequestError, RuntimeProtocol, load_json

from .transport import HttpConnection, ServiceError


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
    create = commands.add_parser("create", help="Create a Session with fixed model choices")
    create.add_argument("session")
    create.add_argument("--model", required=True, type=_model_name)
    create.add_argument("--system-prompt", default="")
    create.add_argument("--reasoning-effort")
    send = commands.add_parser("send", help="Admit a message and run the existing Session")
    send.add_argument("session")
    send.add_argument("message")
    send.add_argument("--input-id", help="Stable identity for idempotent submission")
    for name, help_text in (
        ("resume", "Continue existing work without submitting a new message"),
        ("status", "Inspect choices, pending work, questions and unresolved outcomes"),
        ("history", "Read accepted Event history"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("session")
    answer = commands.add_parser(
        "answer", help="AnswerEvent an open QuestionEvent and continue execution"
    )
    answer.add_argument("session")
    answer.add_argument("question_id")
    answer.add_argument("value", type=_json_value, help="AnswerEvent value as JSON")
    confirm = commands.add_parser(
        "confirm", help="Explicitly resolve an uncertain outcome and continue execution"
    )
    confirm.add_argument("session")
    confirm.add_argument("call_id")
    confirm.add_argument("--outcome", required=True, choices=("succeeded", "failed"))
    confirm.add_argument("--result", required=True, type=_json_value, help="Known result as JSON")
    return parser


def _print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))


async def execute(args: argparse.Namespace, connection: RuntimeProtocol) -> int:
    """Use a selected protocol endpoint; no core ownership or permanent binding."""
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
            reasoning_effort=args.reasoning_effort,
            system_prompt=args.system_prompt,
        )
    elif args.command == "send":
        report = await connection.send(
            session_id=args.session, content=args.message, input_id=args.input_id
        )
    elif args.command == "resume":
        report = await connection.resume(session_id=args.session)
    elif args.command == "answer":
        report = await connection.answer(
            session_id=args.session, question_id=args.question_id, value=args.value
        )
    elif args.command == "confirm":
        report = await connection.confirm(
            session_id=args.session, call_id=args.call_id, outcome=args.outcome, result=args.result
        )
    else:
        raise RequestError(
            code="invalid_request", message=f"Unsupported client command: {args.command}"
        )
    _print(report)
    if report["state"] == "failed":
        return 1
    return 0 if report["state"] == "idle" else 3


async def run(args: argparse.Namespace) -> int:
    try:
        connection = HttpConnection(
            args.url,
            runtime=args.runtime,
            token=os.environ.get("DURA_AGENT_TOKEN", ""),
        )
        return await execute(args, connection)
    except (RequestError, ServiceError, ClientError, ValueError, ValidationError, OSError) as error:
        print(f"error: {str(error) or type(error).__name__}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        return 130
