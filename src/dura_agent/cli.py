"""Command-line input/output and composition; execution belongs to Runtime."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import sqlite3
import sys
from contextlib import redirect_stdout
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from dura_agent.application import RunLeaseLostError, create_runtime
from dura_agent.codec import encode_fact
from dura_agent.domain import ModelResult, ModelSettings, Session, SessionChoices
from dura_agent.domain._records import Fact
from dura_agent.domain._validation import Json, finite_json
from dura_agent.extensions import Extension
from dura_agent.infrastructure.copilot import CopilotProvider
from dura_agent.infrastructure.sqlite import SqliteStore


def _json_value(text: str) -> Json:
    def object_pairs(pairs: list[tuple[str, Json]]) -> dict[str, Json]:
        value: dict[str, Json] = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"Duplicate JSON key: {key}")
            value[key] = item
        return value

    try:
        value = json.loads(text, object_pairs_hook=object_pairs)
        finite_json(value)
        return value
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _model_name(value: str) -> str:
    if not value.startswith("github_copilot/") or not value.removeprefix("github_copilot/").strip():
        raise argparse.ArgumentTypeError("Use an explicit github_copilot/<model-id>")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dura-agent", description=__doc__)
    parser.add_argument(
        "--store",
        type=Path,
        default=Path.home() / ".local" / "share" / "dura-agent",
        help="SQLite store directory (default: ~/.local/share/dura-agent)",
    )
    parser.add_argument(
        "--extension",
        action="append",
        default=[],
        metavar="MODULE:FACTORY",
        help="Trusted zero-argument Python factory returning an Extension; repeatable",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("login", help="Authenticate Copilot synchronously; no model request")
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
        ("status", "Inspect choices, pending work, questions and unresolved outcomes offline"),
        ("history", "Read the accepted Fact history offline"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("session")
    answer = commands.add_parser("answer", help="Answer an open Question and continue execution")
    answer.add_argument("session")
    answer.add_argument("question_id")
    answer.add_argument("value", type=_json_value, help="Answer value as JSON")
    confirm = commands.add_parser(
        "confirm", help="Explicitly resolve an uncertain outcome and continue execution"
    )
    confirm.add_argument("session")
    confirm.add_argument("call_id")
    confirm.add_argument("--outcome", required=True, choices=("succeeded", "failed"))
    confirm.add_argument("--result", required=True, type=_json_value, help="Known result as JSON")
    return parser


def _extensions(specifications: list[str]) -> tuple[Extension, ...]:
    extensions = []
    for specification in specifications:
        module, separator, name = specification.partition(":")
        if not separator or not module or not name:
            raise ValueError("An extension must identify MODULE:FACTORY")
        factory = getattr(importlib.import_module(module), name, None)
        if not callable(factory):
            raise ValueError(f"Extension factory is not callable: {specification}")
        extension = factory()
        if not isinstance(extension, Extension):
            raise ValueError(f"Factory must return an Extension: {specification}")
        extensions.append(extension)
    return tuple(extensions)


def _fact(fact: Fact) -> object:
    return json.loads(encode_fact(fact))


def _print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))


async def _status(store: SqliteStore, session: Session) -> dict[str, object]:
    pending = await store.pending_inputs(session_id=session.session_id)
    calls = session.calls
    request = session.next_request()
    current = calls.get(request.call_id) if request is not None else None
    latest = next(
        (
            fact
            for fact in reversed(session.history)
            if isinstance(fact, ModelResult) and calls[fact.call_id].parent is None
        ),
        None,
    )
    if current is not None and current.blocked:
        state = "unresolved"
    elif current is not None and current.dependency_wait is not None:
        state = "waiting"
    elif request is not None or pending:
        state = "pending"
    elif latest is not None and latest.outcome == "failed":
        state = "failed"
    else:
        state = "idle"
    required = {question.fact_id for question in session.required_questions}
    return {
        "session_id": session.session_id,
        "choices": asdict(session.config),
        "state": state,
        "pending_inputs": [
            {"fact_id": fact.fact_id, "type": type(fact).__name__} for fact in pending
        ],
        "active_calls": [
            {
                "call_id": call.request.call_id,
                "kind": call.request.kind,
                "dependencies": call.dependencies,
                "assignment": _fact(call.assignment) if call.assignment is not None else None,
                "unresolved": _fact(call.unresolved) if call.unresolved is not None else None,
            }
            for call in calls.values()
            if not call.finished
        ],
        "questions": [
            {
                "question_id": question.fact_id,
                "call_id": question.call_id,
                "value": question.value,
                "answer_kind": question.answer_kind,
                "answer_version": question.answer_version,
                "required": question.fact_id in required,
            }
            for question in session.open_questions
        ],
        "latest_model_result": (
            {
                "call_id": latest.call_id,
                "outcome": latest.outcome,
                "content": latest.content,
                "error": latest.error,
            }
            if latest is not None
            else None
        ),
    }


async def _run(args: argparse.Namespace) -> int:
    store = SqliteStore(location=args.store, now=lambda: datetime.now(UTC))
    if args.command != "create" and not store.path.is_file():
        raise LookupError(f"Store does not exist: {args.store}")
    if args.command in {"status", "history"}:
        history = await store.read_history(session_id=args.session)
        if not history:
            raise LookupError(f"Unknown Session: {args.session}")
        if args.command == "history":
            _print(
                [
                    {
                        "index": entry.index,
                        "recorded_at": entry.recorded_at.isoformat(),
                        "fact": _fact(entry.fact),
                    }
                    for entry in history
                ]
            )
        else:
            _print(await _status(store, Session.replay(entry.fact for entry in history)))
        return 0
    choices = (
        SessionChoices(
            model=ModelSettings(name=args.model, reasoning_effort=args.reasoning_effort),
            system_prompt=args.system_prompt,
        )
        if args.command == "create"
        else None
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=CopilotProvider(),
        extensions=_extensions(args.extension),
        default_session_config=choices,
    )
    await runtime.initialize()
    if args.command == "create":
        if await store.read_history(session_id=args.session):
            raise ValueError(f"Session already exists: {args.session}; use send or resume")
        session = await runtime.create_session(session_id=args.session)
        _print(await _status(store, session))
        return 0
    session = await runtime.restore(session_id=args.session)
    admission = None
    if args.command == "send":
        admission = await runtime.submit_message(
            session_id=args.session, content=args.message, fact_id=args.input_id
        )
    elif args.command == "answer":
        question = next(
            (item for item in session.open_questions if item.fact_id == args.question_id), None
        )
        if question is None:
            raise ValueError(f"Question is not open: {args.question_id}")
        admission = await runtime.submit_event(question.answer(question.answer_kind, args.value))
    elif args.command == "confirm":
        await runtime.confirm_outcome(
            session_id=args.session, call_id=args.call_id, outcome=args.outcome, result=args.result
        )
    await runtime.run(session_id=args.session)
    report = await _status(store, await runtime.restore(session_id=args.session))
    if admission is not None:
        if not isinstance(admission.item, Fact):
            raise TypeError("CLI input admission must contain a Fact")
        report["admission"] = {"created": admission.created, "fact_id": admission.item.fact_id}
    _print(report)
    if report["state"] == "failed":
        return 1
    return 0 if report["state"] == "idle" else 3


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "login":
            from litellm.llms.github_copilot.authenticator import Authenticator

            authenticator = Authenticator()
            with redirect_stdout(sys.stderr):
                authenticator.get_access_token()
            token_file = Path(authenticator.access_token_file)
            if not token_file.is_file() or token_file.stat().st_size == 0:
                raise OSError("Copilot credentials were not saved; check the SDK token directory")
            _print({"authentication": "cached", "model_access_verified": False})
            return 0
        return asyncio.run(_run(args))
    except ModuleNotFoundError as error:
        message = (
            "Copilot dependencies are missing or incomplete; install dura-agent[copilot]"
            if error.name is not None and error.name.partition(".")[0] == "litellm"
            else str(error)
        )
        print(f"error: {message}", file=sys.stderr)
        return 1
    except (ValueError, LookupError, OSError, sqlite3.Error, RunLeaseLostError) as error:
        print(f"error: {str(error) or type(error).__name__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
