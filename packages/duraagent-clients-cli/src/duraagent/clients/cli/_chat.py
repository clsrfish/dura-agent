"""Interactive session chat loop with inline inquiry/approval handling."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import uuid
from collections.abc import AsyncGenerator, AsyncIterable, Callable
from contextlib import aclosing, suppress
from typing import TextIO

from duraagent.services.protocol import HistoryItem, Json, SessionResource

from ._format import StreamRenderer, unwrap_codec_value
from ._wire import load_json
from .transport import Connection


def _extract_inquiry_prompt(arguments: object) -> str:
    unwrapped = unwrap_codec_value(arguments)
    if isinstance(unwrapped, dict) and isinstance(unwrapped.get("prompt"), str):
        return unwrapped["prompt"]
    return json.dumps(unwrapped, ensure_ascii=False, allow_nan=False)


def _inquiries_from_status(
    resource: SessionResource,
) -> tuple[dict[str, str], dict[str, str]]:
    """Return (pending, known) inquire calls (call_id -> prompt) from a SessionResource snapshot."""
    pending: dict[str, str] = {}
    known: dict[str, str] = {}
    for call in resource["calls"]:
        if call["kind"] != "tool" or call["result"] is not None:
            continue
        record = call["request"].get("record")
        if not isinstance(record, dict):
            continue
        fields = record.get("fields")
        if not isinstance(fields, dict) or fields.get("name") != "inquire":
            continue
        prompt = _extract_inquiry_prompt(fields.get("arguments"))
        known[call["call_id"]] = prompt
        if call["waiting"] and call["start"] is not None:
            pending[call["call_id"]] = prompt
    return pending, known


def pending_inquiries_from_status(resource: SessionResource) -> dict[str, str]:
    """Return waiting inquire calls (call_id -> prompt) from a SessionResource snapshot."""
    pending, _ = _inquiries_from_status(resource)
    return pending


def parse_inquiry_answer(raw: str) -> Json:
    """Parse JSON literals (e.g. true, false, numbers, objects) or fall back to plain text."""
    try:
        return load_json(raw)
    except ValueError:
        return raw


async def _terminal_lines(
    prompt_fn: Callable[[], str], *, err: TextIO
) -> AsyncGenerator[str, None]:
    reader = asyncio.StreamReader()
    descriptor = sys.stdin.fileno()
    blocking = os.get_blocking(descriptor)
    pipe = os.fdopen(os.dup(descriptor), "rb")
    transport = None
    try:
        if not stat.S_ISREG(os.fstat(pipe.fileno()).st_mode):
            transport, _ = await asyncio.get_running_loop().connect_read_pipe(
                lambda: asyncio.StreamReaderProtocol(reader), pipe
            )
        while True:
            err.write(prompt_fn())
            err.flush()
            line = pipe.readline() if transport is None else await reader.readline()
            if not line:
                return
            yield (
                line.decode(sys.stdin.encoding or "utf-8", errors=sys.stdin.errors or "strict")
                .removesuffix("\n")
                .removesuffix("\r")
            )
    finally:
        os.set_blocking(descriptor, blocking)
        if transport is not None:
            transport.close()
        else:
            pipe.close()


async def run_chat(
    connection: Connection,
    *,
    session_id: str,
    lines: AsyncIterable[str] | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    """Stream a Session's live output and send user messages or inline inquiry answers."""
    stdout = sys.stdout if out is None else out
    stderr = sys.stderr if err is None else err
    renderer = StreamRenderer(out=stdout, json_output=False)
    pending_inquiries: dict[str, str] = {}
    known_inquiry_prompts: dict[str, str] = {}

    def handle_history_item(item: HistoryItem) -> None:
        renderer.handle_event(item)
        record = item["event"].get("record")
        if not isinstance(record, dict):
            return
        event_type = record.get("type")
        fields = record.get("fields")
        if not isinstance(fields, dict):
            return
        if event_type == "ToolCallRequestEvent" and fields.get("name") == "inquire":
            call_id = fields.get("call_id")
            if isinstance(call_id, str) and call_id:
                known_inquiry_prompts[call_id] = _extract_inquiry_prompt(fields.get("arguments"))
        elif event_type == "CallStartedEvent":
            call_id = fields.get("call_id")
            if isinstance(call_id, str) and call_id in known_inquiry_prompts:
                prompt = known_inquiry_prompts[call_id]
                if call_id not in pending_inquiries:
                    pending_inquiries[call_id] = prompt
                    renderer.reset_ephemeral()
                    stdout.write(f"[inquiry {call_id}] {prompt}\n")
                    stdout.flush()
        elif event_type == "ToolResultEvent":
            call_id = fields.get("call_id")
            if isinstance(call_id, str):
                pending_inquiries.pop(call_id, None)
                known_inquiry_prompts.pop(call_id, None)

    def current_prompt() -> str:
        if pending_inquiries:
            call_id = next(iter(pending_inquiries))
            return f"answer ({call_id})> "
        return "you> "

    async def pump_stream(stream: AsyncIterable[HistoryItem]) -> None:
        async for item in stream:
            handle_history_item(item)

    async with connection.events(
        session_id=session_id, on_ephemeral=renderer.handle_ephemeral
    ) as stream:
        status = await connection.status(session_id=session_id)
        initial_pending, initial_known = _inquiries_from_status(status)
        known_inquiry_prompts.update(initial_known)
        pending_inquiries.update(initial_pending)
        for call_id, prompt in pending_inquiries.items():
            stdout.write(f"[inquiry {call_id}] {prompt}\n")
        if pending_inquiries:
            stdout.flush()

        stream_task = asyncio.create_task(pump_stream(stream))
        try:
            input_ctx = (
                aclosing(_terminal_lines(current_prompt, err=stderr))
                if lines is None
                else _noop_async_context(lines)
            )
            async with input_ctx as active:
                async for raw_line in active:
                    if stream_task.done():
                        stream_task.result()
                    text = raw_line.strip()
                    if not text:
                        continue
                    if text in {"/quit", "/exit"}:
                        return 0
                    if text == "/resume":
                        await connection.resume(session_id=session_id, input_id=str(uuid.uuid4()))
                        continue
                    if text == "/status":
                        snapshot = await connection.status(session_id=session_id)
                        stdout.write(
                            json.dumps(snapshot, ensure_ascii=False, allow_nan=False, indent=2)
                            + "\n"
                        )
                        stdout.flush()
                        continue
                    if text.startswith("/fail"):
                        if not pending_inquiries:
                            stderr.write("No pending inquiry to fail.\n")
                            stderr.flush()
                            continue
                        call_id = next(iter(pending_inquiries))
                        reason = text[len("/fail") :].strip() or "Rejected by user"
                        await connection.submit_tool_result(
                            session_id=session_id,
                            call_id=call_id,
                            result={"reason": reason},
                            outcome="failed",
                        )
                        pending_inquiries.pop(call_id, None)
                        known_inquiry_prompts.pop(call_id, None)
                        continue
                    if pending_inquiries:
                        call_id = next(iter(pending_inquiries))
                        answer = parse_inquiry_answer(text)
                        await connection.submit_tool_result(
                            session_id=session_id,
                            call_id=call_id,
                            result={"answer": answer},
                            outcome="succeeded",
                        )
                        pending_inquiries.pop(call_id, None)
                        known_inquiry_prompts.pop(call_id, None)
                    else:
                        await connection.send(
                            session_id=session_id,
                            content=raw_line,
                            input_id=str(uuid.uuid4()),
                        )
        finally:
            if not stream_task.done():
                stream_task.cancel()
                with suppress(asyncio.CancelledError):
                    await stream_task
            else:
                with suppress(asyncio.CancelledError):
                    stream_task.result()
    return 0


class _noop_async_context:
    def __init__(self, value: AsyncIterable[str]) -> None:
        self._value = value

    async def __aenter__(self) -> AsyncIterable[str]:
        return self._value

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None
