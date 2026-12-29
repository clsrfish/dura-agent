"""Remote execution worker that claims external Tool Calls over Service HTTP/WebSocket."""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress

from duraagent.services.protocol import Json, RequestError

from ._format import unwrap_codec_value
from .transport import Connection

logger = logging.getLogger(__name__)

type ToolHandler = Callable[[dict[str, Json]], Awaitable[Json] | Json]


def _unpack_request(request: Mapping[str, Json]) -> tuple[str | None, dict[str, Json]]:
    record = request.get("record")
    fields = record.get("fields") if isinstance(record, Mapping) else request
    if not isinstance(fields, Mapping):
        return None, {}
    name = fields.get("name")
    raw_args = unwrap_codec_value(fields.get("arguments"))
    args = raw_args if isinstance(raw_args, dict) else {}
    return (name if isinstance(name, str) else None), args


class RemoteToolWorker:
    """Subscribes to Service runtime events, executes matching remote tools, and submits results."""

    def __init__(
        self,
        *,
        connection: Connection,
        handlers: Mapping[str, ToolHandler],
        namespace: str | None = None,
    ) -> None:
        self._connection = connection
        self._handlers = dict(handlers)
        self._namespace = namespace
        self._in_flight: set[tuple[str, str]] = set()
        self._tasks: set[asyncio.Task[None]] = set()

    def _session_in_scope(self, metadata: Mapping[str, Json]) -> bool:
        if self._namespace is None:
            return True
        raw = metadata.get("namespace")
        resolved = raw.strip() if isinstance(raw, str) and raw.strip() else "default"
        return resolved == self._namespace

    async def sync_session(self, session_id: str) -> int:
        """Inspect one Session and dispatch any matching waiting external Tool Calls."""
        try:
            snapshot = await self._connection.status(session_id=session_id)
        except RequestError:
            return 0
        if not self._session_in_scope(snapshot["metadata"]):
            return 0
        dispatched = 0
        for call in snapshot["calls"]:
            if not call["awaiting_external_result"]:
                continue
            tool_name, arguments = _unpack_request(call["request"])
            if tool_name is None or tool_name not in self._handlers:
                continue
            key = (session_id, call["call_id"])
            if key in self._in_flight:
                continue
            self._in_flight.add(key)
            task = asyncio.create_task(
                self._execute_and_submit(
                    session_id=session_id,
                    call_id=call["call_id"],
                    tool_name=tool_name,
                    arguments=arguments,
                )
            )
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            dispatched += 1
        return dispatched

    async def sync_once(self) -> int:
        """Scan all Sessions with waiting calls and dispatch matching remote Tool Calls."""
        summaries = await self._connection.sessions()
        dispatched = 0
        for summary in summaries:
            if summary["waiting_call_count"] <= 0:
                continue
            if not self._session_in_scope(summary["metadata"]):
                continue
            dispatched += await self.sync_session(summary["session_id"])
        return dispatched

    async def _execute_and_submit(
        self,
        *,
        session_id: str,
        call_id: str,
        tool_name: str,
        arguments: dict[str, Json],
    ) -> None:
        key = (session_id, call_id)
        handler = self._handlers[tool_name]
        try:
            try:
                raw_result = handler(arguments)
                result = await raw_result if inspect.isawaitable(raw_result) else raw_result
            except Exception as exc:
                logger.warning(
                    "Remote tool %s failed for session=%s call=%s: %s",
                    tool_name,
                    session_id,
                    call_id,
                    exc,
                )
                try:
                    await self._connection.submit_tool_result(
                        session_id=session_id,
                        call_id=call_id,
                        result={"error": str(exc), "error_type": type(exc).__name__},
                        outcome="failed",
                    )
                except Exception as submit_exc:
                    logger.warning(
                        "Failed to submit error result for tool=%s session=%s call=%s: %s",
                        tool_name,
                        session_id,
                        call_id,
                        submit_exc,
                    )
                return

            try:
                await self._connection.submit_tool_result(
                    session_id=session_id,
                    call_id=call_id,
                    result=result,
                    outcome="succeeded",
                )
            except Exception as submit_exc:
                logger.warning(
                    "Failed to submit result for tool=%s session=%s call=%s: %s",
                    tool_name,
                    session_id,
                    call_id,
                    submit_exc,
                )
        finally:
            self._in_flight.discard(key)

    async def run(
        self,
        *,
        stop_event: asyncio.Event | None = None,
        reconnect_delay_seconds: float = 1.0,
    ) -> None:
        """Run the remote worker loop until ``stop_event`` is set or the task is cancelled."""
        stop = stop_event if stop_event is not None else asyncio.Event()
        await self.sync_once()
        while not stop.is_set():
            stream_task = asyncio.create_task(self._consume_runtime_events())
            stop_task = asyncio.create_task(stop.wait())
            try:
                done, pending = await asyncio.wait(
                    {stream_task, stop_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
                if stream_task in done and not stream_task.cancelled():
                    exc = stream_task.exception()
                    if exc is not None:
                        logger.warning("Remote worker event stream disconnected: %s", exc)
                if stop_task in done:
                    break
            except asyncio.CancelledError:
                for task in (stream_task, stop_task):
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
                break
            await asyncio.sleep(reconnect_delay_seconds)
            await self.sync_once()

        if self._tasks:
            await asyncio.gather(*tuple(self._tasks), return_exceptions=True)

    async def _consume_runtime_events(self) -> None:
        async with self._connection.runtime_events() as stream:
            async for item in stream:
                summary = item["summary"]
                if summary["waiting_call_count"] > 0 and self._session_in_scope(
                    summary["metadata"]
                ):
                    await self.sync_session(item["session_id"])
