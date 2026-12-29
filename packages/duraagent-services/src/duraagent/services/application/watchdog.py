"""Watchdog that settles orphaned external waiting Tool Calls after a timeout."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Collection, Mapping
from contextlib import suppress
from datetime import UTC, datetime

from duraagent.services.protocol import Json, RequestError

from .runtime import RuntimeEndpoint

logger = logging.getLogger(__name__)

DEFAULT_EXCLUDED_TOOL_NAMES: frozenset[str] = frozenset({"inquire"})


def _event_fields(event: Mapping[str, Json]) -> tuple[str | None, Mapping[str, Json]]:
    record = event.get("record")
    if isinstance(record, Mapping):
        event_type = record.get("type")
        fields = record.get("fields")
        if isinstance(fields, Mapping):
            return (event_type if isinstance(event_type, str) else None), fields
    raw_type = event.get("type")
    return (raw_type if isinstance(raw_type, str) else None), event


class WaitingCallWatchdog:
    """Periodically settles external waiting Tool Calls that exceed a timeout."""

    def __init__(
        self,
        *,
        endpoint: RuntimeEndpoint,
        timeout_seconds: float,
        excluded_tool_names: Collection[str] = DEFAULT_EXCLUDED_TOOL_NAMES,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        if isinstance(timeout_seconds, bool) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a positive number")
        self._endpoint = endpoint
        self._timeout_seconds = float(timeout_seconds)
        self._excluded_tool_names = frozenset(excluded_tool_names)
        self._now = now if now is not None else lambda: datetime.now(UTC)

    async def sweep_once(self) -> int:
        """Scan waiting Sessions and settle any eligible external Tool Calls past timeout."""
        summaries = await self._endpoint.sessions()
        now = self._now()
        settled = 0
        for summary in summaries:
            if summary["waiting_call_count"] <= 0:
                continue
            session_id = summary["session_id"]
            try:
                snapshot = await self._endpoint.status(session_id=session_id)
            except RequestError:
                continue
            eligible: list[tuple[str, str]] = []
            for call in snapshot["calls"]:
                if not call["awaiting_external_result"]:
                    continue
                _, fields = _event_fields(call["request"])
                tool_name = fields.get("name")
                if not isinstance(tool_name, str) or tool_name in self._excluded_tool_names:
                    continue
                eligible.append((call["call_id"], tool_name))
            if not eligible:
                continue

            history = await self._endpoint.history(session_id=session_id)
            started_by_call_id: dict[str, datetime] = {}
            for item in history:
                event_type, fields = _event_fields(item["event"])
                if event_type != "CallStartedEvent":
                    continue
                with suppress(ValueError):
                    ts = datetime.fromisoformat(item["recorded_at"])
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=UTC)
                    c_id = fields.get("call_id")
                    if isinstance(c_id, str):
                        started_by_call_id[c_id] = ts

            for call_id, tool_name in eligible:
                started_at = started_by_call_id.get(call_id)
                if started_at is None:
                    continue
                elapsed = (now - started_at).total_seconds()
                if elapsed < self._timeout_seconds:
                    continue
                try:
                    await self._endpoint.submit_tool_result(
                        session_id=session_id,
                        call_id=call_id,
                        result={
                            "error": (
                                f"External tool call '{tool_name}' timed out after "
                                f"{self._timeout_seconds:g}s"
                            )
                        },
                        outcome="failed",
                    )
                    settled += 1
                except RequestError as exc:
                    logger.debug(
                        "Watchdog skipped settling session=%s call=%s: %s",
                        session_id,
                        call_id,
                        exc,
                    )
        return settled

    async def run(
        self,
        *,
        poll_interval_seconds: float = 5.0,
        stop_event: asyncio.Event | None = None,
    ) -> None:
        if isinstance(poll_interval_seconds, bool) or poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be a positive number")
        while stop_event is None or not stop_event.is_set():
            try:
                await self.sweep_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("WaitingCallWatchdog sweep failed")
            if stop_event is None:
                await asyncio.sleep(poll_interval_seconds)
            else:
                with suppress(TimeoutError):
                    await asyncio.wait_for(stop_event.wait(), timeout=poll_interval_seconds)
