from __future__ import annotations

import json

import aiosqlite
from pydantic import JsonValue, TypeAdapter

from dura_agent.core.session import AgentSessionConfig
from dura_agent.core.session.events import (
    EVENT_ADAPTER,
    Event,
    SessionStartedEvent,
)
from dura_agent.core.session.models import SessionBinding, SessionId
from dura_agent.core.tools.contracts import ToolOutcome

TOOL_OUTCOME_ADAPTER: TypeAdapter[ToolOutcome] = TypeAdapter(ToolOutcome)
JSON_VALUE_ADAPTER: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)


def validate_event_owner(event: Event, session_id: SessionId) -> None:
    if event.session_id != session_id:
        raise ValueError("event belongs to a different agent session")


def stored_event(row: aiosqlite.Row, session_id: SessionId) -> Event:
    event = EVENT_ADAPTER.validate_json(text_column(row, "event_json"))
    validate_event_owner(event, session_id)
    return event


async def fetch_one(
    connection: aiosqlite.Connection,
    query: str,
    parameters: tuple[object, ...],
) -> aiosqlite.Row:
    row = await fetch_optional(connection, query, parameters)
    if row is None:
        raise LookupError("expected one row")
    return row


async def fetch_optional(
    connection: aiosqlite.Connection,
    query: str,
    parameters: tuple[object, ...],
) -> aiosqlite.Row | None:
    cursor = await connection.execute(query, parameters)
    return await cursor.fetchone()


def text_column(row: aiosqlite.Row, column: str) -> str:
    value = row[column]
    if not isinstance(value, str):
        raise TypeError(f"{column} must be text")
    return value


def int_column(row: aiosqlite.Row, column: str) -> int:
    value = row[column]
    if not isinstance(value, int):
        raise TypeError(f"{column} must be an integer")
    return value


def optional_text_column(
    row: aiosqlite.Row,
    column: str,
) -> str | None:
    value = row[column]
    if value is not None and not isinstance(value, str):
        raise TypeError(f"{column} must be text or null")
    return value


def canonical_json(value: JsonValue) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def validate_session_projection(
    row: aiosqlite.Row,
    creation: SessionStartedEvent,
) -> None:
    config = AgentSessionConfig.model_validate_json(text_column(row, "config_json"))
    binding = SessionBinding.model_validate_json(text_column(row, "binding_json"))
    metadata = JSON_VALUE_ADAPTER.validate_json(text_column(row, "metadata_json"))
    if not isinstance(metadata, dict):
        raise TypeError("session metadata must be an object")
    if (
        config != creation.config
        or not binding.matches(creation.binding)
        or metadata != creation.metadata
    ):
        raise ValueError("Session query projection differs from its creation fact")
