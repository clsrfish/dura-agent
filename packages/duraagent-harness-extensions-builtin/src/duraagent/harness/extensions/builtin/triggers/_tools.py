"""Harness tools allowing Sessions to manage durable triggers in their namespace."""

from __future__ import annotations

from dataclasses import dataclass

from duraagent.harness.domain._validation import Json
from duraagent.harness.extensions.api import BoundTool, ToolContext, ToolDefinition

from ._engine import TriggerEngine
from ._models import DEFAULT_SIGNATURE_HEADER, MisfirePolicy, TriggerKind, TriggerStatus


@dataclass(frozen=True)
class RegisterTriggerArguments:
    kind: TriggerKind
    name: str
    session_id: str | None = None
    trigger_id: str | None = None
    event_name: str | None = None
    payload: Json = None
    cron: str | None = None
    timezone: str = "UTC"
    interval_seconds: float | None = None
    run_at: str | None = None
    misfire_policy: MisfirePolicy = "fire_once"
    webhook_secret: str | None = None
    signature_header: str = DEFAULT_SIGNATURE_HEADER


@dataclass(frozen=True)
class ListTriggersArguments:
    session_id: str | None = None
    kind: TriggerKind | None = None
    status: TriggerStatus | None = None


@dataclass(frozen=True)
class TriggerIdArguments:
    trigger_id: str


def build_trigger_tools(engine: TriggerEngine) -> tuple[BoundTool, ...]:
    async def register_trigger_handler(
        arguments: RegisterTriggerArguments, context: ToolContext
    ) -> Json:
        target_session = (
            context.session_id if arguments.session_id is None else arguments.session_id
        )
        return engine.register_trigger(
            session_id=target_session,
            kind=arguments.kind,
            name=arguments.name,
            trigger_id=arguments.trigger_id,
            event_name=arguments.event_name,
            payload=arguments.payload,
            cron=arguments.cron,
            timezone=arguments.timezone,
            interval_seconds=arguments.interval_seconds,
            run_at=arguments.run_at,
            misfire_policy=arguments.misfire_policy,
            webhook_secret=arguments.webhook_secret,
            signature_header=arguments.signature_header,
        )

    async def list_triggers_handler(arguments: ListTriggersArguments, context: ToolContext) -> Json:
        return list(
            engine.list_triggers(
                session_id=arguments.session_id,
                kind=arguments.kind,
                status=arguments.status,
            )
        )

    async def pause_trigger_handler(arguments: TriggerIdArguments, context: ToolContext) -> Json:
        return engine.pause_trigger(trigger_id=arguments.trigger_id)

    async def resume_trigger_handler(arguments: TriggerIdArguments, context: ToolContext) -> Json:
        return engine.resume_trigger(trigger_id=arguments.trigger_id)

    async def delete_trigger_handler(arguments: TriggerIdArguments, context: ToolContext) -> Json:
        deleted = engine.delete_trigger(trigger_id=arguments.trigger_id)
        return {"trigger_id": arguments.trigger_id, "deleted": deleted}

    return (
        BoundTool(
            definition=ToolDefinition(
                name="register_trigger",
                description=(
                    "Register a durable cron, interval, one-shot, or webhook trigger "
                    "that wakes a Session via ExternalInputEvent."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "kind": {"enum": ["cron", "interval", "once", "webhook"]},
                        "name": {"type": "string"},
                        "session_id": {"type": ["string", "null"]},
                        "trigger_id": {"type": ["string", "null"]},
                        "event_name": {"type": ["string", "null"]},
                        "payload": {},
                        "cron": {"type": ["string", "null"]},
                        "timezone": {"type": "string"},
                        "interval_seconds": {"type": ["number", "null"]},
                        "run_at": {"type": ["string", "null"]},
                        "misfire_policy": {"enum": ["skip", "fire_once", "catch_up"]},
                        "webhook_secret": {"type": ["string", "null"]},
                        "signature_header": {"type": "string"},
                    },
                    "required": ["kind", "name"],
                    "additionalProperties": False,
                },
            ),
            arguments_type=RegisterTriggerArguments,
            handler=register_trigger_handler,
        ),
        BoundTool(
            definition=ToolDefinition(
                name="list_triggers",
                description="List durable triggers in the current namespace.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "session_id": {"type": ["string", "null"]},
                        "kind": {"enum": ["cron", "interval", "once", "webhook", None]},
                        "status": {"enum": ["active", "paused", "completed", None]},
                    },
                    "additionalProperties": False,
                },
            ),
            arguments_type=ListTriggersArguments,
            handler=list_triggers_handler,
        ),
        BoundTool(
            definition=ToolDefinition(
                name="pause_trigger",
                description="Pause a durable trigger by ID.",
                input_schema={
                    "type": "object",
                    "properties": {"trigger_id": {"type": "string"}},
                    "required": ["trigger_id"],
                    "additionalProperties": False,
                },
            ),
            arguments_type=TriggerIdArguments,
            handler=pause_trigger_handler,
        ),
        BoundTool(
            definition=ToolDefinition(
                name="resume_trigger",
                description="Resume a paused durable trigger by ID.",
                input_schema={
                    "type": "object",
                    "properties": {"trigger_id": {"type": "string"}},
                    "required": ["trigger_id"],
                    "additionalProperties": False,
                },
            ),
            arguments_type=TriggerIdArguments,
            handler=resume_trigger_handler,
        ),
        BoundTool(
            definition=ToolDefinition(
                name="delete_trigger",
                description="Delete a durable trigger by ID.",
                input_schema={
                    "type": "object",
                    "properties": {"trigger_id": {"type": "string"}},
                    "required": ["trigger_id"],
                    "additionalProperties": False,
                },
            ),
            arguments_type=TriggerIdArguments,
            handler=delete_trigger_handler,
        ),
    )
