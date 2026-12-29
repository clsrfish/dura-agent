"""Client-side JSON decoding and response validation for the Service HTTP API."""

import json
from typing import Any


def load_json(text: str) -> Any:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    value = json.loads(text, object_pairs_hook=pairs)
    json.dumps(value, allow_nan=False)
    return value


def object_schema(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


TEXT = {"type": "string"}
NULLABLE_TEXT = {"type": ["string", "null"]}
MODEL_SCHEMA = {
    "type": "object",
    "properties": {
        **{
            field: {"type": "string", "minLength": 1}
            for field in ("name", "provider_id", "provider_type", "vendor", "model_id")
        },
        "display_name": {"type": "string", "pattern": r"\S"},
        "reasoning_efforts": {
            "type": "array",
            "items": {"type": "string", "pattern": r"\S"},
            "uniqueItems": True,
        },
        "max_context_window_tokens": {"type": "integer", "minimum": 1},
        "max_output_tokens": {"type": "integer", "minimum": 1},
    },
    "required": ["name", "provider_id", "provider_type", "vendor", "model_id"],
    "additionalProperties": False,
}
MODELS_SCHEMA = {"type": "array", "items": MODEL_SCHEMA}
SESSION_SUMMARY_SCHEMA = object_schema(
    {
        "session_id": {"type": "string", "pattern": r"\S"},
        "model": NULLABLE_TEXT,
        "metadata": {"type": "object"},
        "execution_state": {"enum": ["running", "waiting", "idle"]},
        "waiting_call_count": {"type": "integer", "minimum": 0},
        "pending_input_count": {"type": "integer", "minimum": 0},
        "last_wake_source": {"type": ["string", "null"], "pattern": r"\S"},
        "needs_attention": {"type": "boolean"},
        "can_resume": {"type": "boolean"},
        "created_at": {"type": "string", "minLength": 1},
        "updated_at": {"type": "string", "minLength": 1},
    }
)
SESSIONS_SCHEMA = {
    "type": "array",
    "items": SESSION_SUMMARY_SCHEMA,
    "uniqueItems": True,
}
HISTORY_ITEM_SCHEMA = object_schema(
    {"index": {"type": "integer", "minimum": 0}, "recorded_at": TEXT, "event": {"type": "object"}}
)
HISTORY_SCHEMA = {"type": "array", "items": HISTORY_ITEM_SCHEMA}
INPUT_RECEIPT_SCHEMA = object_schema(
    {"session_id": TEXT, "created": {"type": "boolean"}, "event_id": TEXT}
)
CANCEL_SESSION_RESULT_SCHEMA = object_schema(
    {
        "session_id": TEXT,
        "cancelled": {"type": "boolean"},
        "execution_state": {"enum": ["running", "waiting", "idle"]},
        "event_id": NULLABLE_TEXT,
    }
)
SESSION_USAGE_SCHEMA = object_schema(
    {
        "input_tokens": {"type": "integer", "minimum": 0},
        "output_tokens": {"type": "integer", "minimum": 0},
        "total_tokens": {"type": "integer", "minimum": 0},
        "latest_input_tokens": {"type": ["integer", "null"], "minimum": 0},
        "context_window_tokens": {"type": ["integer", "null"], "minimum": 1},
        "model_call_count": {"type": "integer", "minimum": 0},
        "tool_call_count": {"type": "integer", "minimum": 0},
        "compaction_count": {"type": "integer", "minimum": 0},
        "tool_durations_ms": {
            "type": "object",
            "additionalProperties": {"type": "integer", "minimum": 0},
        },
    }
)
SESSION_SCHEMA = {
    "type": "object",
    "properties": {
        "session_id": TEXT,
        "version": {"type": "integer", "minimum": 1},
        "config": object_schema(
            {
                "system_prompt": TEXT,
                "model": object_schema(
                    {
                        "name": TEXT,
                        "reasoning_effort": NULLABLE_TEXT,
                        "context_window_tokens": {"type": ["integer", "null"]},
                    }
                ),
                "max_operations_per_run": {"type": "integer"},
                "tools": {"type": ["array", "null"], "items": TEXT},
                "extension_config": {
                    "type": "object",
                    "additionalProperties": {"type": "object"},
                },
            }
        ),
        "metadata": {"type": "object"},
        "pending_inputs": {
            "type": "array",
            "items": object_schema(
                {
                    "event_id": TEXT,
                    "type": TEXT,
                    "disposition": {"enum": ["queued", "pending"]},
                }
            ),
        },
        "calls": {
            "type": "array",
            "items": object_schema(
                {
                    "call_id": TEXT,
                    "kind": TEXT,
                    "status": {"enum": ["before", "executing", "completed"]},
                    "waiting": {"type": "boolean"},
                    "awaiting_external_result": {"type": "boolean"},
                    "request": {"type": "object"},
                    "start": {"type": ["object", "null"]},
                    "result": {"type": ["object", "null"]},
                    "attempt_failure": {"type": ["object", "null"]},
                    "retry": {"type": ["object", "null"]},
                }
            ),
        },
        "usage": SESSION_USAGE_SCHEMA,
    },
    "required": [
        "session_id",
        "version",
        "config",
        "metadata",
        "pending_inputs",
        "calls",
    ],
    "additionalProperties": False,
}
EPHEMERAL_UPDATE_SCHEMA = object_schema(
    {
        "session_id": {"type": "string", "minLength": 1},
        "call_id": {"type": "string", "minLength": 1},
        "kind": {"enum": ["model_delta", "tool_progress"]},
        "text": NULLABLE_TEXT,
        "data": {},
        "timestamp": {"type": "string", "minLength": 1},
    }
)
RUNTIME_OBSERVATION_ITEM_SCHEMA = object_schema(
    {
        "kind": {
            "enum": [
                "session_created",
                "session_metadata_updated",
                "session_config_updated",
                "session_state_changed",
            ]
        },
        "session_id": {"type": "string", "pattern": r"\S"},
        "summary": SESSION_SUMMARY_SCHEMA,
        "timestamp": {"type": "string", "minLength": 1},
    }
)
TRIGGER_SCHEMA = object_schema(
    {
        "trigger_id": {"type": "string", "minLength": 1},
        "namespace": {"type": "string", "minLength": 1},
        "session_id": {"type": "string", "minLength": 1},
        "kind": {"enum": ["cron", "interval", "once", "webhook"]},
        "name": {"type": "string", "minLength": 1},
        "status": {"enum": ["active", "paused", "completed"]},
        "event_name": {"type": "string", "minLength": 1},
        "payload": {},
        "timezone": {"type": "string", "minLength": 1},
        "misfire_policy": {"enum": ["skip", "fire_once", "catch_up"]},
        "has_webhook_secret": {"type": "boolean"},
        "signature_header": {"type": "string", "minLength": 1},
        "fire_count": {"type": "integer", "minimum": 0},
        "created_at": {"type": "string", "minLength": 1},
        "updated_at": {"type": "string", "minLength": 1},
        "cron": NULLABLE_TEXT,
        "interval_seconds": {"type": ["number", "null"]},
        "run_at": NULLABLE_TEXT,
        "next_fire_at": NULLABLE_TEXT,
        "last_fired_at": NULLABLE_TEXT,
    }
)
TRIGGERS_SCHEMA = {"type": "array", "items": TRIGGER_SCHEMA}
DELETE_TRIGGER_SCHEMA = object_schema(
    {
        "trigger_id": {"type": "string", "minLength": 1},
        "deleted": {"type": "boolean"},
    }
)
EXTENSION_ACTION_SCHEMA = object_schema(
    {
        "name": {"type": "string", "minLength": 1},
        "description": TEXT,
        "input_schema": {"type": "object"},
    }
)
EXTENSION_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string", "minLength": 1},
        "version": NULLABLE_TEXT,
        "status": {"enum": ["active", "disabled", "missing"]},
        "enabled": {"type": "boolean"},
        "warning": NULLABLE_TEXT,
        "config_schema": {"type": "object"},
        "defaults": {"type": "object"},
        "config": {"type": "object"},
        "reload_policy": {"enum": ["immediate", "restart_required"]},
        "pending_restart": {"type": "boolean"},
        "capabilities": {
            "type": "object",
            "properties": {
                "tools": {"type": "array", "items": TEXT},
                "providers": {"type": "array", "items": TEXT},
                "interceptors": {"type": "array", "items": TEXT},
                "actions": {"type": "array", "items": EXTENSION_ACTION_SCHEMA},
            },
            "additionalProperties": False,
        },
    },
    "required": [
        "id",
        "version",
        "status",
        "enabled",
        "config_schema",
        "defaults",
        "config",
        "reload_policy",
    ],
    "additionalProperties": False,
}
EXTENSIONS_SCHEMA = object_schema(
    {
        "extensions": {"type": "array", "items": EXTENSION_SCHEMA},
    }
)
UPDATE_EXTENSION_RESULT_SCHEMA = object_schema(
    {
        "extension": {"oneOf": [EXTENSION_SCHEMA, {"type": "null"}]},
        "removed": {"type": "boolean"},
        "restart_required": {"type": "boolean"},
    }
)
INVOKE_EXTENSION_ACTION_RESULT_SCHEMA = object_schema(
    {
        "extension_id": {"type": "string", "minLength": 1},
        "action": {"type": "string", "minLength": 1},
        "result": {},
    }
)
PENDING_INPUT_UPDATED_SCHEMA = object_schema(
    {
        "session_id": TEXT,
        "event_id": TEXT,
        "content": TEXT,
    }
)
PENDING_INPUT_DELETED_SCHEMA = object_schema(
    {
        "session_id": TEXT,
        "event_id": TEXT,
        "deleted": {"type": "boolean"},
    }
)
