"""Service-owned wire contracts, independent of clients and Harness implementation objects."""

import json
from typing import Any, Protocol

from .contracts import (
    CallResource,
    HistoryItem,
    InputReceipt,
    InputReference,
    Json,
    ModelConfiguration,
    ModelResource,
    Outcome,
    RequestError,
    RequestErrorCode,
    RequestErrorData,
    SessionConfiguration,
    SessionResource,
)

__all__ = [
    "ERROR_STATUS",
    "HISTORY_ITEM_SCHEMA",
    "HISTORY_SCHEMA",
    "INPUT_RECEIPT_SCHEMA",
    "MODELS_SCHEMA",
    "MODEL_SCHEMA",
    "REQUEST_SCHEMAS",
    "SESSION_SCHEMA",
    "CallResource",
    "HistoryItem",
    "InputReceipt",
    "InputReference",
    "Json",
    "ModelConfiguration",
    "ModelResource",
    "Outcome",
    "RequestError",
    "RequestErrorCode",
    "RequestErrorData",
    "RuntimeProtocol",
    "SessionConfiguration",
    "SessionResource",
    "load_json",
]


class RuntimeProtocol(Protocol):
    """Resource and admission operations on one Service-hosted Runtime."""

    async def models(self) -> list[ModelResource]: ...

    async def create(
        self,
        *,
        session_id: str,
        model: str,
        system_prompt: str = "",
        reasoning_effort: str | None = None,
    ) -> SessionResource: ...

    async def send(
        self,
        *,
        session_id: str,
        content: str,
        input_id: str | None = None,
    ) -> InputReceipt: ...

    async def resume(self, *, session_id: str, input_id: str | None = None) -> InputReceipt: ...

    async def status(self, *, session_id: str) -> SessionResource: ...

    async def history(self, *, session_id: str) -> list[HistoryItem]: ...

    async def submit_event(self, *, session_id: str, event: dict[str, Json]) -> InputReceipt: ...

    async def submit_tool_result(
        self,
        *,
        session_id: str,
        call_id: str,
        result: Json,
        outcome: Outcome = "succeeded",
    ) -> InputReceipt: ...


ERROR_STATUS: dict[RequestErrorCode, int] = {
    "unauthorized": 401,
    "runtime_not_found": 404,
    "invalid_request": 400,
    "session_not_found": 404,
    "session_exists": 409,
    "binding_mismatch": 409,
    "execution_conflict": 409,
}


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


def object_schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if required is None else required,
        "additionalProperties": False,
    }


TEXT = {"type": "string"}
NULLABLE_TEXT = {"type": ["string", "null"]}
MODEL_SCHEMA = object_schema(
    {
        field: {"type": "string", "minLength": 1}
        for field in ("name", "provider_id", "provider_type", "vendor", "model_id")
    }
)
MODELS_SCHEMA = {"type": "array", "items": MODEL_SCHEMA}
REQUEST_SCHEMAS = {
    "create": object_schema(
        {
            "session_id": TEXT,
            "model": TEXT,
            "system_prompt": TEXT,
            "reasoning_effort": NULLABLE_TEXT,
        },
        ["session_id", "model"],
    ),
    "send": object_schema({"content": TEXT, "input_id": NULLABLE_TEXT}, ["content"]),
    "resume": object_schema({"input_id": NULLABLE_TEXT}, []),
    "submit_event": object_schema({"event": {"type": "object"}}),
    "submit_tool_result": object_schema(
        {
            "outcome": {"enum": ["succeeded", "failed"]},
            "result": {},
        },
        ["result"],
    ),
}
HISTORY_ITEM_SCHEMA = object_schema(
    {"index": {"type": "integer", "minimum": 0}, "recorded_at": TEXT, "event": {"type": "object"}}
)
HISTORY_SCHEMA = {"type": "array", "items": HISTORY_ITEM_SCHEMA}
INPUT_RECEIPT_SCHEMA = object_schema(
    {"session_id": TEXT, "created": {"type": "boolean"}, "event_id": TEXT}
)
SESSION_SCHEMA = object_schema(
    {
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
            }
        ),
        "metadata": {"type": "object"},
        "pending_inputs": {
            "type": "array",
            "items": object_schema({"event_id": TEXT, "type": TEXT}),
        },
        "calls": {
            "type": "array",
            "items": object_schema(
                {
                    "call_id": TEXT,
                    "kind": TEXT,
                    "status": {"enum": ["before", "executing", "completed"]},
                    "waiting": {"type": "boolean"},
                    "request": {"type": "object"},
                    "start": {"type": ["object", "null"]},
                    "result": {"type": ["object", "null"]},
                    "attempt_failure": {"type": ["object", "null"]},
                    "retry": {"type": ["object", "null"]},
                }
            ),
        },
    },
)
