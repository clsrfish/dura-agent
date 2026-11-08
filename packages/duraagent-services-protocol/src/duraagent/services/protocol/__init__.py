"""Service-owned client contracts, independent of Harness and host implementation objects."""

import json
from typing import Any, Protocol

from .contracts import (
    ActiveCallView,
    AdmissionView,
    ChoicesView,
    HistoryItem,
    Json,
    ModelResultView,
    ModelView,
    Outcome,
    PendingInputView,
    QuestionView,
    RequestError,
    RequestErrorCode,
    RequestErrorView,
    SessionState,
    SessionView,
)

__all__ = [
    "ERROR_STATUS",
    "HISTORY_ITEM_SCHEMA",
    "HISTORY_SCHEMA",
    "REQUEST_SCHEMAS",
    "SESSION_SCHEMA",
    "ActiveCallView",
    "AdmissionView",
    "ChoicesView",
    "HistoryItem",
    "Json",
    "ModelResultView",
    "ModelView",
    "Outcome",
    "PendingInputView",
    "QuestionView",
    "RequestError",
    "RequestErrorCode",
    "RequestErrorView",
    "RuntimeProtocol",
    "SessionState",
    "SessionView",
    "load_json",
]


class RuntimeProtocol(Protocol):
    """Client operations on one Service-hosted Runtime, independent of transport."""

    async def create(
        self,
        *,
        session_id: str,
        model: str,
        system_prompt: str = "",
        reasoning_effort: str | None = None,
    ) -> SessionView: ...

    async def send(
        self,
        *,
        session_id: str,
        content: str,
        input_id: str | None = None,
    ) -> SessionView: ...

    async def resume(self, *, session_id: str) -> SessionView: ...

    async def status(self, *, session_id: str) -> SessionView: ...

    async def history(self, *, session_id: str) -> list[HistoryItem]: ...

    async def answer(
        self,
        *,
        session_id: str,
        question_id: str,
        value: Json,
    ) -> SessionView: ...

    async def confirm(
        self,
        *,
        session_id: str,
        call_id: str,
        outcome: Outcome,
        result: Json,
    ) -> SessionView: ...


ERROR_STATUS: dict[RequestErrorCode, int] = {
    "unauthorized": 401,
    "runtime_not_found": 404,
    "invalid_request": 400,
    "session_not_found": 404,
    "session_exists": 409,
    "binding_mismatch": 409,
    "question_not_open": 409,
    "answer_rejected": 409,
    "confirmation_rejected": 409,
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
    "resume": object_schema({}),
    "answer": object_schema({"value": {}}),
    "confirm": object_schema({"outcome": {"enum": ["succeeded", "failed"]}, "result": {}}),
}
HISTORY_ITEM_SCHEMA = object_schema(
    {"index": {"type": "integer", "minimum": 0}, "recorded_at": TEXT, "event": {"type": "object"}}
)
HISTORY_SCHEMA = {"type": "array", "items": HISTORY_ITEM_SCHEMA}
SESSION_SCHEMA = object_schema(
    {
        "session_id": TEXT,
        "choices": object_schema(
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
        "state": {"enum": ["idle", "pending", "waiting", "unresolved", "failed"]},
        "pending_inputs": {
            "type": "array",
            "items": object_schema({"event_id": TEXT, "type": TEXT}),
        },
        "active_calls": {
            "type": "array",
            "items": object_schema(
                {
                    "call_id": TEXT,
                    "kind": TEXT,
                    "dependencies": {"type": "array", "items": TEXT},
                    "assignment": {"type": ["object", "null"]},
                    "unresolved": {"type": ["object", "null"]},
                }
            ),
        },
        "questions": {
            "type": "array",
            "items": object_schema(
                {
                    "question_id": TEXT,
                    "call_id": TEXT,
                    "value": {},
                    "answer_kind": TEXT,
                    "answer_version": {"type": "integer"},
                    "required": {"type": "boolean"},
                }
            ),
        },
        "latest_model_result": {
            "anyOf": [
                {"type": "null"},
                object_schema(
                    {
                        "call_id": TEXT,
                        "outcome": {"enum": ["succeeded", "failed"]},
                        "content": NULLABLE_TEXT,
                        "error": NULLABLE_TEXT,
                    }
                ),
            ]
        },
        "admission": object_schema({"created": {"type": "boolean"}, "event_id": TEXT}),
    },
    [
        "session_id",
        "choices",
        "state",
        "pending_inputs",
        "active_calls",
        "questions",
        "latest_model_result",
    ],
)
