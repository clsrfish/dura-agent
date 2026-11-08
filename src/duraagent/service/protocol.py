"""Service-owned client contracts, independent of SDK and host implementation objects."""

import json
from typing import Any, Literal, NotRequired, Protocol, TypedDict

type Json = bool | int | float | str | list[Json] | dict[str, Json] | None
type SessionState = Literal["idle", "pending", "waiting", "unresolved", "failed"]
type Outcome = Literal["succeeded", "failed"]
type RequestErrorCode = Literal[
    "unauthorized",
    "runtime_not_found",
    "invalid_request",
    "session_not_found",
    "session_exists",
    "binding_mismatch",
    "question_not_open",
    "answer_rejected",
    "confirmation_rejected",
    "execution_conflict",
]


class RequestErrorView(TypedDict):
    code: RequestErrorCode
    message: str


class RequestError(RuntimeError):
    """An expected request rejection, not an execution result or an internal fault."""

    def __init__(self, *, code: RequestErrorCode, message: str) -> None:
        self.code: RequestErrorCode = code
        self.message = message
        super().__init__(f"[{code}] {message}")

    def as_dict(self) -> RequestErrorView:
        return {"code": self.code, "message": self.message}


class ModelView(TypedDict):
    name: str
    reasoning_effort: str | None
    context_window_tokens: int | None


class ChoicesView(TypedDict):
    system_prompt: str
    model: ModelView
    max_operations_per_run: int
    tools: list[str] | None


class PendingInputView(TypedDict):
    fact_id: str
    type: str


class ActiveCallView(TypedDict):
    call_id: str
    kind: str
    dependencies: list[str]
    assignment: dict[str, Json] | None
    unresolved: dict[str, Json] | None


class QuestionView(TypedDict):
    question_id: str
    call_id: str
    value: Json
    answer_kind: str
    answer_version: int
    required: bool


class ModelResultView(TypedDict):
    call_id: str
    outcome: str
    content: str | None
    error: str | None


class AdmissionView(TypedDict):
    created: bool
    fact_id: str


class SessionView(TypedDict):
    session_id: str
    choices: ChoicesView
    state: SessionState
    pending_inputs: list[PendingInputView]
    active_calls: list[ActiveCallView]
    questions: list[QuestionView]
    latest_model_result: ModelResultView | None
    admission: NotRequired[AdmissionView]


class HistoryItem(TypedDict):
    index: int
    recorded_at: str
    fact: dict[str, Json]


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
    {"index": {"type": "integer", "minimum": 0}, "recorded_at": TEXT, "fact": {"type": "object"}}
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
            "items": object_schema({"fact_id": TEXT, "type": TEXT}),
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
        "admission": object_schema({"created": {"type": "boolean"}, "fact_id": TEXT}),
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
