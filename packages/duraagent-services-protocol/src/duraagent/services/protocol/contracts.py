"""Transport-independent service results and expected request rejections."""

from typing import Literal, NotRequired, TypedDict

type Json = bool | int | float | str | list[Json] | dict[str, Json] | None
type SessionState = Literal["idle", "pending", "waiting", "failed"]
type Outcome = Literal["succeeded", "failed"]
type RequestErrorCode = Literal[
    "unauthorized",
    "runtime_not_found",
    "invalid_request",
    "session_not_found",
    "session_exists",
    "binding_mismatch",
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
    event_id: str
    type: str


class ActiveCallView(TypedDict):
    call_id: str
    kind: str
    status: str
    waiting: bool
    execution_id: str | None
    request: dict[str, Json]
    assignment: dict[str, Json] | None


class ModelResultView(TypedDict):
    call_id: str
    outcome: str
    content: str | None
    error: str | None


class AdmissionView(TypedDict):
    created: bool
    event_id: str


class SessionView(TypedDict):
    session_id: str
    choices: ChoicesView
    state: SessionState
    pending_inputs: list[PendingInputView]
    active_calls: list[ActiveCallView]
    latest_model_result: ModelResultView | None
    admission: NotRequired[AdmissionView]


class HistoryItem(TypedDict):
    index: int
    recorded_at: str
    event: dict[str, Json]
