"""Client interaction contracts, independent of application and domain objects."""

from typing import Literal, NotRequired, Protocol, TypedDict

type Json = bool | int | float | str | list[Json] | dict[str, Json] | None
type SessionState = Literal["idle", "pending", "waiting", "unresolved", "failed"]
type Outcome = Literal["succeeded", "failed"]
type RequestErrorCode = Literal[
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
    """One selected endpoint. Expected rejections raise RequestError; faults propagate."""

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
