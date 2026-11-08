from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from duraagent.harness.domain import (
    Call,
    ContributedFact,
    ModelResult,
    Question,
    ToolAssignment,
    ToolProposal,
    ToolReceipt,
)
from duraagent.harness.domain._model_input import ModelInput
from duraagent.harness.domain._records import CallRequest, Fact, new_id
from duraagent.harness.domain._validation import Json, nonblank


@dataclass(frozen=True, kw_only=True)
class ModelResponse:
    session_id: str
    call_id: str
    content: str | None = None
    outcome: str = "succeeded"
    error: str | None = None
    tool_calls: tuple[ToolProposal, ...] = ()
    stop_reason: str | None = None

    def __post_init__(self):
        self._validated_output()
        object.__setattr__(self, "tool_calls", deepcopy(tuple(self.tool_calls)))

    @property
    def definitive(self) -> bool:
        return self.outcome == "failed" or self.stop_reason in {
            None,
            "stop",
            "end_turn",
            "tool_calls",
        }

    def final_result(self) -> ModelResult:
        if not self.definitive:
            raise ValueError("An incomplete model report requires Outcome confirmation")
        return self._validated_output()

    def _validated_output(self) -> ModelResult:
        return ModelResult(
            session_id=self.session_id,
            call_id=self.call_id,
            outcome=self.outcome,
            content=self.content,
            error=self.error,
            tool_calls=self.tool_calls,
        )


type Report = ModelResponse | ToolReceipt


@dataclass(frozen=True, kw_only=True)
class ChildCallRequest:
    key: str
    request: CallRequest

    def __post_init__(self):
        nonblank(self.key, "child call site")
        if not isinstance(self.request, CallRequest):
            raise ValueError("Child work requires a Call request")


@dataclass(frozen=True, kw_only=True)
class Continue:
    facts: tuple[Fact, ...] = ()
    children: tuple[ChildCallRequest, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Reject:
    reason: str
    facts: tuple[Fact, ...] = ()

    def __post_init__(self):
        nonblank(self.reason, "rejection reason")


@dataclass(frozen=True, kw_only=True)
class Wait:
    dependencies: tuple[str, ...]
    facts: tuple[Fact, ...] = ()
    children: tuple[ChildCallRequest, ...] = ()

    def __post_init__(self):
        if not self.dependencies or len(set(self.dependencies)) != len(self.dependencies):
            raise ValueError("Waiting requires distinct, nonempty prerequisites")
        for identity in self.dependencies:
            nonblank(identity, "prerequisite")


type Decision = Continue | Reject | Wait


@dataclass(frozen=True, kw_only=True)
class CallContext:
    session_id: str
    request: CallRequest
    parent: Call | None = None
    children: tuple[Call, ...] = ()
    assignment: ToolAssignment | None = None
    model_input: ModelInput | None = None
    result: Report | None = None
    facts: tuple[ContributedFact, ...] = ()
    origin_id: str | None = None
    origin_version: str | None = None
    phase: str = "before"

    def fact(self, name: str, value: Json) -> ContributedFact:
        if self.origin_id is None or self.origin_version is None:
            raise ValueError("Only a bound interceptor may propose contributed Facts")
        return ContributedFact(
            session_id=self.session_id,
            call_id=self.request.call_id,
            origin_id=self.origin_id,
            origin_version=self.origin_version,
            hook=f"{self.request.kind}_call",
            phase=self.phase,
            name=name,
            value=value,
            correlation_id=self.request.correlation_id,
        )

    def question(
        self, name: str, value: Json, *, answer_kind: str, answer_version: int
    ) -> Question:
        fact = self.fact(name, value)
        return Question(
            session_id=fact.session_id,
            call_id=fact.call_id,
            origin_id=fact.origin_id,
            origin_version=fact.origin_version,
            hook=fact.hook,
            phase=fact.phase,
            name=fact.name,
            value=fact.value,
            answer_kind=answer_kind,
            answer_version=answer_version,
            correlation_id=fact.correlation_id,
        )


@dataclass(frozen=True, kw_only=True)
class RunContext:
    session_id: str
    run_id: str = field(default_factory=new_id)


@dataclass(frozen=True, kw_only=True)
class HistoryEntry:
    index: int
    fact: Fact
    recorded_at: datetime


@dataclass(frozen=True, kw_only=True)
class SessionSnapshot:
    history: tuple[HistoryEntry, ...]
    pending_inputs: tuple[Fact, ...]


@dataclass(frozen=True, kw_only=True)
class Admission:
    created: bool
    item: Fact | ToolReceipt


@dataclass(frozen=True, kw_only=True)
class StagedResult:
    result_id: str
    response: Report


@dataclass(frozen=True, kw_only=True)
class ToolExecution:
    state: str
    outcome: str | None = None
    result: Json = None
    received_at: datetime | None = None


class SessionNotFoundError(LookupError):
    """The requested Session has no accepted history."""


class SessionAlreadyExistsError(ValueError):
    """Strict creation found an existing Session instead of creating a new one."""


class SessionBindingError(ValueError):
    """The host capabilities cannot execute the stored Session binding."""


class QuestionNotOpenError(ValueError):
    """The requested Question is not open in this Session."""


class AnswerRejectedError(ValueError):
    """An Answer cannot be admitted against accepted state and earlier queued inputs."""


class ConfirmationRejectedError(ValueError):
    """The proposed confirmation conflicts with state or known evidence."""


class RunLeaseLostError(RuntimeError):
    """Protected work no longer belongs to this execution attempt."""


class ReceiptPendingError(ValueError):
    """A concurrently admitted receipt must be processed before advancing this Call."""


class Provider(Protocol):
    async def complete(self, context: CallContext) -> ModelResponse: ...
