from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from typing import ClassVar
from uuid import uuid4

from ._validation import Json, aware_time, finite_json, nonblank
from ._values import AssignmentTerms, SessionBinding, SessionChoices


def new_id() -> str:
    return uuid4().hex


@dataclass(frozen=True, kw_only=True)
class Fact:
    session_id: str
    fact_id: str = field(default_factory=new_id)
    causation_id: str | None = None
    correlation_id: str | None = None
    dependencies: tuple[str, ...] = ()

    def __post_init__(self):
        nonblank(self.session_id, "Session identity")
        nonblank(self.fact_id, "Fact identity")
        for name in ("causation_id", "correlation_id"):
            if getattr(self, name) is not None:
                nonblank(getattr(self, name), name)
        if not isinstance(self.dependencies, tuple | list):
            raise ValueError("Prerequisites must be a sequence of identities")
        for dependency in self.dependencies:
            nonblank(dependency, "prerequisite")
        if len(set(self.dependencies)) != len(self.dependencies):
            raise ValueError("Duplicate prerequisites")
        if self.fact_id in self.dependencies:
            raise ValueError("A Fact cannot depend on itself")
        object.__setattr__(self, "dependencies", tuple(self.dependencies))


@dataclass(frozen=True, kw_only=True)
class SessionCreated(Fact):
    config: SessionChoices = field(default_factory=SessionChoices)
    binding: SessionBinding = field(default_factory=SessionBinding)
    metadata: dict[str, Json] = field(default_factory=dict)

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.config, SessionChoices) or not isinstance(
            self.binding, SessionBinding
        ):
            raise ValueError("Invalid Session creation choices")
        if not isinstance(self.metadata, dict):
            raise ValueError("Session metadata must be a JSON object")
        finite_json(self.metadata)
        object.__setattr__(self, "metadata", deepcopy(self.metadata))


@dataclass(frozen=True, kw_only=True)
class UserInput(Fact):
    content: str

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.content, str):
            raise ValueError("User input must be text")


@dataclass(frozen=True, kw_only=True)
class CallFact(Fact):
    call_id: str

    def __post_init__(self):
        super().__post_init__()
        nonblank(self.call_id, "Call identity")


@dataclass(frozen=True, kw_only=True)
class CallRequest(CallFact):
    call_id: str = field(default_factory=new_id)
    parent_request_id: str | None = None
    child_key: str | None = None
    origin_id: str | None = None
    kind: ClassVar[str]

    def __post_init__(self):
        super().__post_init__()
        if (self.parent_request_id is None) != (self.child_key is None):
            raise ValueError("A child needs both a parent and a call-site key")
        if self.parent_request_id is not None:
            nonblank(self.parent_request_id, "parent request")
            nonblank(self.child_key, "child key")
            if self.parent_request_id == self.fact_id:
                raise ValueError("A Call cannot own itself")
        if self.origin_id is not None:
            nonblank(self.origin_id, "creator")
            if self.parent_request_id is None:
                raise ValueError("A child creator requires a parent")


@dataclass(frozen=True, kw_only=True)
class ModelCallRequest(CallRequest):
    kind: ClassVar[str] = "model"
    prompt: str | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.prompt is not None and not isinstance(self.prompt, str):
            raise ValueError("Model prompt must be text")


@dataclass(frozen=True, kw_only=True)
class ToolCallRequest(CallRequest):
    kind: ClassVar[str] = "tool"
    name: str
    arguments: dict[str, Json]
    model_call_id: str | None = None
    proposal_id: str | None = None

    def __post_init__(self):
        super().__post_init__()
        nonblank(self.name, "tool name")
        if not isinstance(self.arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")
        finite_json(self.arguments)
        if (self.model_call_id is None) != (self.proposal_id is None):
            raise ValueError("Incomplete proposal origin")
        for identity in (self.model_call_id, self.proposal_id):
            if identity is not None:
                nonblank(identity, "proposal origin")
        object.__setattr__(self, "arguments", deepcopy(self.arguments))


@dataclass(frozen=True, kw_only=True)
class ToolProposal:
    proposal_id: str
    name: str
    arguments: dict[str, Json]

    def __post_init__(self):
        nonblank(self.proposal_id, "proposal identity")
        nonblank(self.name, "tool name")
        if not isinstance(self.arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")
        finite_json(self.arguments)
        object.__setattr__(self, "arguments", deepcopy(self.arguments))


@dataclass(frozen=True, kw_only=True)
class ToolAssignment(CallFact):
    tool_name: str
    tool_version: str
    terms: AssignmentTerms

    def __post_init__(self):
        super().__post_init__()
        nonblank(self.tool_name, "tool name")
        nonblank(self.tool_version, "tool version")
        if not isinstance(self.terms, AssignmentTerms):
            raise ValueError("Assignment requires response terms")


@dataclass(frozen=True, kw_only=True)
class ToolReceipt:
    session_id: str
    call_id: str
    assignment_id: str
    result: Json
    outcome: str = "succeeded"
    received_at: datetime | None = None

    def __post_init__(self):
        for name in ("session_id", "call_id", "assignment_id"):
            nonblank(getattr(self, name), name)
        if self.outcome not in {"succeeded", "failed", "unknown"}:
            raise ValueError("Invalid tool report outcome")
        finite_json(self.result)
        aware_time(self.received_at)
        object.__setattr__(self, "result", deepcopy(self.result))


@dataclass(frozen=True, kw_only=True)
class OutcomeConfirmation:
    session_id: str
    call_id: str
    outcome: str
    result: Json

    def __post_init__(self):
        nonblank(self.session_id, "Session identity")
        nonblank(self.call_id, "Call identity")
        if self.outcome not in {"succeeded", "failed"}:
            raise ValueError("Confirmation must establish a definitive outcome")
        finite_json(self.result)
        object.__setattr__(self, "result", deepcopy(self.result))


@dataclass(frozen=True, kw_only=True)
class FinalResult(CallFact):
    outcome: str = "succeeded"
    confirmation: OutcomeConfirmation | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.outcome not in {"succeeded", "failed"}:
            raise ValueError("A Final result must be definitive")
        if self.confirmation is not None and not isinstance(self.confirmation, OutcomeConfirmation):
            raise ValueError("Invalid confirmation basis")


@dataclass(frozen=True, kw_only=True)
class ModelResult(FinalResult):
    content: str | None = None
    error: str | None = None
    tool_calls: tuple[ToolProposal, ...] = ()

    def __post_init__(self):
        super().__post_init__()
        if self.outcome == "succeeded":
            if not isinstance(self.content, str) or self.error is not None:
                raise ValueError("Successful model output requires content and no error")
        elif (
            not isinstance(self.error, str)
            or not self.error.strip()
            or (self.content is not None or self.tool_calls)
        ):
            raise ValueError("Failed model output requires an error and no output")
        if any(not isinstance(proposal, ToolProposal) for proposal in self.tool_calls):
            raise ValueError("Invalid tool proposal")
        if len({proposal.proposal_id for proposal in self.tool_calls}) != len(self.tool_calls):
            raise ValueError("Duplicate proposal identities within a model response")
        object.__setattr__(self, "tool_calls", deepcopy(tuple(self.tool_calls)))


@dataclass(frozen=True, kw_only=True)
class ToolResult(FinalResult):
    result: Json
    model_call_id: str | None = None
    proposal_id: str | None = None
    assignment_id: str | None = None
    received_at: datetime | None = None

    def __post_init__(self):
        super().__post_init__()
        finite_json(self.result)
        aware_time(self.received_at)
        if (self.model_call_id is None) != (self.proposal_id is None):
            raise ValueError("Incomplete tool result origin")
        object.__setattr__(self, "result", deepcopy(self.result))


@dataclass(frozen=True, kw_only=True)
class ContributedFact(CallFact):
    origin_id: str
    origin_version: str
    hook: str
    phase: str
    name: str
    value: Json
    data_version: int = 1

    def __post_init__(self):
        super().__post_init__()
        for name in ("origin_id", "origin_version", "name"):
            nonblank(getattr(self, name), name)
        if self.hook not in {"model_call", "tool_call"} or self.phase not in {"before", "after"}:
            raise ValueError("Invalid contribution point")
        if type(self.data_version) is not int or self.data_version <= 0:
            raise ValueError("Invalid contribution data version")
        finite_json(self.value)
        object.__setattr__(self, "value", deepcopy(self.value))


@dataclass(frozen=True, kw_only=True)
class Question(ContributedFact):
    answer_kind: str
    answer_version: int

    def __post_init__(self):
        super().__post_init__()
        nonblank(self.answer_kind, "expected answer kind")
        if type(self.answer_version) is not int or self.answer_version <= 0:
            raise ValueError("Invalid expected answer version")

    def answer(self, kind: str, value: Json) -> Answer:
        return Answer(
            session_id=self.session_id,
            call_id=self.call_id,
            origin_id=self.origin_id,
            origin_version=self.origin_version,
            hook=self.hook,
            phase=self.phase,
            name=kind,
            data_version=self.answer_version,
            value=value,
            question_id=self.fact_id,
            causation_id=self.fact_id,
            correlation_id=self.correlation_id,
        )


@dataclass(frozen=True, kw_only=True)
class Answer(ContributedFact):
    question_id: str

    def __post_init__(self):
        super().__post_init__()
        nonblank(self.question_id, "answered Question")


@dataclass(frozen=True, kw_only=True)
class PrerequisitesRequired(CallFact):
    origin_id: str | None = None

    def __post_init__(self):
        super().__post_init__()
        if not self.dependencies:
            raise ValueError("Waiting requires genuine prerequisites")
        if self.origin_id is not None:
            nonblank(self.origin_id, "wait creator")


@dataclass(frozen=True, kw_only=True)
class OutcomeUnresolved(CallFact):
    reason: str
    evidence: ModelResult | ToolResult | None = None

    def __post_init__(self):
        super().__post_init__()
        nonblank(self.reason, "unresolved outcome reason")
        if self.dependencies:
            raise ValueError("Unresolved outcomes are not prerequisite waits")
        if self.evidence is not None and (
            not isinstance(self.evidence, ModelResult | ToolResult)
            or self.evidence.session_id != self.session_id
            or self.evidence.call_id != self.call_id
        ):
            raise ValueError("Unresolved evidence must belong to this Call")
