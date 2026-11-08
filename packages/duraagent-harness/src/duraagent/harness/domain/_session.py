from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import replace

from ._call import Call
from ._records import (
    Answer,
    CallFact,
    CallRequest,
    ContributedFact,
    Fact,
    FinalResult,
    ModelCallRequest,
    ModelResult,
    OutcomeConfirmation,
    OutcomeUnresolved,
    PrerequisitesRequired,
    Question,
    SessionCreated,
    ToolAssignment,
    ToolCallRequest,
    ToolProposal,
    ToolReceipt,
    ToolResult,
    UserInput,
    new_id,
)
from ._validation import Json, json_equal, revalidated
from ._values import SessionBinding, SessionChoices

_RECORDS = (
    SessionCreated,
    UserInput,
    ModelCallRequest,
    ToolCallRequest,
    ToolAssignment,
    ModelResult,
    ToolResult,
    ContributedFact,
    Question,
    Answer,
    PrerequisitesRequired,
    OutcomeUnresolved,
)


class Session:
    def __init__(self, history: Iterable[Fact]):
        self._history: tuple[Fact, ...] = ()
        self._facts: dict[str, Fact] = {}
        self._requests: dict[str, CallRequest] = {}
        for candidate in history:
            if type(candidate) not in _RECORDS:
                raise ValueError("Only declared Fact records can enter Session history")
            self._apply(revalidated(candidate))
        if not self._history:
            raise ValueError("A Session requires its creation Fact")

    @classmethod
    def replay(cls, history: Iterable[Fact]) -> Session:
        return cls(history)

    @property
    def _creation(self) -> SessionCreated:
        creation = self._history[0]
        if not isinstance(creation, SessionCreated):
            raise ValueError("Missing Session creation")
        return creation

    @property
    def session_id(self) -> str:
        return self._creation.session_id

    @property
    def config(self) -> SessionChoices:
        return deepcopy(self._creation.config)

    @property
    def binding(self) -> SessionBinding:
        return deepcopy(self._creation.binding)

    @property
    def metadata(self) -> dict[str, Json]:
        return deepcopy(self._creation.metadata)

    @property
    def history(self) -> tuple[Fact, ...]:
        return deepcopy(self._history)

    @property
    def calls(self) -> dict[str, Call]:
        return {identity: Call._owned(self, identity) for identity in self._requests}

    @property
    def contributed_facts(self) -> list[ContributedFact]:
        return [deepcopy(fact) for fact in self._history if isinstance(fact, ContributedFact)]

    @property
    def open_questions(self) -> tuple[Question, ...]:
        return tuple(
            deepcopy(fact)
            for fact in self._history
            if isinstance(fact, Question)
            and not self._complete(fact.fact_id)
            and not self.calls[fact.call_id].finished
        )

    @property
    def required_questions(self) -> tuple[Question, ...]:
        required = {identity for call in self.calls.values() for identity in call.dependencies}
        return tuple(question for question in self.open_questions if question.fact_id in required)

    @property
    def waiting_calls(self) -> tuple[Call, ...]:
        return tuple(call for call in self.calls.values() if call.dependency_wait is not None)

    @property
    def active_call(self) -> Call | None:
        root = next(
            (call for call in self.calls.values() if call.parent is None and not call.finished),
            None,
        )
        if root is None:
            return None
        ready = self._ready(root)
        return ready[0] if ready else root

    @property
    def model_pending(self) -> bool:
        return isinstance(self.next_request(), ModelCallRequest)

    def _ready(self, call: Call) -> list[Call]:
        if call.finished or call.blocked:
            return []
        if not call.dependencies:
            return [call]
        ready = []
        for identity in call.dependencies:
            prerequisite = self._facts[identity]
            if isinstance(prerequisite, CallRequest):
                ready.extend(self._ready(Call._owned(self, prerequisite.call_id)))
        return ready

    def _complete(self, identity: str) -> bool:
        fact = self._facts.get(identity)
        if fact is None:
            return False
        if isinstance(fact, CallRequest):
            return Call._owned(self, fact.call_id).finished
        if isinstance(fact, Question):
            return any(
                isinstance(answer, Answer) and answer.question_id == identity
                for answer in self._history
            )
        return True

    def tool_proposals(self) -> tuple[ToolProposal, ...]:
        for fact in reversed(self._history):
            if (
                isinstance(fact, ModelResult)
                and self._requests[fact.call_id].parent_request_id is None
            ):
                return deepcopy(fact.tool_calls)
        return ()

    def next_request(self) -> CallRequest | None:
        active = self.active_call
        if active is not None:
            return active.request
        last_model = next(
            (
                fact
                for fact in reversed(self._history)
                if isinstance(fact, ModelResult)
                and self._requests[fact.call_id].parent_request_id is None
            ),
            None,
        )
        if last_model is not None:
            for proposal in last_model.tool_calls:
                if not any(
                    isinstance(request, ToolCallRequest)
                    and (request.model_call_id, request.proposal_id)
                    == (last_model.call_id, proposal.proposal_id)
                    for request in self._requests.values()
                ):
                    return ToolCallRequest(
                        session_id=self.session_id,
                        model_call_id=last_model.call_id,
                        proposal_id=proposal.proposal_id,
                        name=proposal.name,
                        arguments=proposal.arguments,
                        correlation_id=last_model.correlation_id,
                    )
            if last_model.tool_calls:
                return ModelCallRequest(session_id=self.session_id)
        boundary = max(
            (
                index
                for index, fact in enumerate(self._history)
                if isinstance(fact, ModelCallRequest) and fact.parent_request_id is None
            ),
            default=-1,
        )
        if any(isinstance(fact, UserInput) for fact in self._history[boundary + 1 :]):
            return ModelCallRequest(session_id=self.session_id)
        return None

    def accept(self, *facts: Fact) -> Session:
        return Session.replay((*self._history, *facts))

    def accept_receipt(self, receipt: ToolReceipt) -> Session:
        receipt = revalidated(receipt)
        if not isinstance(receipt, ToolReceipt) or receipt.session_id != self.session_id:
            raise ValueError("Receipt belongs to another Session")
        request = self._requests.get(receipt.call_id)
        if not isinstance(request, ToolCallRequest):
            raise ValueError("Receipt does not identify a Tool Call")
        return self.accept(
            ToolResult(
                session_id=self.session_id,
                call_id=request.call_id,
                model_call_id=request.model_call_id,
                proposal_id=request.proposal_id,
                assignment_id=receipt.assignment_id,
                received_at=receipt.received_at,
                outcome=receipt.outcome,
                result=receipt.result,
            )
        )

    def confirm(self, confirmation: OutcomeConfirmation) -> Session:
        confirmation = revalidated(confirmation)
        return self.accept(self._confirmed_result(confirmation))

    def _confirmed_result(self, confirmation: OutcomeConfirmation) -> ModelResult | ToolResult:
        if confirmation.session_id != self.session_id or confirmation.call_id not in self._requests:
            raise ValueError("Confirmation belongs to another Session or Call")
        call = self.calls[confirmation.call_id]
        unresolved = call.unresolved
        if unresolved is None:
            raise ValueError("Only an unresolved outcome may be confirmed")
        evidence = unresolved.evidence
        if evidence is not None:
            known = (
                evidence.result
                if isinstance(evidence, ToolResult)
                else evidence.content
                if evidence.outcome == "succeeded"
                else evidence.error
            )
            if evidence.outcome != confirmation.outcome or not json_equal(
                known, confirmation.result
            ):
                raise ValueError("Confirmation contradicts definitive known evidence")
            return replace(evidence, fact_id=new_id(), confirmation=confirmation)
        request = call.request
        if isinstance(request, ModelCallRequest):
            if not isinstance(confirmation.result, str):
                raise ValueError("A model confirmation requires text")
            return ModelResult(
                session_id=self.session_id,
                call_id=request.call_id,
                outcome=confirmation.outcome,
                content=confirmation.result if confirmation.outcome == "succeeded" else None,
                error=confirmation.result if confirmation.outcome == "failed" else None,
                confirmation=confirmation,
            )
        if not isinstance(request, ToolCallRequest):
            raise ValueError("Unknown Call family")
        return ToolResult(
            session_id=self.session_id,
            call_id=request.call_id,
            model_call_id=request.model_call_id,
            proposal_id=request.proposal_id,
            assignment_id=call.assignment.fact_id if call.assignment is not None else None,
            outcome=confirmation.outcome,
            result=confirmation.result,
            confirmation=confirmation,
        )

    def _apply(self, fact: Fact) -> None:
        if not self._history:
            if not isinstance(fact, SessionCreated) or fact.dependencies:
                raise ValueError("A Session must start with its creation Fact")
        else:
            if isinstance(fact, SessionCreated):
                raise ValueError("Session choices cannot be replaced")
            if fact.session_id != self.session_id or fact.fact_id in self._facts:
                raise ValueError("Foreign Session or duplicate Fact identity")
            self._check_dependencies(fact)
            if isinstance(fact, CallRequest):
                self._check_request(fact)
            elif isinstance(fact, Answer):
                self._check_answer(fact)
            elif isinstance(fact, CallFact):
                if fact.call_id not in self._requests:
                    raise ValueError("Call record has no accepted request")
                call = self.calls[fact.call_id]
                if isinstance(fact, ContributedFact):
                    if call.finished or fact.hook != f"{call.request.kind}_call":
                        raise ValueError("Contribution has no open owning Call at its hook")
                else:
                    abandoned = self._abandoned(fact)
                    call._check_transition(fact, abandoned=abandoned)
                    if (
                        isinstance(fact, ToolAssignment)
                        and call.parent is not None
                        and not self._required_child(call.request.fact_id)
                    ):
                        raise ValueError(
                            "Queued child work cannot be assigned before its parent waits"
                        )
                    if isinstance(fact, PrerequisitesRequired):
                        self._check_wait(fact, call)
                    if isinstance(fact, FinalResult):
                        self._check_result(fact, call, abandoned=abandoned)
        self._facts[fact.fact_id] = fact
        if isinstance(fact, CallRequest):
            self._requests[fact.call_id] = fact
        self._history += (fact,)

    def _abandoned(self, fact: Fact) -> bool:
        if not isinstance(fact, FinalResult) or fact.call_id not in self._requests:
            return False
        parent = self.calls[fact.call_id].parent
        return (
            parent is not None
            and parent.outcome == "failed"
            and parent.result is not None
            and fact.causation_id == parent.result.fact_id
        )

    def _check_dependencies(self, fact: Fact) -> None:
        for identity in fact.dependencies:
            if identity not in self._facts:
                raise ValueError("Prerequisites must already be known in this Session")
            if not self._complete(identity) and not isinstance(
                fact, CallRequest | PrerequisitesRequired
            ):
                raise ValueError("Ordinary Facts require completed prerequisites")

    def _check_request(self, request: CallRequest) -> None:
        if request.call_id in self._requests:
            raise ValueError("Call identity is already accepted")
        if request.parent_request_id is None:
            if any(call.parent is None and not call.finished for call in self.calls.values()):
                raise ValueError("Only one root Call may be unfinished")
            if any(not self._complete(identity) for identity in request.dependencies):
                raise ValueError("Only child requests may introduce unfinished prerequisites")
            if isinstance(request, ModelCallRequest) and isinstance(
                self.next_request(), ToolCallRequest
            ):
                raise ValueError("Tool proposals must finish before the next root model Call")
            if isinstance(request, ToolCallRequest):
                self._check_proposal(request)
            return
        parent_request = self._facts.get(request.parent_request_id)
        if not isinstance(parent_request, CallRequest):
            raise ValueError("Unknown parent request")
        parent = self.calls[parent_request.call_id]
        if parent.finished or parent.blocked or parent.dependency_wait is not None:
            raise ValueError("Child work requires a runnable parent")
        if any(
            (child.request.origin_id, child.request.child_key)
            == (request.origin_id, request.child_key)
            for child in parent.children
        ):
            raise ValueError("Child call site is already used by this creator")
        if request.origin_id is not None:
            rule = self.binding.interceptor(f"{parent_request.kind}_call", request.origin_id)
            if "before" not in rule.phases:
                raise ValueError("Child creator must be bound to the before phase")
            ancestor: Call | None = parent
            while ancestor is not None:
                ancestor_parent = ancestor.parent
                if (
                    ancestor_parent is not None
                    and ancestor_parent.request.kind == parent_request.kind
                    and ancestor.request.origin_id == request.origin_id
                    and ancestor.request.child_key == request.child_key
                ):
                    raise ValueError("Recursive interceptor call site")
                ancestor = ancestor_parent
        for identity in request.dependencies:
            dependency = self._facts[identity]
            if identity == parent_request.fact_id:
                raise ValueError("A child cannot depend on its parent")
            if not self._complete(identity):
                if isinstance(dependency, CallRequest):
                    if dependency.parent_request_id != parent_request.fact_id:
                        raise ValueError("A child may depend only on earlier siblings")
                elif isinstance(dependency, Question):
                    self._check_question_owner(dependency, parent, request.origin_id)
                else:
                    raise ValueError("Unsupported incomplete prerequisite")

    def _check_proposal(self, request: ToolCallRequest) -> None:
        origin = self._requests.get(request.model_call_id or "")
        if not isinstance(origin, ModelCallRequest) or origin.parent_request_id is not None:
            raise ValueError("Root tool work requires an originating root model response")
        result = self.calls[origin.call_id].model_result
        proposal = (
            next(
                (item for item in result.tool_calls if item.proposal_id == request.proposal_id),
                None,
            )
            if result is not None
            else None
        )
        if (
            proposal is None
            or proposal.name != request.name
            or not json_equal(proposal.arguments, request.arguments)
        ):
            raise ValueError("Tool request does not preserve its model proposal")
        if any(
            isinstance(existing, ToolCallRequest)
            and (existing.model_call_id, existing.proposal_id)
            == (request.model_call_id, request.proposal_id)
            for existing in self._requests.values()
        ):
            raise ValueError("A proposal cannot establish a second Call")

    def _check_question_owner(self, question: Question, call: Call, origin_id: str | None) -> None:
        if origin_id is None:
            raise ValueError("A Question prerequisite requires its bound creator")
        rule = self.binding.interceptor(f"{call.request.kind}_call", origin_id)
        if (
            question.call_id != call.request.call_id
            or question.origin_id != rule.id
            or question.origin_version != rule.version
            or question.hook != rule.hook
            or question.phase != "before"
            or "before" not in rule.phases
        ):
            raise ValueError("Question prerequisite belongs to another creator or Call")

    def _check_wait(self, wait: PrerequisitesRequired, call: Call) -> None:
        if not any(not self._complete(identity) for identity in wait.dependencies):
            raise ValueError("Waiting requires an incomplete prerequisite")
        for identity in wait.dependencies:
            dependency = self._facts[identity]
            if isinstance(dependency, CallRequest):
                if dependency.parent_request_id != call.request.fact_id:
                    raise ValueError("A parent may wait only on its direct children")
            elif isinstance(dependency, Question):
                self._check_question_owner(dependency, call, wait.origin_id)
            elif not self._complete(identity):
                raise ValueError("Unsupported incomplete prerequisite")

    def _check_answer(self, answer: Answer) -> None:
        question = self._facts.get(answer.question_id)
        if not isinstance(question, Question) or question not in self.required_questions:
            raise ValueError("Answer does not match an actively required Question")
        expected = question.answer(question.answer_kind, answer.value)
        for name in (
            "session_id",
            "call_id",
            "origin_id",
            "origin_version",
            "hook",
            "phase",
            "name",
            "data_version",
            "question_id",
            "causation_id",
            "correlation_id",
        ):
            if getattr(answer, name) != getattr(expected, name):
                raise ValueError(f"Answer changed its expected {name}")

    def _check_result(self, result: FinalResult, call: Call, *, abandoned: bool) -> None:
        parent = call.parent
        if parent is not None:
            if parent.finished:
                if not abandoned:
                    raise ValueError("Abandoned child failure must be caused by its failed parent")
            elif not self._required_child(call.request.fact_id):
                raise ValueError(
                    "Queued children cannot finish before their owning continuation waits"
                )
        if result.confirmation is not None:
            expected = self._confirmed_result(result.confirmation)
            if not json_equal(replace(expected, fact_id=result.fact_id), result):
                raise ValueError("Final result does not preserve its confirmation basis")

    def _required_child(self, identity: str) -> bool:
        def required(call: Call) -> bool:
            for dependency in call.dependencies:
                if dependency == identity:
                    return True
                fact = self._facts[dependency]
                if isinstance(fact, CallRequest) and required(self.calls[fact.call_id]):
                    return True
            return False

        return any(
            required(call)
            for call in self.calls.values()
            if call.parent is None and not call.finished
        )
