"""Session aggregate root and its atomic domain transitions."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import replace

from ._validation import Json, json_equal, revalidated
from .entities import Call
from .events import (
    AnswerEvent,
    CallEvent,
    CallRequestEvent,
    ContributedEvent,
    Event,
    FinalResultEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    OutcomeUnresolvedEvent,
    PrerequisitesRequiredEvent,
    QuestionEvent,
    SessionCreatedEvent,
    ToolAssignmentEvent,
    ToolCallRequestEvent,
    ToolResultEvent,
    UserInputEvent,
    new_id,
)
from .value_objects import (
    OutcomeConfirmation,
    SessionBinding,
    SessionChoices,
    ToolProposal,
    ToolReceipt,
)

_RECORDS = (
    SessionCreatedEvent,
    UserInputEvent,
    ModelCallRequestEvent,
    ToolCallRequestEvent,
    ToolAssignmentEvent,
    ModelResultEvent,
    ToolResultEvent,
    ContributedEvent,
    QuestionEvent,
    AnswerEvent,
    PrerequisitesRequiredEvent,
    OutcomeUnresolvedEvent,
)


class Session:
    def __init__(self, history: Iterable[Event]):
        self._history: tuple[Event, ...] = ()
        self._events: dict[str, Event] = {}
        self._requests: dict[str, CallRequestEvent] = {}
        for candidate in history:
            if type(candidate) not in _RECORDS:
                raise ValueError("Only declared Event records can enter Session history")
            self._apply(revalidated(candidate))
        if not self._history:
            raise ValueError("A Session requires its creation Event")

    @classmethod
    def replay(cls, history: Iterable[Event]) -> Session:
        return cls(history)

    @property
    def _creation(self) -> SessionCreatedEvent:
        creation = self._history[0]
        if not isinstance(creation, SessionCreatedEvent):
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
    def history(self) -> tuple[Event, ...]:
        return deepcopy(self._history)

    @property
    def calls(self) -> dict[str, Call]:
        return {identity: Call._owned(self, identity) for identity in self._requests}

    @property
    def contributed_events(self) -> list[ContributedEvent]:
        return [deepcopy(event) for event in self._history if isinstance(event, ContributedEvent)]

    @property
    def open_questions(self) -> tuple[QuestionEvent, ...]:
        return tuple(
            deepcopy(event)
            for event in self._history
            if isinstance(event, QuestionEvent)
            and not self._complete(event.event_id)
            and not self.calls[event.call_id].finished
        )

    @property
    def required_questions(self) -> tuple[QuestionEvent, ...]:
        required = {identity for call in self.calls.values() for identity in call.dependencies}
        return tuple(question for question in self.open_questions if question.event_id in required)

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
        return isinstance(self.next_request(), ModelCallRequestEvent)

    def _ready(self, call: Call) -> list[Call]:
        if call.finished or call.blocked:
            return []
        if not call.dependencies:
            return [call]
        ready = []
        for identity in call.dependencies:
            prerequisite = self._events[identity]
            if isinstance(prerequisite, CallRequestEvent):
                ready.extend(self._ready(Call._owned(self, prerequisite.call_id)))
        return ready

    def _complete(self, identity: str) -> bool:
        event = self._events.get(identity)
        if event is None:
            return False
        if isinstance(event, CallRequestEvent):
            return Call._owned(self, event.call_id).finished
        if isinstance(event, QuestionEvent):
            return any(
                isinstance(answer, AnswerEvent) and answer.question_id == identity
                for answer in self._history
            )
        return True

    def tool_proposals(self) -> tuple[ToolProposal, ...]:
        for event in reversed(self._history):
            if (
                isinstance(event, ModelResultEvent)
                and self._requests[event.call_id].parent_request_id is None
            ):
                return deepcopy(event.tool_calls)
        return ()

    def next_request(self) -> CallRequestEvent | None:
        active = self.active_call
        if active is not None:
            return active.request
        last_model = next(
            (
                event
                for event in reversed(self._history)
                if isinstance(event, ModelResultEvent)
                and self._requests[event.call_id].parent_request_id is None
            ),
            None,
        )
        if last_model is not None:
            for proposal in last_model.tool_calls:
                if not any(
                    isinstance(request, ToolCallRequestEvent)
                    and (request.model_call_id, request.proposal_id)
                    == (last_model.call_id, proposal.proposal_id)
                    for request in self._requests.values()
                ):
                    return ToolCallRequestEvent(
                        session_id=self.session_id,
                        model_call_id=last_model.call_id,
                        proposal_id=proposal.proposal_id,
                        name=proposal.name,
                        arguments=proposal.arguments,
                        correlation_id=last_model.correlation_id,
                    )
            if last_model.tool_calls:
                return ModelCallRequestEvent(session_id=self.session_id)
        boundary = max(
            (
                index
                for index, event in enumerate(self._history)
                if isinstance(event, ModelCallRequestEvent) and event.parent_request_id is None
            ),
            default=-1,
        )
        if any(isinstance(event, UserInputEvent) for event in self._history[boundary + 1 :]):
            return ModelCallRequestEvent(session_id=self.session_id)
        return None

    def accept(self, *events: Event) -> Session:
        return Session.replay((*self._history, *events))

    def accept_receipt(self, receipt: ToolReceipt) -> Session:
        receipt = revalidated(receipt)
        if not isinstance(receipt, ToolReceipt) or receipt.session_id != self.session_id:
            raise ValueError("Receipt belongs to another Session")
        request = self._requests.get(receipt.call_id)
        if not isinstance(request, ToolCallRequestEvent):
            raise ValueError("Receipt does not identify a Tool Call")
        return self.accept(
            ToolResultEvent(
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

    def _confirmed_result(
        self, confirmation: OutcomeConfirmation
    ) -> ModelResultEvent | ToolResultEvent:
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
                if isinstance(evidence, ToolResultEvent)
                else evidence.content
                if evidence.outcome == "succeeded"
                else evidence.error
            )
            if evidence.outcome != confirmation.outcome or not json_equal(
                known, confirmation.result
            ):
                raise ValueError("Confirmation contradicts definitive known evidence")
            return replace(evidence, event_id=new_id(), confirmation=confirmation)
        request = call.request
        if isinstance(request, ModelCallRequestEvent):
            if not isinstance(confirmation.result, str):
                raise ValueError("A model confirmation requires text")
            return ModelResultEvent(
                session_id=self.session_id,
                call_id=request.call_id,
                outcome=confirmation.outcome,
                content=confirmation.result if confirmation.outcome == "succeeded" else None,
                error=confirmation.result if confirmation.outcome == "failed" else None,
                confirmation=confirmation,
            )
        if not isinstance(request, ToolCallRequestEvent):
            raise ValueError("Unknown Call family")
        return ToolResultEvent(
            session_id=self.session_id,
            call_id=request.call_id,
            model_call_id=request.model_call_id,
            proposal_id=request.proposal_id,
            assignment_id=call.assignment.event_id if call.assignment is not None else None,
            outcome=confirmation.outcome,
            result=confirmation.result,
            confirmation=confirmation,
        )

    def _apply(self, event: Event) -> None:
        if not self._history:
            if not isinstance(event, SessionCreatedEvent) or event.dependencies:
                raise ValueError("A Session must start with its creation Event")
        else:
            if isinstance(event, SessionCreatedEvent):
                raise ValueError("Session choices cannot be replaced")
            if event.session_id != self.session_id or event.event_id in self._events:
                raise ValueError("Foreign Session or duplicate Event identity")
            self._check_dependencies(event)
            if isinstance(event, CallRequestEvent):
                self._check_request(event)
            elif isinstance(event, AnswerEvent):
                self._check_answer(event)
            elif isinstance(event, CallEvent):
                if event.call_id not in self._requests:
                    raise ValueError("Call record has no accepted request")
                call = self.calls[event.call_id]
                if isinstance(event, ContributedEvent):
                    if call.finished or event.hook != f"{call.request.kind}_call":
                        raise ValueError("Contribution has no open owning Call at its hook")
                else:
                    abandoned = self._abandoned(event)
                    call._check_transition(event, abandoned=abandoned)
                    if (
                        isinstance(event, ToolAssignmentEvent)
                        and call.parent is not None
                        and not self._required_child(call.request.event_id)
                    ):
                        raise ValueError(
                            "Queued child work cannot be assigned before its parent waits"
                        )
                    if isinstance(event, PrerequisitesRequiredEvent):
                        self._check_wait(event, call)
                    if isinstance(event, FinalResultEvent):
                        self._check_result(event, call, abandoned=abandoned)
        self._events[event.event_id] = event
        if isinstance(event, CallRequestEvent):
            self._requests[event.call_id] = event
        self._history += (event,)

    def _abandoned(self, event: Event) -> bool:
        if not isinstance(event, FinalResultEvent) or event.call_id not in self._requests:
            return False
        parent = self.calls[event.call_id].parent
        return (
            parent is not None
            and parent.outcome == "failed"
            and parent.result is not None
            and event.causation_id == parent.result.event_id
        )

    def _check_dependencies(self, event: Event) -> None:
        for identity in event.dependencies:
            if identity not in self._events:
                raise ValueError("Prerequisites must already be known in this Session")
            if not self._complete(identity) and not isinstance(
                event, CallRequestEvent | PrerequisitesRequiredEvent
            ):
                raise ValueError("Ordinary Events require completed prerequisites")

    def _check_request(self, request: CallRequestEvent) -> None:
        if request.call_id in self._requests:
            raise ValueError("Call identity is already accepted")
        if request.parent_request_id is None:
            if any(call.parent is None and not call.finished for call in self.calls.values()):
                raise ValueError("Only one root Call may be unfinished")
            if any(not self._complete(identity) for identity in request.dependencies):
                raise ValueError("Only child requests may introduce unfinished prerequisites")
            if isinstance(request, ModelCallRequestEvent) and isinstance(
                self.next_request(), ToolCallRequestEvent
            ):
                raise ValueError("Tool proposals must finish before the next root model Call")
            if isinstance(request, ToolCallRequestEvent):
                self._check_proposal(request)
            return
        parent_request = self._events.get(request.parent_request_id)
        if not isinstance(parent_request, CallRequestEvent):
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
            dependency = self._events[identity]
            if identity == parent_request.event_id:
                raise ValueError("A child cannot depend on its parent")
            if not self._complete(identity):
                if isinstance(dependency, CallRequestEvent):
                    if dependency.parent_request_id != parent_request.event_id:
                        raise ValueError("A child may depend only on earlier siblings")
                elif isinstance(dependency, QuestionEvent):
                    self._check_question_owner(dependency, parent, request.origin_id)
                else:
                    raise ValueError("Unsupported incomplete prerequisite")

    def _check_proposal(self, request: ToolCallRequestEvent) -> None:
        origin = self._requests.get(request.model_call_id or "")
        if not isinstance(origin, ModelCallRequestEvent) or origin.parent_request_id is not None:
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
            isinstance(existing, ToolCallRequestEvent)
            and (existing.model_call_id, existing.proposal_id)
            == (request.model_call_id, request.proposal_id)
            for existing in self._requests.values()
        ):
            raise ValueError("A proposal cannot establish a second Call")

    def _check_question_owner(
        self, question: QuestionEvent, call: Call, origin_id: str | None
    ) -> None:
        if origin_id is None:
            raise ValueError("A QuestionEvent prerequisite requires its bound creator")
        rule = self.binding.interceptor(f"{call.request.kind}_call", origin_id)
        if (
            question.call_id != call.request.call_id
            or question.origin_id != rule.id
            or question.origin_version != rule.version
            or question.hook != rule.hook
            or question.phase != "before"
            or "before" not in rule.phases
        ):
            raise ValueError("QuestionEvent prerequisite belongs to another creator or Call")

    def _check_wait(self, wait: PrerequisitesRequiredEvent, call: Call) -> None:
        if not any(not self._complete(identity) for identity in wait.dependencies):
            raise ValueError("Waiting requires an incomplete prerequisite")
        for identity in wait.dependencies:
            dependency = self._events[identity]
            if isinstance(dependency, CallRequestEvent):
                if dependency.parent_request_id != call.request.event_id:
                    raise ValueError("A parent may wait only on its direct children")
            elif isinstance(dependency, QuestionEvent):
                self._check_question_owner(dependency, call, wait.origin_id)
            elif not self._complete(identity):
                raise ValueError("Unsupported incomplete prerequisite")

    def _check_answer(self, answer: AnswerEvent) -> None:
        question = self._events.get(answer.question_id)
        if not isinstance(question, QuestionEvent) or question not in self.required_questions:
            raise ValueError("AnswerEvent does not match an actively required QuestionEvent")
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
                raise ValueError(f"AnswerEvent changed its expected {name}")

    def _check_result(self, result: FinalResultEvent, call: Call, *, abandoned: bool) -> None:
        parent = call.parent
        if parent is not None:
            if parent.finished:
                if not abandoned:
                    raise ValueError("Abandoned child failure must be caused by its failed parent")
            elif not self._required_child(call.request.event_id):
                raise ValueError(
                    "Queued children cannot finish before their owning continuation waits"
                )
        if result.confirmation is not None:
            expected = self._confirmed_result(result.confirmation)
            if not json_equal(replace(expected, event_id=result.event_id), result):
                raise ValueError("Final result does not preserve its confirmation basis")

    def _required_child(self, identity: str) -> bool:
        def required(call: Call) -> bool:
            for dependency in call.dependencies:
                if dependency == identity:
                    return True
                event = self._events[dependency]
                if isinstance(event, CallRequestEvent) and required(self.calls[event.call_id]):
                    return True
            return False

        return any(
            required(call)
            for call in self.calls.values()
            if call.parent is None and not call.finished
        )
