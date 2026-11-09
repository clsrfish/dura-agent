"""Session aggregate root and its atomic domain transitions."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy

from ._validation import Json, json_equal, revalidated
from .entities import Call
from .events import (
    CallEvent,
    CallRequestEvent,
    CallStartedEvent,
    ContributedEvent,
    Event,
    ExternalInputEvent,
    FinalResultEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ResumeRequestedEvent,
    SessionCreatedEvent,
    ToolAssignmentEvent,
    ToolCallRequestEvent,
    ToolResultEvent,
    TurnLimitReachedEvent,
    UserInputEvent,
)
from .value_objects import SessionBinding, SessionChoices, ToolProposal, ToolReceipt

_RECORDS = (
    SessionCreatedEvent,
    UserInputEvent,
    ResumeRequestedEvent,
    ExternalInputEvent,
    TurnLimitReachedEvent,
    ModelCallRequestEvent,
    ToolCallRequestEvent,
    CallStartedEvent,
    ToolAssignmentEvent,
    ModelResultEvent,
    ToolResultEvent,
    ContributedEvent,
)


class Session:
    def __init__(self, history: Iterable[Event]):
        self._history: tuple[Event, ...] = ()
        self._events: dict[str, Event] = {}
        self._requests: dict[str, CallRequestEvent] = {}
        for candidate in history:
            if type(candidate) not in _RECORDS:
                raise ValueError("Only declared accepted Events can enter Session history")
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
    def waiting_calls(self) -> tuple[Call, ...]:
        return tuple(call for call in self.calls.values() if call.waiting)

    @property
    def active_call(self) -> Call | None:
        unfinished = [call for call in self.calls.values() if not call.finished]
        return next((call for call in unfinished if not call.waiting), next(iter(unfinished), None))

    @property
    def model_pending(self) -> bool:
        return isinstance(self.next_request(), ModelCallRequestEvent)

    def _complete(self, identity: str) -> bool:
        event = self._events.get(identity)
        return (
            Call._owned(self, event.call_id).finished
            if isinstance(event, CallRequestEvent)
            else event is not None
        )

    def _unaccepted_proposals(self, call: Call) -> tuple[ToolProposal, ...]:
        result = call.model_result
        if result is None:
            return ()
        accepted = {
            request.proposal_id
            for request in self._requests.values()
            if isinstance(request, ToolCallRequestEvent)
            and request.model_call_id == call.request.call_id
        }
        return tuple(
            proposal for proposal in result.tool_calls if proposal.proposal_id not in accepted
        )

    def tool_proposals(self) -> tuple[ToolProposal, ...]:
        return next(
            (
                call.model_result.tool_calls
                for call in reversed(tuple(self.calls.values()))
                if call.model_result is not None and call.recipient is None
            ),
            (),
        )

    def next_request(self) -> CallRequestEvent | None:
        active = self.active_call
        if active is not None and not active.waiting:
            return active.request
        for call in self.calls.values():
            proposals = self._unaccepted_proposals(call)
            if proposals:
                proposal = proposals[0]
                return call.derive(
                    ToolCallRequestEvent(
                        session_id=self.session_id,
                        model_call_id=call.request.call_id,
                        proposal_id=proposal.proposal_id,
                        name=proposal.name,
                        arguments=proposal.arguments,
                    ),
                    point="result",
                    key=proposal.proposal_id,
                )
        if active is not None:
            return active.request
        conversation_models = [
            call
            for call in self.calls.values()
            if isinstance(call.request, ModelCallRequestEvent) and call.recipient is None
        ]
        if conversation_models:
            result = conversation_models[-1].model_result
            if result is not None and result.tool_calls:
                return ModelCallRequestEvent(session_id=self.session_id)
        boundary = max(
            (
                index
                for index, event in enumerate(self._history)
                if isinstance(event, ModelCallRequestEvent) and event.origin is None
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

    def _apply(self, event: Event) -> None:
        if not self._history:
            if not isinstance(event, SessionCreatedEvent) or event.dependencies:
                raise ValueError("A Session must start with its creation Event")
        else:
            if isinstance(event, SessionCreatedEvent):
                raise ValueError("Session choices cannot be replaced")
            if event.session_id != self.session_id or event.event_id in self._events:
                raise ValueError("Foreign Session or duplicate Event identity")
            if any(not self._complete(identity) for identity in event.dependencies):
                raise ValueError("Causal prerequisites must already be complete")
            if isinstance(event, CallRequestEvent):
                self._check_request(event)
            elif isinstance(event, CallEvent):
                if event.call_id not in self._requests:
                    raise ValueError("Call record has no accepted request")
                call = self.calls[event.call_id]
                if isinstance(event, ContributedEvent):
                    if call.finished or event.hook != f"{call.request.kind}_call":
                        raise ValueError("Contribution has no open owning Call at its hook")
                else:
                    abandoned = False
                    recipient = call.recipient
                    if recipient is not None:
                        source = self.calls[recipient[0]]
                        if source.finished:
                            abandoned = (
                                source.outcome == "failed"
                                and source.result is not None
                                and event.causation_id == source.result.event_id
                                and isinstance(event, FinalResultEvent)
                            )
                            if not abandoned:
                                raise ValueError("Undelivered work requires its source failure")
                    call._check_transition(event, abandoned=abandoned)
            elif isinstance(event, TurnLimitReachedEvent) and any(
                isinstance(prior, TurnLimitReachedEvent) and prior.turn_id == event.turn_id
                for prior in self._history
            ):
                raise ValueError("The exhausted turn already has its notification")
        self._events[event.event_id] = event
        if isinstance(event, CallRequestEvent):
            self._requests[event.call_id] = event
        self._history += (event,)

    def _check_request(self, request: CallRequestEvent) -> None:
        if request.call_id in self._requests:
            raise ValueError("Call identity is already accepted")
        if request.origin is not None:
            self._check_origin(request)
            if any(existing.origin == request.origin for existing in self._requests.values()):
                raise ValueError("Derivation position is already accepted")
        else:
            if any(not call.finished for call in self.calls.values()):
                raise ValueError("Only one conversation Call may be unfinished")
            if isinstance(request, ModelCallRequestEvent) and any(
                self._unaccepted_proposals(call) for call in self.calls.values()
            ):
                raise ValueError("Tool proposals must finish before conversation continuation")
            if isinstance(request, ToolCallRequestEvent):
                raise ValueError("Tool work requires an accepted derivation source")

    def _check_origin(self, request: CallRequestEvent) -> None:
        origin = request.origin
        if origin is None or origin.call_id not in self._requests:
            raise ValueError("Unknown derivation source")
        source = self.calls[origin.call_id]
        if request.session_id != self.session_id or origin.status != source.status:
            raise ValueError("Derivation source status or Session changed")
        if origin.status == "before":
            rule = self.binding.interceptor(f"{source.request.kind}_call", origin.point)
            if "before" not in rule.phases:
                raise ValueError("Derivation point is not bound before execution")
        elif origin.status == "executing":
            points = {
                f"{extension.id}:{point}"
                for extension in self.binding.extensions
                for point in extension.points
                if point.startswith(f"{source.request.kind}_call:")
            }
            if origin.point != "execution" and origin.point not in points:
                raise ValueError("Unknown execution processing point")
        else:
            if origin.point != "result" or not isinstance(request, ToolCallRequestEvent):
                raise ValueError("Completed result derivation requires its Tool proposal")
            result = source.model_result
            proposal = (
                next((item for item in result.tool_calls if item.proposal_id == origin.key), None)
                if result is not None
                else None
            )
            if (
                proposal is None
                or request.model_call_id != origin.call_id
                or request.proposal_id != origin.key
                or proposal.name != request.name
                or not json_equal(proposal.arguments, request.arguments)
            ):
                raise ValueError("Tool request changed its model proposal")
