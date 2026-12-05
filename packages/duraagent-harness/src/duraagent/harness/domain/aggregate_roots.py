"""Session aggregate root and its atomic domain transitions."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import fields, replace

from ._validation import DEFAULT_SESSION_MODE, Json, json_equal, nonblank, revalidated
from .entities import ModelCall, ToolCall
from .events import (
    CallAttemptFailedEvent,
    CallEvent,
    CallReportTransformedEvent,
    CallRequestEvent,
    CallRetryScheduledEvent,
    CallStartedEvent,
    ContributedEvent,
    Event,
    ExternalInputEvent,
    FinalResultEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ResumeRequestedEvent,
    SessionBindingUpdatedEvent,
    SessionConfigUpdatedEvent,
    SessionCreatedEvent,
    SessionMetadataUpdatedEvent,
    ToolCallRequestEvent,
    ToolResultEvent,
    TurnCancelledEvent,
    TurnLimitReachedEvent,
    UserInputEvent,
)
from .value_objects import (
    CallOrigin,
    ModelResponse,
    ModelToolCall,
    SessionBinding,
    SessionChoices,
    ToolResponse,
)

_RECORDS = (
    SessionCreatedEvent,
    SessionMetadataUpdatedEvent,
    SessionConfigUpdatedEvent,
    SessionBindingUpdatedEvent,
    UserInputEvent,
    ResumeRequestedEvent,
    ExternalInputEvent,
    TurnLimitReachedEvent,
    TurnCancelledEvent,
    ModelCallRequestEvent,
    ToolCallRequestEvent,
    CallStartedEvent,
    ModelResultEvent,
    ToolResultEvent,
    ContributedEvent,
    CallReportTransformedEvent,
    CallAttemptFailedEvent,
    CallRetryScheduledEvent,
)


class Session:
    def __init__(self, history: Iterable[Event]):
        self._history: tuple[Event, ...] = ()
        self._events: dict[str, Event] = {}
        self._requests: dict[str, CallRequestEvent] = {}
        self._calls: dict[str, ModelCall | ToolCall] = {}
        self._config: SessionChoices | None = None
        self._binding: SessionBinding | None = None
        self._metadata: dict[str, Json] = {}
        for candidate in history:
            if type(candidate) not in _RECORDS:
                raise ValueError("Only declared accepted Events can enter Session history")
            self._apply(revalidated(candidate))
        if not self._history:
            raise ValueError("A Session requires its creation Event")
        for call in self.calls.values():
            recipient = call.recipient
            if not call.finished and recipient is not None and self.call(recipient[0]).finished:
                raise ValueError("Source failure must settle queued derived work in the same batch")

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
        if self._config is None:
            raise ValueError("Missing Session creation")
        return deepcopy(self._config)

    def config_at(self, event_id: str) -> SessionChoices:
        """Reconstruct the Session configuration active at the point of event_id."""
        if event_id not in self._events:
            raise ValueError(f"Unknown Event: {event_id}")
        current = deepcopy(self._creation.config)
        for item in self._history:
            if item.event_id == event_id:
                break
            if isinstance(item, SessionConfigUpdatedEvent):
                current = replace(
                    current,
                    model=deepcopy(item.model) if item.model is not None else current.model,
                    max_operations_per_run=(
                        item.max_operations_per_run
                        if item.max_operations_per_run is not None
                        else current.max_operations_per_run
                    ),
                )
        return current

    @property
    def binding(self) -> SessionBinding:
        if self._binding is None:
            raise ValueError("Missing Session creation")
        return deepcopy(self._binding)

    def binding_at(self, event_id: str) -> SessionBinding:
        """Reconstruct the Session binding active at the point of event_id."""
        if event_id not in self._events:
            raise ValueError(f"Unknown Event: {event_id}")
        current = deepcopy(self._creation.binding)
        for item in self._history:
            if item.event_id == event_id:
                break
            if isinstance(item, SessionBindingUpdatedEvent):
                current = deepcopy(item.binding)
        return current

    @property
    def metadata(self) -> dict[str, Json]:
        return deepcopy(self._metadata)

    @property
    def history(self) -> tuple[Event, ...]:
        return deepcopy(self._history)

    @property
    def version(self) -> int:
        return len(self._history)

    @property
    def quiescent(self) -> bool:
        return self.next_request() is None

    @property
    def calls(self) -> dict[str, ModelCall | ToolCall]:
        return dict(self._calls)

    def call(self, call_id: str) -> ModelCall | ToolCall:
        call = self._calls.get(call_id)
        if call is not None:
            return call
        raise ValueError(f"No accepted Call: {call_id}")

    def derived_calls(self, call_id: str) -> tuple[ModelCall | ToolCall, ...]:
        self.call(call_id)
        return tuple(
            self.call(request.call_id)
            for request in (call.request for call in self._calls.values())
            if request.origin is not None and request.origin.call_id == call_id
        )

    def call_recipient(self, call_id: str) -> tuple[str, str, str] | None:
        request = self._requests.get(call_id)
        if request is None:
            raise ValueError(f"No accepted Call: {call_id}")
        origin = request.origin
        if origin is None:
            return None
        if origin.status == "completed":
            return self.call_recipient(origin.call_id)
        return origin.call_id, origin.status, origin.point

    def received_calls(
        self, call_id: str, point: str | None = None
    ) -> tuple[ModelCall | ToolCall, ...]:
        status = self.call(call_id).status
        return tuple(
            self.call(identity)
            for identity in self._calls
            if (recipient := self.call_recipient(identity)) is not None
            and recipient[:2] == (call_id, status)
            and (point is None or recipient[2] == point)
        )

    def call_waiting(self, call_id: str) -> bool:
        if self.call(call_id).finished:
            return False
        return any(
            not call.finished or self._unaccepted_tool_calls(call)
            for call in self.received_calls(call_id)
        )

    def derive_call(
        self, call_id: str, request: CallRequestEvent, *, point: str, key: str
    ) -> CallRequestEvent:
        source = self.call(call_id)
        nonblank(key, "derivation key")
        nonblank(point, "processing point")
        if request.session_id != self.session_id or request.origin is not None:
            raise ValueError("Derived work must be an unbound proposal in this Session")
        origin = CallOrigin(call_id=call_id, status=source.status, point=point, key=key)
        for call in self.derived_calls(call_id):
            if call.request.origin == origin:
                ignored = {"event_id", "call_id", "origin", "causation_id", "correlation_id"}
                original = call.request
                if type(original) is not type(request) or any(
                    not json_equal(getattr(original, field.name), getattr(request, field.name))
                    for field in fields(request)
                    if field.name not in ignored
                ):
                    raise ValueError("Derivation position already contains different work")
                return original
        proposed = replace(request, origin=origin, correlation_id=source.request.correlation_id)
        self._check_origin(proposed)
        return proposed

    @property
    def contributed_events(self) -> list[ContributedEvent]:
        return [deepcopy(event) for event in self._history if isinstance(event, ContributedEvent)]

    @property
    def waiting_calls(self) -> tuple[ModelCall | ToolCall, ...]:
        return tuple(call for call in self.calls.values() if call.waiting)

    @property
    def active_call(self) -> ModelCall | ToolCall | None:
        unfinished = [call for call in self.calls.values() if not call.finished]
        return next((call for call in unfinished if not call.waiting), next(iter(unfinished), None))

    def _complete(self, identity: str) -> bool:
        event = self._events.get(identity)
        return (
            (event.call_id not in self._calls or self.call(event.call_id).finished)
            if isinstance(event, CallRequestEvent)
            else event is not None
        )

    def _unaccepted_tool_calls(self, call: ModelCall | ToolCall) -> tuple[ModelToolCall, ...]:
        if not isinstance(call, ModelCall):
            return ()
        result = call.result
        if result is None:
            return ()
        accepted = {
            request.origin.key
            for request in self._requests.values()
            if isinstance(request, ToolCallRequestEvent)
            and request.origin is not None
            and (request.origin.call_id, request.origin.status, request.origin.point)
            == (call.request.call_id, "completed", "result")
        }
        return tuple(tool for tool in result.tool_calls if tool.tool_call_id not in accepted)

    def next_request(self) -> CallRequestEvent | None:
        active = self.active_call
        if active is not None and not active.waiting:
            return active.request
        for call in self.calls.values():
            tool_calls = self._unaccepted_tool_calls(call)
            if tool_calls:
                tool = tool_calls[0]
                return call.derive(
                    ToolCallRequestEvent(
                        session_id=self.session_id,
                        name=tool.name,
                        arguments=tool.arguments,
                    ),
                    point="result",
                    key=tool.tool_call_id,
                )
        if active is not None:
            return active.request
        conversation_models = [
            call
            for call in self.calls.values()
            if isinstance(call, ModelCall) and call.recipient is None
        ]
        if conversation_models:
            result = conversation_models[-1].result
            if result is not None and result.tool_calls:
                return ModelCallRequestEvent(session_id=self.session_id)
        boundary = max(
            (
                index
                for index, event in enumerate(self._history)
                if (isinstance(event, ModelCallRequestEvent) and event.origin is None)
                or isinstance(event, TurnCancelledEvent)
            ),
            default=-1,
        )
        if any(
            isinstance(event, UserInputEvent | ExternalInputEvent)
            for event in self._history[boundary + 1 :]
        ):
            return ModelCallRequestEvent(session_id=self.session_id)
        return None

    def accept(self, *events: Event) -> Session:
        return Session.replay((*self._history, *events))

    def validate_report(self, report: ModelResponse | ToolResponse) -> None:
        call = self.call(report.call_id)
        if call.start is None:
            raise ValueError("Report requires a started Call")
        call._check_transition(report.final_result())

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
            if isinstance(event, SessionMetadataUpdatedEvent):
                if "mode" in event.metadata:
                    current_mode = self._metadata.get("mode", DEFAULT_SESSION_MODE)
                    if event.metadata["mode"] != current_mode:
                        raise ValueError(
                            f"Session mode is immutable after creation "
                            f"(cannot change from {current_mode!r} to {event.metadata['mode']!r})"
                        )
            elif isinstance(event, CallRequestEvent):
                self._check_request(event)
            elif isinstance(event, CallEvent):
                if event.call_id not in self._calls:
                    raise ValueError("Call record has no accepted request")
                call = self.calls[event.call_id]
                if isinstance(event, ContributedEvent):
                    if call.finished or event.hook != f"{call.request.kind}_call":
                        raise ValueError("Contribution has no open owning Call at its hook")
                elif isinstance(event, CallReportTransformedEvent):
                    if (
                        call.finished
                        or call.start is None
                        or event.hook != f"{call.request.kind}_call"
                    ):
                        raise ValueError(
                            "Report transformation requires an open started Call at its hook"
                        )
                    if call.waiting:
                        raise ValueError("Derived work has not completed")
                    rule = self.binding.interceptor(event.hook, event.origin_id)
                    if "after" not in rule.phases or rule.version != event.origin_version:
                        raise ValueError(
                            "Report transformation origin is not a bound after interceptor"
                        )
                    if isinstance(event.report, ModelResponse) != isinstance(call, ModelCall):
                        raise ValueError("Transformed report has the wrong Call family")
                    call._check_transition(event.report.final_result())
                else:
                    if call.waiting and not isinstance(
                        event, CallAttemptFailedEvent | CallRetryScheduledEvent
                    ):
                        if not isinstance(event, FinalResultEvent) or event.outcome != "failed":
                            raise ValueError("Derived work has not completed")
                        self._failure_calls(call.request.call_id)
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
            elif isinstance(event, SessionBindingUpdatedEvent) and (
                any(not call.finished for call in self._calls.values())
                or any(self._unaccepted_tool_calls(call) for call in self._calls.values())
            ):
                raise ValueError(
                    "Session binding update requires all active calls to be settled first"
                )
            elif isinstance(event, TurnCancelledEvent) and (
                any(not call.finished for call in self._calls.values())
                or any(self._unaccepted_tool_calls(call) for call in self._calls.values())
            ):
                raise ValueError("Turn cancellation requires all active calls to be settled first")
        self._events[event.event_id] = event
        if isinstance(event, SessionCreatedEvent):
            self._config = deepcopy(event.config)
            self._binding = deepcopy(event.binding)
            self._metadata = deepcopy(event.metadata)
        elif isinstance(event, SessionBindingUpdatedEvent):
            self._binding = deepcopy(event.binding)
        elif isinstance(event, SessionConfigUpdatedEvent):
            assert self._config is not None
            self._config = replace(
                self._config,
                model=deepcopy(event.model) if event.model is not None else self._config.model,
                max_operations_per_run=(
                    event.max_operations_per_run
                    if event.max_operations_per_run is not None
                    else self._config.max_operations_per_run
                ),
            )
        elif isinstance(event, SessionMetadataUpdatedEvent):
            for key, value in event.metadata.items():
                if value is None:
                    self._metadata.pop(key, None)
                else:
                    self._metadata[key] = deepcopy(value)
        elif isinstance(event, CallRequestEvent):
            self._requests[event.call_id] = event
            if isinstance(event, ModelCallRequestEvent):
                self._calls[event.call_id] = ModelCall(self, event)
            elif isinstance(event, ToolCallRequestEvent):
                self._calls[event.call_id] = ToolCall(self, event)
        elif isinstance(event, CallEvent):
            call = self.call(event.call_id)
            if isinstance(event, CallStartedEvent):
                self._calls[event.call_id] = replace(call, _start=event)
            elif (isinstance(event, ModelResultEvent) and isinstance(call, ModelCall)) or (
                isinstance(event, ToolResultEvent) and isinstance(call, ToolCall)
            ):
                self._calls[event.call_id] = replace(call, _result=event, _retry=None)
            elif isinstance(event, CallAttemptFailedEvent):
                self._calls[event.call_id] = replace(call, _attempt_failure=event, _retry=None)
            elif isinstance(event, CallRetryScheduledEvent):
                self._calls[event.call_id] = replace(call, _retry=event)
        elif isinstance(event, TurnCancelledEvent):
            self._calls.clear()
        self._history += (event,)
        if self.quiescent:
            self._calls.clear()

    def _failure_calls(self, call_id: str) -> list[ModelCall | ToolCall]:
        pending = [self.call(call_id)]
        if pending[0].finished:
            raise ValueError("A Final result cannot be replaced or reopened")
        for source in pending:
            for call in self.received_calls(source.request.call_id):
                if self._unaccepted_tool_calls(call):
                    raise ValueError("Source failure cannot discard unaccepted model tool calls")
                if not call.finished:
                    if call.start is not None:
                        raise ValueError("Source failure must wait for started derived work")
                    pending.append(call)
        return pending

    def failure_results(self, call_id: str, reason: str) -> tuple[FinalResultEvent, ...]:
        results: dict[str, FinalResultEvent] = {}
        for call in self._failure_calls(call_id):
            recipient = call.recipient
            cause = results.get(recipient[0]) if recipient is not None else None
            if isinstance(call, ModelCall):
                result = ModelResultEvent(
                    session_id=self.session_id,
                    call_id=call.request.call_id,
                    outcome="failed",
                    error=reason,
                    causation_id=cause.event_id if cause is not None else None,
                )
            else:
                result = ToolResultEvent(
                    session_id=self.session_id,
                    call_id=call.request.call_id,
                    outcome="failed",
                    result=reason,
                    causation_id=cause.event_id if cause is not None else None,
                )
            results[call.request.call_id] = result
        return tuple(results.values())

    def cancellation_events(self, reason: str = "Cancelled by user") -> tuple[Event, ...]:
        """Build the atomic event batch settling active work and recording turn cancellation."""
        nonblank(reason, "cancellation reason")
        events: list[Event] = []
        cancelled_call_ids: list[str] = []
        for call in self.calls.values():
            for tool in self._unaccepted_tool_calls(call):
                request = call.derive(
                    ToolCallRequestEvent(
                        session_id=self.session_id,
                        name=tool.name,
                        arguments=tool.arguments,
                    ),
                    point="result",
                    key=tool.tool_call_id,
                )
                events.append(request)
                events.append(
                    ToolResultEvent(
                        session_id=self.session_id,
                        call_id=request.call_id,
                        outcome="failed",
                        result=reason,
                        causation_id=request.event_id,
                    )
                )
                cancelled_call_ids.append(request.call_id)

        def _depth(call_id: str) -> int:
            depth = 0
            current: str | None = call_id
            while current is not None:
                recipient = self.call_recipient(current)
                if recipient is None:
                    break
                depth += 1
                current = recipient[0]
            return depth

        unfinished = [call for call in self._calls.values() if not call.finished]
        unfinished.sort(key=lambda item: _depth(item.request.call_id), reverse=True)
        for call in unfinished:
            if isinstance(call, ModelCall):
                events.append(
                    ModelResultEvent(
                        session_id=self.session_id,
                        call_id=call.request.call_id,
                        outcome="failed",
                        error=reason,
                    )
                )
            else:
                events.append(
                    ToolResultEvent(
                        session_id=self.session_id,
                        call_id=call.request.call_id,
                        outcome="failed",
                        result=reason,
                    )
                )
            cancelled_call_ids.append(call.request.call_id)

        events.append(
            TurnCancelledEvent(
                session_id=self.session_id,
                reason=reason,
                cancelled_call_ids=tuple(cancelled_call_ids),
            )
        )
        return tuple(events)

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
                self._unaccepted_tool_calls(call) for call in self.calls.values()
            ):
                raise ValueError("Model tool calls must finish before conversation continuation")
            if isinstance(request, ToolCallRequestEvent):
                raise ValueError("Tool work requires an accepted derivation source")

    def _check_origin(self, request: CallRequestEvent) -> None:
        origin = request.origin
        if origin is None or origin.call_id not in self._requests:
            raise ValueError("Unknown derivation source")
        source = self.call(origin.call_id)
        if request.session_id != self.session_id or origin.status != source.status:
            raise ValueError("Derivation source status or Session changed")
        if origin.status == "before":
            rule = self.binding.interceptor(f"{source.request.kind}_call", origin.point)
            if "before" not in rule.phases:
                raise ValueError("Derivation point is not bound before execution")
        elif origin.status == "executing":
            hook = f"{source.request.kind}_call"
            if origin.point not in self.binding.execution_points(
                hook
            ) and origin.point not in self.binding.after_points(hook):
                raise ValueError("Unknown execution processing point")
        else:
            if origin.point != "result" or not isinstance(request, ToolCallRequestEvent):
                raise ValueError("Completed result derivation requires its model tool call")
            result = source.result if isinstance(source, ModelCall) else None
            tool = (
                next((item for item in result.tool_calls if item.tool_call_id == origin.key), None)
                if result is not None
                else None
            )
            if (
                tool is None
                or tool.name != request.name
                or not json_equal(tool.arguments, request.arguments)
            ):
                raise ValueError("Tool request changed its model tool call")
