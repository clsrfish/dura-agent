from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import timedelta
from itertools import permutations, product

import pytest

from duraagent.harness.codec import decode_event, encode_event
from duraagent.harness.domain import (
    CallOrigin,
    CallStartedEvent,
    ContributedEvent,
    Event,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelToolCall,
    Session,
    SessionChoices,
    SessionCreatedEvent,
    ToolCallRequestEvent,
    ToolResponse,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.extensions.api import InterceptorBinding, SessionBinding, ToolDefinition
from duraagent.harness.runtime import ToolResultSpec, prepare_model_input


@dataclass(frozen=True)
class ExpectedCall:
    request: ModelCallRequestEvent | ToolCallRequestEvent
    status: str = "before"
    waiting: bool = False
    recipient: tuple[str, str, str] | None = None
    start: CallStartedEvent | None = None
    result: ModelResultEvent | ToolResultEvent | None = None


class Sequence:
    def __init__(self, session: Session, calls: dict[str, ExpectedCall]):
        self.session = session
        self.history = session.history
        self.calls = calls
        self.pending: ToolCallRequestEvent | None = None
        self.check(session)

    def check(self, session: Session) -> None:
        assert session.history == self.history
        assert set(session.calls) == set(self.calls)
        assert {call.request.call_id for call in session.waiting_calls} == {
            name for name, expected in self.calls.items() if expected.waiting
        }
        for name, expected in self.calls.items():
            call = session.calls[name]
            assert call.request == expected.request
            assert call.status == expected.status
            assert call.waiting == expected.waiting
            assert call.recipient == expected.recipient
            assert call.start == expected.start
            assert call.result == expected.result
            assert call.finished == (expected.status == "completed")
            assert {child.request.call_id for child in call.derived} == {
                child
                for child, value in self.calls.items()
                if value.request.origin is not None and value.request.origin.call_id == name
            }
            for point in ("policy", "execution", "unrelated"):
                assert {child.request.call_id for child in call.received(point)} == {
                    child
                    for child, value in self.calls.items()
                    if value.recipient == (name, expected.status, point)
                }

        ready = {
            name
            for name, expected in self.calls.items()
            if expected.status != "completed" and not expected.waiting
        }
        request = session.next_request()
        if ready:
            assert request is not None and request.call_id in ready
            assert request == self.calls[request.call_id].request
            assert session.active_call is not None
            assert session.active_call.request.call_id in ready
        elif self.pending is not None:
            assert isinstance(request, ToolCallRequestEvent)
            assert (
                replace(request, event_id=self.pending.event_id, call_id=self.pending.call_id)
                == self.pending
            )
        else:
            assert all(value.status == "completed" for value in self.calls.values())
            assert request is None and session.active_call is None

    def accept(
        self,
        event: Event,
        updates: dict[str, ExpectedCall],
        *,
        pending: ToolCallRequestEvent | None = None,
        quiescent: bool = False,
    ) -> None:
        if isinstance(event, ModelCallRequestEvent | ToolCallRequestEvent):
            origin = event.origin
            if origin is not None:
                derived = self.session.calls[origin.call_id].derive(
                    replace(event, origin=None), point=origin.point, key=origin.key
                )
                assert derived == event
        previous = self.session
        advanced = previous.accept(event)
        self.check(previous)
        self.history = (*self.history, event)
        self.calls = {} if quiescent else self.calls | updates
        self.pending = pending
        assert advanced.quiescent == quiescent
        self.check(advanced)
        restored = Session.replay(decode_event(encode_event(item)) for item in self.history)
        self.check(restored)
        self.session = restored
        self.reenter()

    def reenter(self) -> None:
        for expected in self.calls.values():
            request = expected.request
            origin = request.origin
            if origin is None or self.calls[origin.call_id].status != origin.status:
                continue
            source = self.session.calls[origin.call_id]
            proposal = replace(
                request,
                event_id=f"retry-{request.event_id}",
                call_id=f"retry-{request.call_id}",
                origin=None,
            )
            assert source.derive(proposal, point=origin.point, key=origin.key) == request
            changed = (
                replace(proposal, prompt="Changed work")
                if isinstance(proposal, ModelCallRequestEvent)
                else replace(proposal, arguments={"key": "changed"})
            )
            with pytest.raises(ValueError):
                source.derive(changed, point=origin.point, key=origin.key)
        self.check(self.session)

    def reject(self, event: Event) -> None:
        valid = UserInputEvent(
            session_id="session", event_id="rejected-batch-prefix", content="Not committed"
        )
        for batch in ((event,), (valid, event)):
            with pytest.raises(ValueError):
                self.session.accept(*batch)
            with pytest.raises(ValueError):
                Session.replay((*self.history, *batch))
            self.check(self.session)


@pytest.fixture
def branching_sequence(make_session):
    def create(root_point, local_point):
        root_status = "before" if root_point == "policy" else "executing"
        local_status = "before" if local_point == "policy" else "executing"
        root_recipient = ("root", root_status, root_point)
        local_recipient = ("local", local_status, local_point)
        message = UserInputEvent(session_id="session", event_id="input", content="Work")
        root = ModelCallRequestEvent(session_id="session", event_id="request-root", call_id="root")
        binding = SessionBinding(
            interceptors=(
                InterceptorBinding(hook="model_call", id="policy", version="1", phases=("before",)),
            )
        )
        sequence = Sequence(
            make_session(message, root, binding=binding), {"root": ExpectedCall(root)}
        )
        if root_point == "execution":
            start = CallStartedEvent(
                session_id="session",
                call_id="root",
            )
            sequence.accept(
                start,
                {
                    "root": replace(
                        sequence.calls["root"],
                        status="executing",
                        start=start,
                    )
                },
            )
        for name, source, status, point, recipient in (
            ("local", "root", root_status, root_point, root_recipient),
            ("peer", "root", root_status, root_point, root_recipient),
            ("probe", "local", local_status, local_point, local_recipient),
        ):
            request = ModelCallRequestEvent(
                session_id="session",
                event_id=f"request-{name}",
                call_id=name,
                prompt=f"Inspect {name}",
                origin=CallOrigin(
                    call_id=source,
                    status=status,
                    point=point,
                    key="peer" if name == "peer" else "work",
                ),
            )
            sequence.accept(
                request,
                {
                    name: ExpectedCall(request, recipient=recipient),
                    source: replace(sequence.calls[source], waiting=True),
                },
            )
            if name == "local" and local_point == "execution":
                start = CallStartedEvent(
                    session_id="session",
                    call_id=name,
                )
                sequence.accept(
                    start,
                    {
                        "local": replace(
                            sequence.calls[name],
                            status="executing",
                            start=start,
                        )
                    },
                )
        return sequence, message

    return create


def start(request):
    if isinstance(request, ModelCallRequestEvent):
        return CallStartedEvent(session_id=request.session_id, call_id=request.call_id)
    return CallStartedEvent(
        session_id=request.session_id,
        call_id=request.call_id,
        result_spec=ToolResultSpec(),
    )


def result(request, *, outcome="failed", cause=None, delivery=None, at=None):
    if isinstance(request, ModelCallRequestEvent):
        return ModelResultEvent(
            session_id=request.session_id,
            call_id=request.call_id,
            outcome=outcome,
            causation_id=cause,
            content="done" if outcome == "succeeded" else None,
            error="failed" if outcome == "failed" else None,
        )
    return ToolResultEvent(
        session_id=request.session_id,
        call_id=request.call_id,
        outcome=outcome,
        causation_id=cause,
        result="done" if outcome == "succeeded" else "failed",
        received_at=at,
    )


@pytest.fixture
def source_session(make_session, finish_model):
    def create(kind, point):
        binding = SessionBinding(
            interceptors=tuple(
                InterceptorBinding(
                    hook=f"{family}_call", id="policy", version="1", phases=("before",)
                )
                for family in ("model", "tool")
            )
        )
        source = ModelCallRequestEvent(session_id="session")
        session = make_session(source, binding=binding)
        if kind == "tool":
            session = session.accept(
                start(source),
                finish_model(
                    source,
                    tool_calls=(ModelToolCall(tool_call_id="read", name="read", arguments={}),),
                ),
            )
            source = session.next_request()
            session = session.accept(source)
        if point == "execution":
            session = session.accept(start(source))
        return session, source

    return create


@pytest.mark.contract
@pytest.mark.requirement("DEP-001", "DEP-002", "CAL-002")
@pytest.mark.terms("Derivation")
@pytest.mark.diagram(
    "harness/domain/model.class:derivation",
    "harness/domain/derivation.sequence:proposal",
)
@pytest.mark.parametrize("kind", ["model", "tool"])
def test_derivation_attaches_source_without_changing_requested_work(policy_session, kind):
    """Given either work kind, when derived at a bound point, then preserve its fixed request."""
    session, source = policy_session
    proposal = (
        ModelCallRequestEvent(session_id="session", prompt="Check")
        if kind == "model"
        else ToolCallRequestEvent(session_id="session", name="inspect", arguments={"path": "a"})
    )
    request = session.calls[source.call_id].derive(proposal, point="policy", key="check")
    assert request.event_id == proposal.event_id and request.call_id == proposal.call_id
    assert request.origin.call_id == source.call_id
    assert request.origin.status == "before"
    assert request.origin.point == "policy" and request.origin.key == "check"
    assert proposal.origin is None
    if kind == "model":
        assert request.prompt == proposal.prompt
    else:
        assert request.name == proposal.name and request.arguments == proposal.arguments


@pytest.mark.contract
@pytest.mark.requirement("DEP-001", "DEP-004")
@pytest.mark.parametrize("fault", ["unknown", "foreign", "unknown-point"])
def test_invalid_derivation_cannot_enter_history(policy_session, fault):
    """Given an invalid source or position, when accepting a request, then reject it."""
    from duraagent.harness.domain import CallOrigin

    session, source = policy_session
    with pytest.raises(ValueError):
        request = ModelCallRequestEvent(
            session_id="other" if fault == "foreign" else "session",
            call_id="derived",
            prompt="Check",
            origin=CallOrigin(
                call_id="missing" if fault == "unknown" else source.call_id,
                status="before",
                point="unbound" if fault == "unknown-point" else "policy",
                key="check",
            ),
        )
        session.accept(request)
    assert len(session.calls) == 1


@pytest.mark.contract
@pytest.mark.requirement("DEP-002", "CAL-002", "SES-004")
@pytest.mark.diagram("harness/domain/derivation.sequence:reuse")
@pytest.mark.parametrize("completed", [False, True])
def test_same_position_reuses_same_work_and_rejects_changed_input(
    policy_session, start_model, finish_model, completed
):
    """Given a recorded position, when re-entered, then reuse identity and reject different work."""
    session, source = policy_session
    first = session.calls[source.call_id].derive(
        ModelCallRequestEvent(session_id="session", prompt="Check"), point="policy", key="check"
    )
    session = session.accept(first)
    if completed:
        session = session.accept(start_model(first), finish_model(first))
    session = Session.replay(session.history)
    repeated = session.calls[source.call_id].derive(
        ModelCallRequestEvent(session_id="session", prompt="Check"), point="policy", key="check"
    )
    assert repeated == first
    assert len(session.calls) == 2
    with pytest.raises(ValueError):
        session.calls[source.call_id].derive(
            ModelCallRequestEvent(session_id="session", prompt="Different"),
            point="policy",
            key="check",
        )


@pytest.mark.contract
@pytest.mark.requirement("DEP-002")
def test_local_keys_are_scoped_by_processing_point(make_session):
    """Given two bound points, when both use the same local key, then keep distinct requests."""
    source = ModelCallRequestEvent(session_id="session")
    binding = SessionBinding(
        interceptors=tuple(
            InterceptorBinding(hook="model_call", id=name, version="1", phases=("before",))
            for name in ("first", "second")
        )
    )
    session = make_session(source, binding=binding)
    requests = tuple(
        session.calls[source.call_id].derive(
            ModelCallRequestEvent(session_id="session", prompt="Check"),
            point=point,
            key="check",
        )
        for point in ("first", "second")
    )
    session = session.accept(*requests)
    assert len({call.request.origin.point for call in session.calls[source.call_id].derived}) == 2


@pytest.mark.contract
@pytest.mark.requirement("DEP-003", "CAL-005", "SES-004")
@pytest.mark.terms("Waiting for derived calls", "Final result", "Call status")
@pytest.mark.diagram(
    "harness/domain/model.class:blocking",
    "harness/domain/call.state:blocking",
    "harness/execution/call-execution.activity:blocking",
    "harness/domain/session-progress.activity:select",
    "harness/domain/session-progress.activity:blocked",
)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("outcome", ["succeeded", "failed"])
def test_requests_alone_block_source_until_all_results_exist(
    policy_session, start_model, finish_model, reverse, outcome
):
    """Given two derived requests and no wait Event, when results arrive, then derive blocking."""
    session, source = policy_session
    requests = tuple(
        session.calls[source.call_id].derive(
            ModelCallRequestEvent(session_id="session", prompt=key), point="policy", key=key
        )
        for key in ("first", "second")
    )
    for request in requests:
        session = Session.replay(session.accept(request).history)
        assert session.calls[source.call_id].waiting
        assert session.calls[source.call_id].status == "before"
    assert len(session.history) == 4  # Creation, source and the two requests; no wait record.
    for index, request in enumerate(reversed(requests) if reverse else requests):
        with pytest.raises(ValueError):
            session.accept(finish_model(source))
        session = Session.replay(
            session.accept(start_model(request), finish_model(request, outcome=outcome)).history
        )
        assert session.calls[source.call_id].waiting == (index == 0)
    assert session.calls[source.call_id].result is None
    assert session.calls[source.call_id].status == "before"
    assert session.active_call.request == source
    settled = session.accept(start_model(source), finish_model(source))
    assert settled.quiescent and settled.calls == {}


@pytest.mark.contract
@pytest.mark.requirement("DEP-002", "DEP-003", "DEP-004")
@pytest.mark.diagram("harness/domain/session-progress.activity:session")
def test_partial_registration_can_be_reconstructed_without_skipping_remaining_work(
    policy_session, start_model, finish_model
):
    """Given one recorded request, when re-entered, then reuse it and register remaining work."""
    session, source = policy_session
    first = session.calls[source.call_id].derive(
        ModelCallRequestEvent(session_id="session", prompt="First"), point="policy", key="first"
    )
    session = Session.replay(session.accept(first, start_model(first), finish_model(first)).history)
    repeated = session.calls[source.call_id].derive(
        ModelCallRequestEvent(session_id="session", prompt="First"), point="policy", key="first"
    )
    assert repeated == first
    second = session.calls[source.call_id].derive(
        ModelCallRequestEvent(session_id="session", prompt="Second"), point="policy", key="second"
    )
    session = session.accept(second)
    assert session.calls[source.call_id].waiting
    assert session.calls[source.call_id].result is None
    assert len(session.calls) == 3


@pytest.mark.contract
@pytest.mark.requirement("DEP-004", "CAL-005")
@pytest.mark.parametrize("status", ["executing", "completed"])
def test_stale_before_derivation_is_rejected_after_source_advances(
    policy_session, finish_model, status
):
    """Given a before-origin proposal, when its source advances, then stale admission fails."""
    from duraagent.harness.domain import CallStartedEvent

    session, source = policy_session
    request = session.calls[source.call_id].derive(
        ModelCallRequestEvent(session_id="session", prompt="Check"), point="policy", key="check"
    )
    session = session.accept(CallStartedEvent(session_id="session", call_id=source.call_id))
    if status == "completed":
        session = session.accept(finish_model(source))
    with pytest.raises(ValueError):
        session.accept(request)
    assert request not in session.history
    if status == "executing":
        assert session.calls[source.call_id].derived == ()
    else:
        assert session.calls == {}


@pytest.mark.contract
@pytest.mark.requirement("DEP-002", "DEP-003", "DEP-004", "CAL-002", "CAL-005", "MOD-002")
@pytest.mark.diagram(
    "harness/domain/call.state:result-derivation",
    "harness/domain/session-progress.activity:proposals",
    "harness/domain/session-progress.activity:conversation",
)
def test_model_result_derives_multiple_tools_without_reopening_source(
    make_session, start_model, finish_model
):
    """Given completed model output, when its tools are accepted, then retain source completion."""
    model = ModelCallRequestEvent(session_id="session")
    proposals = tuple(
        ModelToolCall(tool_call_id=key, name="read", arguments={"key": key}) for key in ("a", "b")
    )
    result = finish_model(model, tool_calls=proposals)
    session = make_session(model, start_model(model), result)
    for proposal in proposals:
        tool = session.calls[model.call_id].derive(
            ToolCallRequestEvent(
                session_id="session",
                name=proposal.name,
                arguments=proposal.arguments,
            ),
            point="result",
            key=proposal.tool_call_id,
        )
        session = Session.replay(session.accept(tool).history)
        assert tool.origin.status == "completed"
        assert session.calls[model.call_id].status == "completed"
        assert session.calls[model.call_id].result == result
        assert not session.calls[model.call_id].waiting
    with pytest.raises(ValueError):
        session.accept(ModelCallRequestEvent(session_id="session"))
    assert len(session.calls[model.call_id].derived) == 2


@pytest.mark.contract
@pytest.mark.requirement("DEP-002", "DEP-003", "CAL-005", "MOD-001")
@pytest.mark.diagram(
    "harness/domain/session-progress.activity:session",
    "harness/domain/session-progress.activity:select",
    "harness/domain/derivation.sequence:acceptance",
    "harness/domain/derivation.sequence:result",
    "harness/domain/derivation.sequence:return",
)
@pytest.mark.parametrize("position", ["before", "executing"])
def test_local_model_model_tool_calls_inherit_the_processing_recipient(
    policy_session, start_model, finish_model, position
):
    """Given local model proposals, when tools finish, then resume only the original recipient."""
    from duraagent.harness.domain import CallStartedEvent

    session, source = policy_session
    point = "policy"
    if position == "executing":
        session = session.accept(CallStartedEvent(session_id="session", call_id=source.call_id))
        point = "execution"
    model = session.calls[source.call_id].derive(
        ModelCallRequestEvent(session_id="session", prompt="Inspect using tools"),
        point=point,
        key="inspect",
    )
    session = session.accept(model)
    result = finish_model(
        model,
        tool_calls=(
            ModelToolCall(tool_call_id="inspect-file", name="read", arguments={"path": "a"}),
        ),
    )
    session = Session.replay(session.accept(start_model(model), result).history)
    assert session.calls[model.call_id].status == "completed"
    assert not session.calls[model.call_id].waiting
    assert session.calls[source.call_id].waiting
    with pytest.raises(ValueError):
        session.accept(finish_model(source))
    tool = session.next_request()
    assert tool.kind == "tool" and tool.origin.call_id == model.call_id
    assert tool.origin.status == "completed" and tool.origin.point == "result"
    session = session.accept(tool)
    assert session.calls[source.call_id].waiting
    session = Session.replay(
        session.accept(
            ToolResultEvent(
                session_id="session",
                call_id=tool.call_id,
                outcome="failed",
                result="File unavailable",
            )
        ).history
    )
    assert not session.calls[source.call_id].waiting
    assert session.calls[source.call_id].status == position
    assert session.calls[model.call_id].result == result
    assert session.next_request() == source


@pytest.mark.contract
@pytest.mark.requirement("CAL-003", "DEP-002", "DEP-003", "CAL-005")
@pytest.mark.diagram(
    "harness/execution/call-execution.activity:consumer-wait",
    "harness/domain/call.state:start",
)
@pytest.mark.parametrize("kind", ["model", "tool"])
def test_executing_tool_derives_work_without_another_start(
    tool_session, start_model, finish_model, receipt_time, kind
):
    """Given an assigned tool, when derived work completes, then retain execution and start."""
    session, source, start = tool_session
    session = session.accept(start)
    proposal = (
        ModelCallRequestEvent(session_id="session", prompt="Inspect")
        if kind == "model"
        else ToolCallRequestEvent(session_id="session", name="read", arguments={"key": "b"})
    )
    request = session.calls[source.call_id].derive(proposal, point="execution", key="inspect")
    session = Session.replay(session.accept(request).history)
    assert session.calls[source.call_id].status == "executing"
    assert session.calls[source.call_id].waiting
    if kind == "model":
        session = session.accept(start_model(request), finish_model(request))
    else:
        delivery = CallStartedEvent(
            session_id="session",
            call_id=request.call_id,
            result_spec=ToolResultSpec(),
        )
        session = session.accept(delivery)
        session = session.accept(
            ToolResponse(
                session_id="session",
                call_id=request.call_id,
                result="inspected",
                received_at=receipt_time,
            ).final_result()
        )
    call = Session.replay(session.history).calls[source.call_id]
    assert not call.waiting and call.status == "executing"
    assert call.start == start and call.result is None
    with pytest.raises(ValueError):
        session.accept(start)


@pytest.mark.contract
@pytest.mark.requirement("DEP-006", "EXT-008", "SES-002", "SES-004")
@pytest.mark.diagram("harness/execution/call-execution.activity:reject")
def test_source_failure_abandons_only_undelivered_blocking_work(policy_session, finish_model):
    """Given queued blocking work, when its source fails, then only caused failure can settle it."""
    session, source = policy_session
    request = session.calls[source.call_id].derive(
        ModelCallRequestEvent(session_id="session", prompt="Check"), point="policy", key="check"
    )
    session = session.accept(request)
    source_failure = finish_model(source, outcome="failed", content="Rejected")
    history = session.history
    with pytest.raises(ValueError):
        session.accept(source_failure)
    with pytest.raises(ValueError):
        Session.replay((*history, source_failure))
    assert session.history == history
    with pytest.raises(ValueError):
        session.accept(source_failure, finish_model(request))
    with pytest.raises(ValueError):
        session.accept(source_failure, finish_model(request, outcome="failed"))
    caused = finish_model(request, outcome="failed", causation_id=source_failure.event_id)
    session = session.accept(source_failure, caused)
    assert session.calls == {} and session.quiescent
    assert session.history[-2:] == (source_failure, caused)


@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
def test_replay_revalidates_corrupted_creation_metadata(number):
    creation = SessionCreatedEvent(session_id="session", metadata={"nested": [0]})
    corrupted = deepcopy(creation)
    object.__setattr__(corrupted, "metadata", {"nested": [0, number]})
    with pytest.raises(ValueError):
        Session.replay((corrupted,))
    assert Session.replay((creation,)).metadata == {"nested": [0]}


@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("kind", ["contribution", "model-output"])
def test_accept_and_replay_revalidate_corrupted_nested_payloads(number, kind):
    request = ModelCallRequestEvent(session_id="session")
    binding = SessionBinding(
        interceptors=(
            InterceptorBinding(
                hook="model_call", id="policy", version="1", phases=("before", "after")
            ),
        )
    )
    session = Session.replay((SessionCreatedEvent(session_id="session", binding=binding), request))
    if kind == "contribution":
        event = ContributedEvent(
            session_id="session",
            call_id=request.call_id,
            origin_id="policy",
            origin_version="1",
            hook="model_call",
            phase="before",
            name="observation",
            value={"nested": [0]},
        )
        object.__setattr__(event, "value", {"nested": [0, number]})
    else:
        session = session.accept(CallStartedEvent(session_id="session", call_id=request.call_id))
        event = ModelResultEvent(
            session_id="session",
            call_id=request.call_id,
            content="",
            tool_calls=(
                ModelToolCall(tool_call_id="read", name="read", arguments={"nested": [0]}),
            ),
        )
        object.__setattr__(event.tool_calls[0], "arguments", {"nested": [0, number]})
    before = session.history
    with pytest.raises(ValueError):
        session.accept(event)
    with pytest.raises(ValueError):
        Session.replay((*before, event))
    assert session.history == before and session.call(request.call_id).result is None


def test_accept_and_replay_revalidate_corrupted_model_outcome():
    request = ModelCallRequestEvent(session_id="session")
    session = Session.replay(
        (
            SessionCreatedEvent(session_id="session"),
            request,
            CallStartedEvent(session_id="session", call_id=request.call_id),
        )
    )
    invalid = ModelResultEvent(session_id="session", call_id=request.call_id, content="done")
    object.__setattr__(invalid, "content", None)
    before = session.history
    with pytest.raises(ValueError):
        session.accept(invalid)
    with pytest.raises(ValueError):
        Session.replay((*before, invalid))
    assert session.history == before and session.call(request.call_id).result is None


@pytest.mark.contract
@pytest.mark.requirement("SES-001")
@pytest.mark.parametrize("history", [(), (UserInputEvent(session_id="s", content="hello"),)])
def test_session_cannot_exist_without_its_creation_event(history):
    """Given no creation event, when a Session is constructed, then construction fails."""
    with pytest.raises(ValueError):
        Session.replay(history)


@pytest.mark.contract
@pytest.mark.requirement("SES-001")
@pytest.mark.terms("Session")
@pytest.mark.diagram("harness/domain/records.class:events")
def test_creation_owns_configuration_and_cannot_be_replaced(make_session):
    """Given a Session, when more input arrives, then its creation choices stay fixed."""
    config = SessionChoices(max_operations_per_run=7, system_prompt="Original")
    binding = SessionBinding()
    session = make_session(config=config, binding=binding, metadata={"title": "Original"})
    updated = session.accept(UserInputEvent(session_id="session", content="New input"))
    assert updated.session_id == session.session_id
    assert updated.config == config and updated.binding == binding
    assert updated.metadata == {"title": "Original"}
    with pytest.raises(ValueError):
        updated.accept(
            SessionCreatedEvent(
                session_id="session",
                config=SessionChoices(max_operations_per_run=2, system_prompt="Replacement"),
            )
        )


@pytest.mark.contract
@pytest.mark.requirement("EVT-001", "SES-002")
@pytest.mark.terms("Event")
@pytest.mark.diagram("harness/domain/records.class:events")
@pytest.mark.parametrize("fault", ["foreign-owner", "duplicate-identity", "future-dependency"])
def test_invalid_batch_cannot_partially_advance_a_session(make_session, fault):
    """Given a valid prefix, when a later batch member is invalid, then all is rejected."""
    session = make_session()
    message = UserInputEvent(session_id="session", event_id="input", content="Valid first")
    bad = {
        "foreign-owner": UserInputEvent(session_id="foreign", content="foreign"),
        "duplicate-identity": UserInputEvent(
            session_id="session", event_id="input", content="different"
        ),
        "future-dependency": UserInputEvent(
            session_id="session", content="premature", dependencies=("future",)
        ),
    }[fault]
    original = session.history
    with pytest.raises(ValueError):
        session.accept(message, bad)
    with pytest.raises(ValueError):
        Session.replay((*original, message, bad))
    assert session.history == original
    assert session.calls == {} and session.next_request() is None


@pytest.mark.contract
@pytest.mark.requirement("SES-003")
def test_input_and_query_mutation_cannot_change_existing_or_prepared_sessions(make_session):
    """Given nested values, when callers mutate them, then both Session versions stay intact."""
    metadata = {"labels": ["original"]}
    binding = SessionBinding(
        tools=(ToolDefinition(name="read", description="Read", input_schema={"enum": ["a"]}),)
    )
    session = make_session(binding=binding, metadata=metadata)
    prepared = session.accept(UserInputEvent(session_id="session", content="next"))
    before, after = (session.history, prepared.history)
    metadata["labels"].append("outside")
    for values in (
        binding.tools[0].input_schema["enum"],
        session.metadata["labels"],
        session.binding.tools[0].input_schema["enum"],
        session.history[0].metadata["labels"],
    ):
        with suppress(AttributeError, TypeError):
            values.append("changed")
    assert session.history == before and prepared.history == after
    assert session.metadata == prepared.metadata == {"labels": ["original"]}
    assert session.binding.tools[0].input_schema == {"enum": ["a"]}


@pytest.mark.contract
@pytest.mark.requirement("SES-003")
@pytest.mark.parametrize("view", ["history"])
def test_tool_input_views_cannot_rewrite_committed_work(tool_session, view):
    """Given recorded tool input, when a public view is edited, then the original work is intact."""
    session, request, _ = tool_session
    before = session.history
    arguments = session.history[-1].arguments
    with suppress(TypeError):
        arguments["key"] = "changed"
    assert session.history == before
    assert session.calls[request.call_id].request.arguments == {"key": "a"}


@pytest.mark.contract
@pytest.mark.requirement("SES-004")
def test_every_serialized_conversation_prefix_replays_to_the_same_domain_state(
    make_session, start_model, finish_model
):
    """Given a complete interaction, when each prefix is replayed, then all public views agree."""
    session = make_session()
    initial = session.history[0]
    first = ModelCallRequestEvent(session_id="session")
    session = session.accept(
        UserInputEvent(session_id="session", content="Read"),
        first,
        start_model(first),
        finish_model(
            first,
            content="",
            tool_calls=(ModelToolCall(tool_call_id="read", name="read", arguments={"key": "a"}),),
        ),
    )
    tool = session.next_request()
    assert isinstance(tool, ToolCallRequestEvent)
    session = session.accept(
        tool,
        ToolResultEvent(
            session_id="session",
            call_id=tool.call_id,
            outcome="failed",
            result="Unavailable",
        ),
    )
    second = session.next_request()
    session = session.accept(
        second, start_model(second), finish_model(second, content="Could not read")
    )
    incremental = Session.replay((initial,))
    for event in session.history[1:]:
        incremental = incremental.accept(event)
        serialized = [decode_event(encode_event(event)) for event in incremental.history]
        restored = Session.replay(serialized)
        assert restored.history == incremental.history
        assert restored.config == incremental.config
        assert restored.binding == incremental.binding
        assert restored.calls == incremental.calls
        assert {key: call.status for key, call in restored.calls.items()} == {
            key: call.status for key, call in incremental.calls.items()
        }
        assert restored.waiting_calls == incremental.waiting_calls
        assert restored.active_call == incremental.active_call
        left, right = (restored.next_request(), incremental.next_request())
        if left is None or right is None:
            assert left is right
        else:
            assert left.kind == right.kind
            if restored.active_call is not None:
                assert left == right
            else:
                if left.kind == "tool":
                    assert (left.origin, left.name, left.arguments) == (
                        right.origin,
                        right.name,
                        right.arguments,
                    )
                else:
                    assert left.prompt == right.prompt
    assert incremental.active_call is None and incremental.next_request() is None


@pytest.mark.contract
@pytest.mark.requirement("SES-001", "CAL-001", "CAL-002", "MOD-001")
@pytest.mark.terms("Session", "Model tool call", "Call request", "Model Call")
@pytest.mark.diagram(
    "harness/domain/session-progress.activity:session",
    "harness/domain/session-progress.activity:proposals",
    "harness/domain/session-progress.activity:conversation",
    "harness/domain/session-progress.activity:input",
    "harness/domain/session-progress.activity:continuing",
)
def test_session_completes_proposed_tools_before_model_continuation_and_accepts_further_input(
    make_session, start_model, finish_model
):
    """Given proposed tools, when they finish, then the model continues in the same Session."""
    message = UserInputEvent(session_id="session", content="Inspect both values")
    request = ModelCallRequestEvent(session_id="session")
    response = finish_model(
        request,
        content="",
        tool_calls=(
            ModelToolCall(tool_call_id="first", name="read", arguments={"key": "a"}),
            ModelToolCall(tool_call_id="second", name="read", arguments={"key": "b"}),
        ),
    )
    session = make_session(message, request, start_model(request), response)
    results = []
    for proposal in response.tool_calls:
        tool = session.next_request()
        assert tool.kind == "tool"
        assert tool.origin.key == proposal.tool_call_id
        assert tool.origin.call_id == request.call_id
        assert tool.arguments == proposal.arguments
        assert tool.call_id not in session.calls
        session = session.accept(tool)
        assert session.next_request() == tool
        result = ToolResultEvent(
            session_id="session",
            call_id=tool.call_id,
            outcome="failed",
            result="Unavailable",
        )
        results.extend((tool, result))
        session = session.accept(result)
    continuation = session.next_request()
    assert continuation.kind == "model" and continuation.origin is None
    session = session.accept(continuation)
    prepared = prepare_model_input(continuation, session, ())
    assert prepared.events == (message, response, *results)
    session = session.accept(
        start_model(continuation),
        finish_model(continuation, content="Both values were unavailable"),
    )
    assert session.next_request() is None
    continued = session.accept(UserInputEvent(session_id="session", content="Try another task"))
    assert continued.session_id == session.session_id and continued.config == session.config
    assert continued.next_request().kind == "model"


@pytest.mark.contract
@pytest.mark.requirement("CAL-001", "CAL-002", "MOD-002")
@pytest.mark.terms("Model tool call", "Call request")
@pytest.mark.diagram(
    "harness/domain/records.class:proposal",
    "harness/domain/records.class:request",
    "harness/domain/session-progress.activity:proposals",
)
def test_tool_call_identity_is_scoped_to_its_model_response(
    make_session, start_model, finish_model
):
    """Given reused proposal IDs, when responses differ, then their Calls stay distinct."""
    session = make_session(UserInputEvent(session_id="session", content="Read twice"))
    calls = []
    for index in range(2):
        model = ModelCallRequestEvent(session_id="session")
        proposal = ModelToolCall(tool_call_id="read", name="read", arguments={"key": str(index)})
        response = finish_model(model, content="", tool_calls=(proposal,))
        session = session.accept(model, start_model(model), response)
        requested = session.next_request()
        assert requested.origin.call_id == model.call_id and requested.origin.key == "read"
        assert requested.arguments == {"key": str(index)}
        if calls:
            with pytest.raises(ValueError):
                session.accept(replace(requested, call_id=calls[0].call_id))
        session = session.accept(requested)
        session = session.accept(
            ToolResultEvent(
                session_id="session",
                call_id=requested.call_id,
                outcome="failed",
                result="Unavailable",
            )
        )
        with pytest.raises(ValueError):
            session.accept(
                replace(requested, event_id=f"duplicate-{index}", call_id=f"extra-{index}")
            )
        calls.append(requested)
    assert calls[0].call_id != calls[1].call_id
    continuation = session.next_request()
    session = session.accept(continuation)
    prepared = prepare_model_input(continuation, session, ())
    assert len([event for event in prepared.events if isinstance(event, ToolResultEvent)]) == 2


@pytest.mark.contract
@pytest.mark.requirement("CAL-002", "MOD-002")
@pytest.mark.diagram("harness/domain/session-progress.activity:proposals")
def test_root_model_request_cannot_skip_unaccepted_model_tool_calls(tool_session):
    """Given outstanding proposals, when starting another model Call, then reject lost tool work."""
    requested, _, _ = tool_session
    proposed = Session.replay(requested.history[:-1])
    with pytest.raises(ValueError):
        proposed.accept(ModelCallRequestEvent(session_id="session"))
    assert isinstance(proposed.next_request(), ToolCallRequestEvent)


@pytest.mark.contract
@pytest.mark.requirement("SES-003", "SES-004", "SES-005", "CAL-001")
@pytest.mark.terms("Current work", "Quiescence")
@pytest.mark.diagram(
    "harness/domain/model.class:work", "harness/domain/session-progress.activity:quiescence"
)
def test_quiescence_retires_entities_but_preserves_facts_and_identity(
    make_session, start_model, finish_model
):
    """Given a settled segment, when input arrives, then retain history but not old entities."""
    request = ModelCallRequestEvent(session_id="session")
    before = make_session(UserInputEvent(session_id="session", content="First"), request)
    running = before.accept(start_model(request))
    old_call = running.call(request.call_id)
    result = finish_model(request)
    settled = running.accept(result)
    assert settled.quiescent and settled.calls == {} and settled.next_request() is None
    assert settled.history == (*running.history, result)
    assert old_call.status == "executing" and old_call.result is None
    assert before.call(request.call_id).status == "before"
    with pytest.raises(ValueError):
        settled.call(request.call_id)
    with pytest.raises(ValueError):
        settled.accept(ModelCallRequestEvent(session_id="session", call_id=request.call_id))
    restored = Session.replay(settled.history)
    assert restored.calls == {} and restored.quiescent
    followup = UserInputEvent(session_id="session", content="Second")
    continued = restored.accept(followup)
    assert not continued.quiescent and continued.calls == {}
    next_request = continued.next_request()
    assert next_request.call_id != request.call_id
    continued = continued.accept(next_request)
    assert prepare_model_input(next_request, continued, ()).events == (
        before.history[1],
        result,
        followup,
    )


@pytest.mark.contract
@pytest.mark.requirement("SES-003", "SES-004", "SES-005", "DEP-003")
@pytest.mark.terms("Current work", "Quiescence")
@pytest.mark.diagram("harness/domain/model.class:work")
def test_completed_local_work_remains_until_the_receiving_segment_settles(
    policy_session, start_model, finish_model
):
    """Given completed local work, when its source resumes, then keep versioned relations."""
    from duraagent.harness.domain import TurnLimitReachedEvent

    session, source = policy_session
    local = session.derive_call(
        source.call_id,
        ModelCallRequestEvent(session_id="session", prompt="Inspect"),
        point="policy",
        key="inspect",
    )
    waiting = session.accept(local)
    old_source = waiting.call(source.call_id)
    completed = waiting.accept(start_model(local), finish_model(local))
    paused = completed.accept(
        TurnLimitReachedEvent(session_id="session", turn_id="turn", limit=1, operations=1)
    )
    assert not paused.quiescent and set(paused.calls) == {source.call_id, local.call_id}
    assert paused.call(local.call_id).status == "completed"
    assert paused.call(source.call_id).received("policy")[0].result == paused.history[-2]
    assert old_source.waiting and old_source.received("policy")[0].result is None
    assert not paused.call(source.call_id).waiting
    assert Session.replay(paused.history).calls == paused.calls
    settled = paused.accept(start_model(source), finish_model(source))
    assert settled.calls == {} and settled.quiescent


@pytest.mark.contract
@pytest.mark.requirement(
    "SES-002",
    "SES-004",
    "DEP-001",
    "DEP-002",
    "DEP-003",
    "DEP-004",
    "CAL-003",
    "CAL-004",
    "CAL-005",
    "MOD-001",
)
@pytest.mark.terms("Derivation", "Waiting for derived calls", "Final result", "Call status")
@pytest.mark.diagram(
    "harness/domain/derivation.sequence:reuse",
    "harness/domain/derivation.sequence:acceptance",
    "harness/domain/session-progress.activity:session",
    "harness/domain/session-progress.activity:proposals",
    "harness/domain/call.state:blocking",
    "harness/domain/call.state:final",
)
@pytest.mark.parametrize(
    ("root_point", "local_point"),
    tuple(product(("policy", "execution"), repeat=2)),
    ids=("before-before", "before-execution", "execution-before", "execution-execution"),
)
@pytest.mark.parametrize(
    "order",
    [
        pytest.param(order, id="-".join(order))
        for order in permutations(("probe", "peer", "tool"))
        if order.index("probe") < order.index("tool")
    ],
)
@pytest.mark.parametrize(
    "outcomes",
    [
        pytest.param(values, id="-".join(values))
        for values in product(("succeeded", "failed"), repeat=4)
    ],
)
def test_nested_branch_sequences_preserve_domain_invariants(
    branching_sequence, finish_model, receipt_time, root_point, local_point, order, outcomes
):
    """Given nested branches, when outcomes arrive in legal orders, then preserve domain rules."""
    sequence, message = branching_sequence(root_point, local_point)
    requests = {name: expected.request for name, expected in sequence.calls.items()}
    sequence.reject(CallStartedEvent(session_id="session", call_id="root"))
    sequence.reject(finish_model(requests["root"]))
    sequence.reject(
        replace(requests["probe"], event_id="duplicate-position", call_id="another-probe")
    )
    sequence.reject(replace(requests["peer"], event_id="duplicate-call"))
    tool = ToolCallRequestEvent(
        session_id="session",
        event_id="request-tool",
        call_id="tool",
        name="read",
        arguments={"key": "a"},
        origin=CallOrigin(call_id="local", status="completed", point="result", key="work"),
    )
    start = CallStartedEvent(
        session_id="session",
        event_id="start-tool",
        call_id="tool",
        result_spec=ToolResultSpec(result_schema={"type": "string"}),
    )
    tool_result = ToolResultEvent(
        session_id="session",
        event_id="result-tool",
        call_id="tool",
        received_at=receipt_time,
        result="Local tool output",
        outcome=outcomes[2],
    )
    results = {
        "probe": finish_model(requests["probe"], outcome=outcomes[0], event_id="result-probe"),
        "peer": finish_model(requests["peer"], outcome=outcomes[1], event_id="result-peer"),
        "tool": tool_result,
    }
    remaining = {"probe", "peer", "tool"}
    for name in order:
        remaining.remove(name)
        expected = sequence.calls[name]
        if name != "tool" and results[name].outcome == "succeeded" and expected.start is None:
            model_start = CallStartedEvent(session_id="session", call_id=name)
            sequence.accept(
                model_start,
                {name: replace(expected, status="executing", start=model_start)},
            )
        updates = {
            name: replace(sequence.calls[name], status="completed", result=results[name]),
            "root": replace(sequence.calls["root"], waiting=bool(remaining)),
        }
        if name == "probe":
            updates["local"] = replace(sequence.calls["local"], waiting=False)
        sequence.accept(results[name], updates)
        sequence.reject(replace(results[name], event_id=f"replacement-{name}"))
        if name != "tool":
            sequence.reject(CallStartedEvent(session_id="session", call_id=name))
        else:
            sequence.reject(replace(start, event_id="repeated-start"))

        if name == "probe":
            if sequence.calls["local"].start is None:
                model_start = CallStartedEvent(session_id="session", call_id="local")
                sequence.accept(
                    model_start,
                    {
                        "local": replace(
                            sequence.calls["local"], status="executing", start=model_start
                        )
                    },
                )
            local_result = finish_model(
                requests["local"],
                event_id="result-local",
                tool_calls=(
                    ModelToolCall(tool_call_id="work", name="read", arguments={"key": "a"}),
                ),
            )
            sequence.accept(
                local_result,
                {
                    "local": replace(
                        sequence.calls["local"], status="completed", result=local_result
                    )
                },
                pending=tool,
            )
            sequence.reject(
                replace(requests["probe"], event_id="stale-origin", call_id="stale-probe")
            )
            sequence.accept(
                tool,
                {
                    "tool": ExpectedCall(
                        tool, recipient=("root", sequence.calls["root"].status, root_point)
                    )
                },
            )
            sequence.reject(replace(tool_result, outcome="succeeded", received_at=None))
            sequence.accept(
                start,
                {
                    "tool": replace(
                        sequence.calls["tool"],
                        status="executing",
                        start=start,
                    )
                },
            )
            sequence.reject(replace(tool_result, call_id="wrong-call"))
            sequence.reject(replace(tool, event_id="changed-origin", arguments={"key": "other"}))

    assert not sequence.calls["root"].waiting
    assert sequence.session.next_request() == requests["root"]
    assert prepare_model_input(requests["root"], sequence.session, ()).events == (message,)
    for name in ("local", "peer", "probe"):
        model_input = prepare_model_input(requests[name], sequence.session, ())
        assert model_input.events == () and model_input.prompt == requests[name].prompt
    if outcomes[3] == "succeeded" and sequence.calls["root"].start is None:
        model_start = CallStartedEvent(session_id="session", call_id="root")
        sequence.accept(
            model_start,
            {"root": replace(sequence.calls["root"], status="executing", start=model_start)},
        )
    result = finish_model(requests["root"], event_id="result-root", outcome=outcomes[3])
    sequence.accept(result, {}, quiescent=True)
    sequence.reject(
        replace(
            result,
            event_id="replacement-root",
            **(
                {"content": "Changed output"}
                if outcomes[3] == "succeeded"
                else {"error": "Changed"}
            ),
        )
    )
    assert sequence.session.calls == {} and result.tool_calls == ()


@pytest.mark.contract
@pytest.mark.requirement("CAL-001")
@pytest.mark.terms("Call", "Call request")
@pytest.mark.diagram(
    "harness/domain/model.class:calls",
    "harness/domain/records.class:request",
    "harness/domain/call.state:request",
    "harness/execution/call-execution.activity:select",
    "harness/domain/session-progress.activity:select",
)
def test_call_requires_a_committed_request_and_only_one_root_can_be_active(make_session):
    """Given an unfinished root, when another root is proposed, then it cannot become active."""
    request = ModelCallRequestEvent(session_id="session")
    empty = make_session()
    with pytest.raises(ValueError):
        empty.call(request.call_id)
    session = empty.accept(request)
    assert empty.calls == {}
    assert session.call(request.call_id).request == request
    with pytest.raises(ValueError):
        session.accept(ModelCallRequestEvent(session_id="session"))
    assert session.active_call.request == request
    assert len(session.calls) == 1


@pytest.mark.contract
@pytest.mark.requirement("CAL-001")
@pytest.mark.parametrize("kind", ["model", "tool"])
@pytest.mark.parametrize("fault", ["session", "request"])
def test_call_rejects_foreign_identity_or_call_family(
    make_session, start_model, finish_model, tool_session, kind, fault
):
    """Given a requested Call, when a result belongs elsewhere, then no state advances."""
    if kind == "model":
        request = ModelCallRequestEvent(session_id="session")
        session = make_session(request, start_model(request))
        result = finish_model(request)
        _wrong_family = ToolResultEvent(
            session_id="session", call_id=request.call_id, outcome="failed", result="no"
        )
    else:
        session, request, _ = tool_session
        result = ToolResultEvent(
            session_id="session", call_id=request.call_id, outcome="failed", result="no"
        )
        _wrong_family = ModelResultEvent(
            session_id="session", call_id=request.call_id, content="wrong family"
        )
    invalid = replace(result, **{"session_id" if fault == "session" else "call_id": "foreign"})
    before = session.history
    with pytest.raises(ValueError):
        session.accept(invalid)
    assert session.history == before and (not session.calls[request.call_id].finished)


@pytest.mark.contract
@pytest.mark.requirement("CAL-001")
@pytest.mark.terms("Final result")
@pytest.mark.diagram(
    "harness/domain/records.class:final",
    "harness/domain/call.state:final",
)
@pytest.mark.parametrize("outcome", ["succeeded", "failed"])
def test_a_finished_call_cannot_be_finished_again_or_reopened(
    make_session, start_model, finish_model, outcome
):
    """Given a final outcome, when a second result arrives, then history stays final."""
    request = ModelCallRequestEvent(session_id="session")
    result = finish_model(request, outcome=outcome)
    session = make_session(request, start_model(request), result)
    attempted = (finish_model(request, content="replacement"),)
    for event in attempted:
        with pytest.raises(ValueError):
            session.accept(event)
    assert session.history[-1] == result
    assert session.calls == {} and session.quiescent
    assert session.active_call is None


@pytest.mark.contract
@pytest.mark.requirement("CAL-002")
@pytest.mark.terms("Call", "Call request", "Model tool call", "Tool Call")
@pytest.mark.diagram(
    "harness/domain/records.class:request", "harness/domain/records.class:proposal"
)
@pytest.mark.parametrize("change", [{"name": "write"}, {"arguments": {"key": "b"}}])
def test_model_proposed_tool_input_cannot_be_replaced(tool_session, change):
    """Given a model proposal, when requesting different work under its ID, then reject."""
    requested_session, request, _ = tool_session
    before_request = Session.replay(requested_session.history[:-1])
    with pytest.raises(ValueError):
        before_request.accept(replace(request, **change))
    assert before_request.call(request.origin.call_id).result.tool_calls[0].arguments == {
        "key": "a"
    }


@pytest.mark.contract
@pytest.mark.requirement("CAL-003", "RUN-010", "SES-002")
@pytest.mark.terms("Call start")
def test_call_identity_cannot_be_shared_by_distinct_calls(make_session, finish_model):
    """Given a completed execution, when another Call reuses its identity, then reject."""
    first = ModelCallRequestEvent(session_id="session")
    start = CallStartedEvent(session_id="session", call_id=first.call_id)
    session = make_session(first, start, finish_model(first))
    second = ModelCallRequestEvent(session_id="session", call_id=first.call_id)
    with pytest.raises(ValueError):
        session.accept(second)
    assert first in session.history and session.calls == {}


@pytest.mark.contract
@pytest.mark.requirement("CAL-003", "CAL-004")
@pytest.mark.terms("Tool response")
@pytest.mark.diagram(
    "harness/domain/records.class:start",
    "harness/domain/call.state:final",
    "harness/execution/call-execution.activity:receipt",
    "harness/execution/call-execution.activity:pending",
)
@pytest.mark.parametrize("fault", ["receipt", "event-id"])
def test_invalid_receipt_cannot_finish_a_dispatched_tool(tool_session, receipt_time, fault):
    """Given delivery constraints, when a receipt violates them, then the Call remains pending."""
    session, request, dispatch = tool_session
    dispatch = replace(dispatch, result_spec=replace(dispatch.result_spec, expires_at=receipt_time))
    session = session.accept(dispatch)
    result = ToolResponse(
        session_id="session",
        call_id=request.call_id,
        received_at=receipt_time - timedelta(seconds=1),
        outcome="succeeded",
        result=7,
    )
    changes = {
        "receipt": {"call_id": "another"},
        "event-id": {"call_id": dispatch.event_id},
        "schema": {"result": "not an integer"},
        "missing-time": {"received_at": None},
        "late": {"received_at": receipt_time},
        "unknown": {"outcome": "unknown"},
    }
    with pytest.raises(ValueError):
        session.accept(replace(result, **changes[fault]).final_result())
    assert session.calls[request.call_id].start == dispatch
    assert session.calls[request.call_id].result is None
    with pytest.raises(ValueError):
        session.accept(result)
    finished = session.accept(result.final_result())
    final = finished.calls[request.call_id].result
    assert final in finished.history
    assert final.result == result.result and final.outcome == result.outcome
    assert final.call_id == request.call_id
    assert finished.call(final.call_id).request.origin == request.origin


@pytest.mark.contract
@pytest.mark.requirement("CAL-001", "CAL-002", "CAL-004")
@pytest.mark.terms("Model tool call", "Call request", "Tool Call")
@pytest.mark.diagram(
    "harness/domain/records.class:proposal", "harness/domain/records.class:request"
)
def test_model_tool_call_requires_an_accepted_request_before_execution(tool_session):
    """Given a model suggestion, when accepted, then request and start stay distinct."""
    requested, request, dispatch = tool_session
    proposed = Session.replay(requested.history[:-1])
    assert request.call_id not in proposed.calls
    assert (
        proposed.call(request.origin.call_id).result.tool_calls[0].tool_call_id
        == request.origin.key
    )
    assert proposed.next_request().origin == request.origin
    assert request.call_id not in proposed.calls
    accepted = proposed.accept(request)
    call = accepted.calls[request.call_id]
    assert call.request == request
    assert call.start is None and call.result is None
    assigned = accepted.accept(dispatch).calls[request.call_id]
    assert assigned.start == dispatch and assigned.result is None


@pytest.mark.contract
@pytest.mark.requirement("CAL-001", "SES-004", "DEP-002", "DEP-003")
@pytest.mark.terms("Session", "Call", "Derivation")
@pytest.mark.diagram(
    "harness/domain/model.class:calls", "harness/domain/derivation.sequence:ownership"
)
@pytest.mark.parametrize("kind", ["model", "tool"])
def test_call_views_preserve_session_facts_and_relationships(source_session, kind):
    """Given an aggregate, when querying Calls, then accepted facts and identities stay intact."""
    session, source = source_session(kind, "policy")
    proposal = ModelCallRequestEvent(session_id="session", prompt="Inspect")
    derived = session.call(source.call_id).derive(proposal, point="policy", key="work")
    session = session.accept(derived)
    history = session.history

    call = session.call(source.call_id)
    assert call.request.kind == kind and call.request == source
    assert call.waiting and call.derived == call.received("policy")
    assert call.derived[0].request == derived
    assert call.derived[0].recipient == (source.call_id, "before", "policy")
    assert call.derive(proposal, point="policy", key="work") == derived
    assert session.calls[source.call_id] == call
    observation = ContributedEvent(
        session_id="session",
        call_id=derived.call_id,
        origin_id="policy",
        origin_version="1",
        hook="model_call",
        phase="before",
        name="inspection",
        value={"answer": True},
    )
    observed = session.accept(observation)
    replayed = Session.replay(observed.history)
    different = session.accept(replace(observation, value={"answer": 1}))
    assert observed.call(source.call_id) == replayed.call(source.call_id)
    assert type(observed.history[-1].value["answer"]) is bool
    assert type(different.history[-1].value["answer"]) is int
    for identity in (derived.call_id, source.call_id):
        left, right = observed.call(identity), different.call(identity)
        assert (left.request, left.start, left.result, left.status, left.waiting) == (
            right.request,
            right.start,
            right.result,
            right.status,
            right.waiting,
        )
    assert session.history == history
    with pytest.raises(ValueError):
        session.call("unaccepted")


@pytest.mark.contract
@pytest.mark.requirement("SES-002", "SES-004", "CAL-005", "DEP-003", "DEP-006")
@pytest.mark.diagram(
    "harness/domain/call.state:source-failure",
    "harness/domain/derivation.sequence:failure",
)
@pytest.mark.parametrize("source_kind", ["model", "tool"])
@pytest.mark.parametrize("derived_kind", ["model", "tool"])
@pytest.mark.parametrize("point", ["policy", "execution"])
@pytest.mark.parametrize("outcome", ["succeeded", "failed"])
def test_source_failure_cannot_strand_started_derived_work(
    source_session, receipt_time, source_kind, derived_kind, point, outcome
):
    """Given started derived work, when its source fails early, then reject until work settles."""
    session, source = source_session(source_kind, point)
    proposal = (
        ModelCallRequestEvent(session_id="session", prompt="Inspect")
        if derived_kind == "model"
        else ToolCallRequestEvent(session_id="session", name="read", arguments={})
    )
    derived = session.call(source.call_id).derive(proposal, point=point, key="work")
    delivery = start(derived)
    session = session.accept(derived, delivery)
    failure = result(source)
    completion = result(derived, outcome=outcome, delivery=delivery, at=receipt_time)
    history = session.history
    with pytest.raises(ValueError):
        session.failure_results(source.call_id, "Rejected")
    prefix = UserInputEvent(session_id="session", content="Must not commit")
    for batch in (
        (failure,),
        (prefix, failure),
        (failure, result(derived, cause=failure.event_id)),
        (failure, completion),
    ):
        with pytest.raises(ValueError):
            session.accept(*batch)
        with pytest.raises(ValueError):
            Session.replay((*history, *batch))
        assert session.history == history
        assert session.call(source.call_id).result is None
        assert session.call(derived.call_id).start == delivery
    settled = session.accept(completion)
    finished = session.accept(completion, failure)
    assert finished.history == settled.accept(failure).history
    assert finished.history[-2:] == (completion, failure)
    assert completion.outcome == outcome and failure.outcome == "failed"
    assert delivery in finished.history
    assert Session.replay(finished.history).calls == finished.calls


@pytest.mark.contract
@pytest.mark.requirement("SES-002", "DEP-003", "DEP-006")
@pytest.mark.diagram("harness/domain/call.state:source-failure")
@pytest.mark.parametrize("source_kind", ["model", "tool"])
@pytest.mark.parametrize("point", ["policy", "execution"])
def test_source_failure_checks_started_work_beyond_a_queued_intermediate_call(
    source_session, source_kind, point
):
    """Given an undispatched intermediate with active work, when its source fails, then reject."""
    session, source = source_session(source_kind, point)
    intermediate = session.call(source.call_id).derive(
        ModelCallRequestEvent(session_id="session", prompt="Inspect"),
        point=point,
        key="intermediate",
    )
    session = session.accept(intermediate)
    leaf = session.call(intermediate.call_id).derive(
        ModelCallRequestEvent(session_id="session", prompt="Read"),
        point="policy",
        key="leaf",
    )
    session = session.accept(leaf)
    failure = result(source)
    history = session.history
    with pytest.raises(ValueError):
        session.accept(failure, result(intermediate, cause=failure.event_id))
    assert session.history == history
    session = session.accept(start(leaf))
    history = session.history
    with pytest.raises(ValueError):
        session.failure_results(source.call_id, "Rejected")
    with pytest.raises(ValueError):
        session.accept(failure, result(intermediate, cause=failure.event_id))
    assert session.history == history
    settled = session.accept(result(leaf, outcome="succeeded"))
    finished = settled.accept(failure, result(intermediate, cause=failure.event_id))
    results = {
        event.call_id: event
        for event in finished.history
        if isinstance(event, ModelResultEvent | ToolResultEvent)
    }
    assert results[leaf.call_id].outcome == "succeeded"
    assert results[intermediate.call_id].outcome == "failed"
    assert results[source.call_id].outcome == "failed"


@pytest.mark.contract
@pytest.mark.requirement("SES-002", "DEP-002", "DEP-003", "DEP-006", "CAL-005")
@pytest.mark.diagram(
    "harness/domain/call.state:source-failure",
    "harness/domain/derivation.sequence:failure",
)
@pytest.mark.parametrize("point", ["policy", "execution"])
def test_source_failure_respects_forwarded_proposals_and_their_execution(
    source_session, finish_model, receipt_time, point
):
    """Given local model proposals, when the recipient fails, then preserve all outstanding work."""
    session, source = source_session("model", point)
    local = session.call(source.call_id).derive(
        ModelCallRequestEvent(session_id="session", prompt="Inspect"), point=point, key="local"
    )
    local_result = finish_model(
        local,
        tool_calls=tuple(
            ModelToolCall(tool_call_id=key, name="read", arguments={"key": key})
            for key in ("a", "b")
        ),
    )
    session = session.accept(local, start(local), local_result)
    failure = result(source)
    tools = []
    for proposal in local_result.tool_calls:
        history = session.history
        with pytest.raises(ValueError):
            session.failure_results(source.call_id, "Rejected")
        with pytest.raises(ValueError):
            session.accept(failure)
        assert session.history == history and session.call(local.call_id).result == local_result
        tool = session.call(local.call_id).derive(
            ToolCallRequestEvent(
                session_id="session",
                name=proposal.name,
                arguments=proposal.arguments,
            ),
            point="result",
            key=proposal.tool_call_id,
        )
        session = session.accept(tool)
        tools.append(tool)
    delivery = start(tools[0])
    session = session.accept(delivery)
    with pytest.raises(ValueError):
        session.accept(failure)
    session = session.accept(
        result(tools[0], outcome="succeeded", delivery=delivery, at=receipt_time)
    )
    assert {call.request.call_id for call in session.received_calls(source.call_id)} == {
        local.call_id,
        *(tool.call_id for tool in tools),
    }
    finished = session.accept(failure, result(tools[1], cause=failure.event_id))
    assert finished.quiescent and finished.calls == {}
    assert local_result in finished.history
    results = {
        event.call_id: event for event in finished.history if isinstance(event, ToolResultEvent)
    }
    assert results[tools[0].call_id].outcome == "succeeded"
    assert results[tools[1].call_id].outcome == "failed"
    with pytest.raises(ValueError):
        finished.accept(replace(local_result, event_id="replacement"))


@pytest.mark.contract
@pytest.mark.requirement("DEP-006", "SES-002", "SES-004")
@pytest.mark.diagram("harness/domain/derivation.sequence:failure")
@pytest.mark.parametrize("kind", ["model", "tool"])
@pytest.mark.parametrize("point", ["policy", "execution"])
def test_failure_plan_follows_recipients_through_completed_producers(source_session, kind, point):
    """Given queued recipients, when planning failure, then close only them with causal results."""
    session, root = source_session(kind, point)
    local = session.call(root.call_id).derive(
        ModelCallRequestEvent(session_id="session", prompt="Inspect"), point=point, key="local"
    )
    local_result = ModelResultEvent(
        session_id="session",
        call_id=local.call_id,
        content="",
        tool_calls=(ModelToolCall(tool_call_id="read", name="read", arguments={}),),
    )
    session = session.accept(local, start(local), local_result)
    tool = session.next_request()
    session = session.accept(tool)
    nested = session.call(tool.call_id).derive(
        ModelCallRequestEvent(session_id="session", prompt="Check"), point="policy", key="nested"
    )
    session = session.accept(nested)
    history = session.history
    failures = session.failure_results(root.call_id, "Rejected")
    assert tuple(event.call_id for event in failures) == (
        root.call_id,
        tool.call_id,
        nested.call_id,
    )
    assert failures[1].causation_id == failures[0].event_id
    assert failures[2].causation_id == failures[1].event_id
    assert session.history == history
    with pytest.raises(ValueError):
        session.accept(*failures[:-1])
    assert session.history == history
    finished = session.accept(*failures)
    assert local_result in finished.history
    assert tool in finished.history and tool.origin.call_id == local.call_id
    assert finished.history[-len(failures) :] == failures
    with pytest.raises(ValueError):
        finished.failure_results(root.call_id, "Again")


@pytest.mark.contract
@pytest.mark.requirement("EVT-004", "SES-002", "SES-004", "MOD-001")
@pytest.mark.terms("Event", "Call attempt failure")
@pytest.mark.diagram("harness/domain/records.class:process", "harness/domain/call.state:process")
def test_attempt_failure_extends_history_without_completing_or_polluting_input(
    make_session, start_model
):
    """Given a request failure, when recorded, then preserve executing work and model input."""
    from duraagent.harness.domain import CallAttemptFailedEvent, Session
    from duraagent.harness.runtime import prepare_model_input

    message = UserInputEvent(session_id="session", content="Work")
    request = ModelCallRequestEvent(session_id="session")
    start = start_model(request)
    session = make_session(message, request, start)
    prepared = prepare_model_input(request, session, ())
    failure = CallAttemptFailedEvent(
        session_id="session", call_id=request.call_id, reason="Model request timed out"
    )
    advanced = session.accept(failure)
    assert decode_event(encode_event(failure)) == failure
    assert advanced.history == (*session.history, failure)
    assert advanced.version == session.version + 1 == len(advanced.history)
    call = advanced.call(request.call_id)
    assert call.status == "executing" and call.result is None
    assert call.request == request and call.start == start
    assert call.attempt_failure == failure and call.retry is None
    assert session.call(request.call_id).attempt_failure is None
    assert prepare_model_input(request, advanced, ()) == prepared
    replayed = Session.replay(advanced.history)
    assert replayed.version == advanced.version and replayed.calls == advanced.calls


@pytest.mark.contract
@pytest.mark.requirement("EVT-005", "SES-004")
@pytest.mark.terms("Retry arrangement")
@pytest.mark.diagram(
    "harness/domain/records.class:process",
    "harness/domain/call.state:process",
    "harness/execution/execution-recovery.activity:retry",
)
def test_retry_arrangement_replays_without_policy_or_lifecycle_changes(
    make_session, start_model, receipt_time
):
    """Given retry intent, when replayed, then retain its time and identity without execution."""
    from duraagent.harness.domain import CallAttemptFailedEvent, CallRetryScheduledEvent, Session

    request = ModelCallRequestEvent(session_id="session")
    session = make_session(request, start_model(request))
    failure = CallAttemptFailedEvent(
        session_id="session", call_id=request.call_id, reason="Connection lost"
    )
    retry = CallRetryScheduledEvent(
        session_id="session",
        call_id=request.call_id,
        causation_id=failure.event_id,
        retry_at=receipt_time,
    )
    arranged = session.accept(failure, retry)
    replayed = Session.replay(decode_event(encode_event(event)) for event in arranged.history)
    assert replayed.calls == arranged.calls and replayed.history == arranged.history
    call = replayed.call(request.call_id)
    assert call.retry == retry and call.attempt_failure == failure
    assert call.start == session.call(request.call_id).start and call.result is None
    assert call.status == "executing" and not replayed.quiescent
    repeated_failure = CallAttemptFailedEvent(
        session_id="session", call_id=request.call_id, reason="Connection lost again"
    )
    failed_again = replayed.accept(repeated_failure)
    assert failed_again.call(request.call_id).retry is None
    assert failed_again.call(request.call_id).attempt_failure == repeated_failure
    assert retry in failed_again.history


@pytest.mark.contract
@pytest.mark.requirement("EVT-004", "EVT-005", "SES-002")
@pytest.mark.parametrize("fault", ["completed", "unknown-call"])
def test_process_facts_cannot_invent_execution_or_retry_intent(
    make_session, start_model, finish_model, receipt_time, fault
):
    """Given invalid process coordinates, when proposing facts, then reject the entire batch."""
    from duraagent.harness.domain import CallAttemptFailedEvent, CallRetryScheduledEvent

    request = ModelCallRequestEvent(session_id="session")
    session = make_session(request)
    session = session.accept(start_model(request))
    if fault == "completed":
        session = session.accept(finish_model(request))
    failure = CallAttemptFailedEvent(
        session_id="session",
        call_id="missing" if fault == "unknown-call" else request.call_id,
        reason="Connection lost",
    )
    retry = CallRetryScheduledEvent(
        session_id="session",
        call_id=request.call_id,
        causation_id=failure.event_id,
        retry_at=receipt_time,
    )
    batch = (failure, retry)
    history = session.history
    with pytest.raises(ValueError):
        session.accept(*batch)
    assert session.history == history


@pytest.mark.contract
@pytest.mark.requirement("EVT-004", "EVT-005")
@pytest.mark.parametrize("fault", ["unknown-event"])
def test_process_records_require_defined_meaning_and_valid_values(
    make_session, start_model, receipt_time, fault
):
    """Given malformed or unknown process data, when accepted, then fail rather than ignore it."""
    request = ModelCallRequestEvent(session_id="session")
    session = make_session(request, start_model(request))
    with pytest.raises(ValueError):
        session.accept(Event(session_id="session"))


@pytest.mark.contract
@pytest.mark.requirement("EVT-001", "RUN-006", "CAL-004", "SES-004")
def test_limit_notification_roundtrips_without_completing_or_failing_a_call(tool_session):
    """Given a limit notification, when replayed, then preserve its notice and unchanged Call."""
    from duraagent.harness.domain import Session, TurnLimitReachedEvent

    session, request, start = tool_session
    before = session.accept(start)
    notice = TurnLimitReachedEvent(session_id="session", turn_id="turn", limit=1, operations=1)
    assert decode_event(encode_event(notice)) == notice
    recorded = Session.replay(before.accept(notice).history)
    assert recorded.history[-1] == notice
    assert recorded.calls == before.calls
    assert recorded.calls[request.call_id].result is None


@pytest.mark.contract
@pytest.mark.requirement("EVT-003", "CAL-004", "SES-004")
@pytest.mark.diagram("harness/domain/records.class:admission")
def test_report_event_records_receipt_without_final_completion(tool_session, receipt_time):
    """Given an admitted report, when replayed, then retain receipt without finalizing the Call."""
    from duraagent.harness.domain import Session, ToolReportedEvent

    session, request, start = tool_session
    session = session.accept(start)
    event = ToolReportedEvent(
        session_id="session",
        report=ToolResponse(
            session_id="session",
            call_id=request.call_id,
            result=7,
            received_at=receipt_time,
        ),
    )
    received = session.accept(event)
    assert received.history == (*session.history, event)
    assert received.call(request.call_id).status == "executing"
    assert received.call(request.call_id).result is None
    assert Session.replay(received.history).calls == received.calls
    assert session.calls[request.call_id].result is None
    finished = received.accept(event.report.final_result())
    assert finished.call(request.call_id).result.result == 7


@pytest.mark.contract
@pytest.mark.requirement("EVT-003", "CAL-004", "DEP-003")
@pytest.mark.diagram("harness/domain/records.class:admission")
def test_report_receipt_does_not_require_derived_work_to_be_finished(
    tool_session, start_model, finish_model, receipt_time
):
    """Given blocked work, when its report arrives, then record receipt without finalization."""
    from duraagent.harness.domain import ModelCallRequestEvent, ToolReportedEvent

    session, request, start = tool_session
    session = session.accept(start)
    local = session.derive_call(
        request.call_id,
        ModelCallRequestEvent(session_id="session", prompt="Inspect"),
        point="execution",
        key="inspect",
    )
    waiting = session.accept(local)
    report = ToolReportedEvent(
        session_id="session",
        report=ToolResponse(
            session_id="session",
            call_id=request.call_id,
            result=7,
            received_at=receipt_time,
        ),
    )
    received = waiting.accept(report)
    assert received.call(request.call_id).waiting
    assert received.call(request.call_id).result is None
    with pytest.raises(ValueError):
        received.accept(report.report.final_result())
    ready = received.accept(start_model(local), finish_model(local))
    completed = ready.accept(report.report.final_result())
    assert completed.call(request.call_id).result.result == 7
    assert sum(event.event_id == report.event_id for event in completed.history) == 1


@pytest.mark.contract
@pytest.mark.requirement("RUN-010", "CAL-005", "SES-004")
@pytest.mark.diagram("harness/execution/call-execution.activity:delivery")
def test_call_identity_is_durable_and_distinct_from_processing_attempts(make_session, tool_session):
    """Given model and tool starts, when replayed, then retain each Session-scoped Call identity."""
    from duraagent.harness.domain import CallStartedEvent, ModelCallRequestEvent, Session

    request = ModelCallRequestEvent(session_id="session")
    start = CallStartedEvent(session_id="session", call_id=request.call_id)
    model = Session.replay(make_session(request, start).history)
    session, tool, tool_start = tool_session
    tool_state = Session.replay(session.accept(tool_start).history)
    assert start.call_id and tool_start.call_id
    assert model.calls[request.call_id].start == start
    assert tool_state.calls[tool.call_id].start == tool_start
    assert start.call_id != tool_start.call_id
    another = CallStartedEvent(session_id="other", call_id=request.call_id)
    assert another.call_id == start.call_id
    assert another.session_id != start.session_id
    assert another.event_id != start.event_id


@pytest.mark.contract
@pytest.mark.requirement("PRO-002")
def test_metadata_is_not_execution_configuration(make_session):
    """Given equal execution choices, when annotation changes, then bindings still match."""
    binding = SessionBinding()
    config = SessionChoices(max_operations_per_run=4)
    first = make_session(binding=binding, config=config, metadata={"title": "first"})
    second = make_session(
        session_id="other", binding=binding, config=config, metadata={"title": "second"}
    )
    assert first.metadata != second.metadata
    assert first.binding.matches(second.binding)


@pytest.mark.contract
@pytest.mark.requirement("EVT-003", "SES-004", "SES-005", "MOD-001")
@pytest.mark.diagram(
    "harness/domain/session-progress.activity:input",
    "harness/domain/session-progress.activity:quiescence",
)
def test_external_input_schedules_model_call_and_preserves_replay_equivalence(
    make_session, start_model, finish_model
):
    """Given an external input event, when accepted, then schedule root model work until served."""
    from duraagent.harness.domain import ExternalInputEvent, Session

    base = make_session()
    assert base.quiescent and base.next_request() is None

    external = ExternalInputEvent(
        session_id="session",
        event_id="ext-1",
        source="timer",
        name="tick",
        value={"attempt": 1},
    )
    pending = base.accept(external)
    assert not pending.quiescent
    proposed = pending.next_request()
    assert isinstance(proposed, ModelCallRequestEvent) and proposed.origin is None

    replayed_pending = Session.replay(decode_event(encode_event(e)) for e in pending.history)
    assert not replayed_pending.quiescent
    assert isinstance(replayed_pending.next_request(), ModelCallRequestEvent)
    assert replayed_pending.history == pending.history

    served = pending.accept(
        proposed,
        start_model(proposed),
        finish_model(proposed, content="Handled tick"),
    )
    assert served.quiescent and served.next_request() is None and served.calls == {}
    replayed_served = Session.replay(decode_event(encode_event(e)) for e in served.history)
    assert replayed_served.quiescent and replayed_served.calls == {}
    assert replayed_served.history == served.history


@pytest.mark.contract
@pytest.mark.requirement("EVT-003", "SES-005", "MOD-001", "MOD-002")
@pytest.mark.diagram(
    "harness/domain/session-progress.activity:input",
    "harness/domain/session-progress.activity:quiescence",
)
def test_external_input_during_active_call_defers_quiescence_until_served(
    make_session, start_model, finish_model
):
    """Given external input after a committed request, then schedule a follow-up call."""
    from duraagent.harness.domain import ExternalInputEvent

    first_request = ModelCallRequestEvent(session_id="session")
    external = ExternalInputEvent(
        session_id="session",
        event_id="ext-2",
        source="webhook",
        name="deploy.done",
        value={"ok": True},
    )
    active = make_session(
        UserInputEvent(session_id="session", content="Start"),
        first_request,
        start_model(first_request),
        external,
    )
    assert active.next_request() == first_request
    after_first = active.accept(finish_model(first_request, content="Started"))
    assert not after_first.quiescent
    followup = after_first.next_request()
    assert isinstance(followup, ModelCallRequestEvent) and followup.origin is None
    assert followup.call_id != first_request.call_id

    settled = after_first.accept(
        followup,
        start_model(followup),
        finish_model(followup, content="Observed deploy"),
    )
    assert settled.quiescent and settled.calls == {}


@pytest.mark.contract
@pytest.mark.requirement("RUN-014", "SES-003", "SES-005")
@pytest.mark.diagram(
    "harness/execution/session-execution.activity:selection",
    "harness/execution/session-execution.activity:progress",
)
def test_concurrent_sibling_tool_calls_replay_and_join_before_next_model_call(
    make_session, start_model, finish_model, receipt_time
):
    """Given sibling tools completing out of order, then replay matches sequential join."""
    model_req = ModelCallRequestEvent(session_id="session")
    tc1 = ModelToolCall(tool_call_id="tc-1", name="read", arguments={"path": "a"})
    tc2 = ModelToolCall(tool_call_id="tc-2", name="read", arguments={"path": "b"})
    base = make_session(
        UserInputEvent(session_id="session", content="Read both"),
        model_req,
        start_model(model_req),
        finish_model(model_req, tool_calls=(tc1, tc2)),
    )
    req1 = base.calls[model_req.call_id].derive(
        ToolCallRequestEvent(session_id="session", name="read", arguments={"path": "a"}),
        point="result",
        key="tc-1",
    )
    req2 = base.calls[model_req.call_id].derive(
        ToolCallRequestEvent(session_id="session", name="read", arguments={"path": "b"}),
        point="result",
        key="tc-2",
    )
    start1 = CallStartedEvent(
        session_id="session", call_id=req1.call_id, result_spec=ToolResultSpec()
    )
    start2 = CallStartedEvent(
        session_id="session", call_id=req2.call_id, result_spec=ToolResultSpec()
    )
    res1 = ToolResultEvent(
        session_id="session",
        call_id=req1.call_id,
        outcome="failed",
        result="missing",
        received_at=receipt_time,
    )
    res2 = ToolResultEvent(
        session_id="session",
        call_id=req2.call_id,
        outcome="succeeded",
        result="B",
        received_at=receipt_time,
    )

    # Interleaved concurrent history: both accepted and started, tc-2 finishes before tc-1.
    partial = base.accept(req1, req2, start1, start2, res2)
    assert partial.calls[req2.call_id].finished
    assert not partial.calls[req1.call_id].finished
    with pytest.raises(ValueError):
        partial.accept(ModelCallRequestEvent(session_id="session"))

    concurrent = partial.accept(res1)
    next_model = concurrent.next_request()
    assert isinstance(next_model, ModelCallRequestEvent) and next_model.origin is None
    replayed_concurrent = Session.replay(decode_event(encode_event(e)) for e in concurrent.history)
    assert replayed_concurrent.history == concurrent.history
    assert replayed_concurrent.calls[req1.call_id].result is not None
    assert replayed_concurrent.calls[req1.call_id].result.outcome == "failed"
    assert replayed_concurrent.calls[req2.call_id].result is not None
    assert replayed_concurrent.calls[req2.call_id].result.outcome == "succeeded"

    # Legacy sequential history still replays cleanly and yields the same settled join state.
    sequential = base.accept(req1, start1, res1, req2, start2, res2)
    replayed_sequential = Session.replay(decode_event(encode_event(e)) for e in sequential.history)
    assert replayed_sequential.history == sequential.history
    assert isinstance(replayed_sequential.next_request(), ModelCallRequestEvent)
    assert len(replayed_sequential.calls) == len(replayed_concurrent.calls)


@pytest.mark.contract
@pytest.mark.requirement("RUN-014", "DEP-002", "SES-003")
@pytest.mark.diagram("harness/execution/session-execution.activity:suspend")
def test_sibling_tool_call_await_does_not_block_other_sibling_replay(
    make_session, start_model, finish_model, receipt_time
):
    """Given one sibling awaiting a derived call, then another sibling can settle independently."""
    binding = SessionBinding(
        interceptors=(
            InterceptorBinding(hook="tool_call", id="approval", version="1", phases=("before",)),
        )
    )
    model_req = ModelCallRequestEvent(session_id="session")
    tc1 = ModelToolCall(tool_call_id="tc-1", name="write", arguments={"path": "a"})
    tc2 = ModelToolCall(tool_call_id="tc-2", name="read", arguments={"path": "b"})
    base = make_session(
        UserInputEvent(session_id="session", content="Write and read"),
        model_req,
        start_model(model_req),
        finish_model(model_req, tool_calls=(tc1, tc2)),
        binding=binding,
    )
    req1 = base.calls[model_req.call_id].derive(
        ToolCallRequestEvent(session_id="session", name="write", arguments={"path": "a"}),
        point="result",
        key="tc-1",
    )
    req2 = base.calls[model_req.call_id].derive(
        ToolCallRequestEvent(session_id="session", name="read", arguments={"path": "b"}),
        point="result",
        key="tc-2",
    )
    accepted = base.accept(req1, req2)
    inquiry = accepted.calls[req1.call_id].derive(
        ToolCallRequestEvent(session_id="session", name="inquire", arguments={"prompt": "ok?"}),
        point="approval",
        key="approve-1",
    )
    mid = accepted.accept(
        inquiry,
        CallStartedEvent(
            session_id="session", call_id=inquiry.call_id, result_spec=ToolResultSpec()
        ),
        CallStartedEvent(session_id="session", call_id=req2.call_id, result_spec=ToolResultSpec()),
        ToolResultEvent(
            session_id="session", call_id=req2.call_id, result="B", received_at=receipt_time
        ),
    )
    assert mid.calls[req1.call_id].waiting
    assert mid.calls[req2.call_id].finished
    with pytest.raises(ValueError):
        mid.accept(ModelCallRequestEvent(session_id="session"))

    settled = mid.accept(
        ToolResultEvent(
            session_id="session",
            call_id=inquiry.call_id,
            result="approved",
            received_at=receipt_time,
        ),
        CallStartedEvent(session_id="session", call_id=req1.call_id, result_spec=ToolResultSpec()),
        ToolResultEvent(
            session_id="session",
            call_id=req1.call_id,
            result="written",
            received_at=receipt_time,
        ),
    )
    replayed = Session.replay(decode_event(encode_event(e)) for e in settled.history)
    assert replayed.history == settled.history
    assert isinstance(replayed.next_request(), ModelCallRequestEvent)
