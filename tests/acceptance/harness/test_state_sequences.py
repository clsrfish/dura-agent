"""Bounded event sequences checked against explicit, independent Call expectations."""

from dataclasses import dataclass, replace
from itertools import permutations, product

import pytest

from duraagent.harness.codec import decode_event, encode_event
from duraagent.harness.domain import (
    CallOrigin,
    CallStartedEvent,
    Event,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelToolCall,
    Session,
    ToolCallRequestEvent,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.extensions.api import InterceptorBinding, SessionBinding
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


pytestmark = pytest.mark.acceptance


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
