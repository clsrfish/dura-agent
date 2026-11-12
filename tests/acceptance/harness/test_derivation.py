"""Derived work preserves its identity, recipient and blocking behavior."""

import pytest

from duraagent.harness.domain import (
    CallStartedEvent,
    ModelCallRequestEvent,
    ModelToolCall,
    Session,
    ToolCallRequestEvent,
    ToolResponse,
    ToolResultEvent,
)
from duraagent.harness.extensions.api import InterceptorBinding, SessionBinding
from duraagent.harness.runtime import ToolResultSpec

pytestmark = pytest.mark.acceptance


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


@pytest.mark.requirement("DEP-001", "DEP-004")
@pytest.mark.parametrize("fault", ["unknown", "foreign", "self", "blank-key", "unknown-point"])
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
                call_id="missing"
                if fault == "unknown"
                else ("derived" if fault == "self" else source.call_id),
                status="before",
                point="unbound" if fault == "unknown-point" else "policy",
                key=" " if fault == "blank-key" else "check",
            ),
        )
        session.accept(request)
    assert len(session.calls) == 1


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


@pytest.mark.requirement("CAL-001", "CAL-004", "CAL-005")
@pytest.mark.diagram(
    "harness/domain/call.state:request",
    "harness/domain/call.state:final",
    "harness/execution/call-execution.activity:delivery",
)
def test_completed_status_requires_a_final_result(policy_session, finish_model):
    """Given a started Call, when a result is accepted, then and only then it is completed."""
    from duraagent.harness.domain import CallStartedEvent

    session, source = policy_session
    request = session.derive_call(
        source.call_id,
        ModelCallRequestEvent(session_id="session", prompt="Inspect"),
        point="policy",
        key="inspect",
    )
    session = session.accept(request)
    assert session.calls[request.call_id].status == "before"
    session = session.accept(CallStartedEvent(session_id="session", call_id=request.call_id))
    assert session.calls[request.call_id].status == "executing"
    assert session.calls[request.call_id].result is None
    result = finish_model(request)
    session = Session.replay(session.accept(result).history)
    assert session.calls[request.call_id].status == "completed"
    assert session.calls[request.call_id].result == result
    with pytest.raises(ValueError):
        session.accept(finish_model(request))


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
