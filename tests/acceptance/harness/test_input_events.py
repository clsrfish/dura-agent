import pytest

from duraagent.harness.codec import decode_event, encode_event
from duraagent.harness.domain import ToolResponse, UserInputEvent
from duraagent.harness.runtime import ModelResponse

pytestmark = pytest.mark.acceptance


@pytest.fixture
def make_input_event():
    def create(kind, *, event_id="input"):
        if kind == "user":
            return UserInputEvent(session_id="session", event_id=event_id, content="Work")
        if kind == "resume":
            from duraagent.harness.domain import ResumeRequestedEvent

            return ResumeRequestedEvent(session_id="session", event_id=event_id)
        if kind == "model":
            from duraagent.harness.domain import ModelReportedEvent

            return ModelReportedEvent(
                session_id="session",
                event_id=event_id,
                report=ModelResponse(session_id="session", call_id="model", content="done"),
            )
        if kind == "tool":
            from duraagent.harness.domain import ToolReportedEvent

            return ToolReportedEvent(
                session_id="session",
                event_id=event_id,
                report=ToolResponse(
                    session_id="session",
                    call_id="tool",
                    result=7,
                ),
            )
        from duraagent.harness.domain import ExternalInputEvent

        assert kind == "external"
        return ExternalInputEvent(
            session_id="session",
            event_id=event_id,
            source="build-system",
            name="build.finished",
            value={"result": "passed"},
        )

    return create


@pytest.mark.requirement("EVT-001", "EVT-003")
@pytest.mark.terms("Event", "Input event")
@pytest.mark.diagram("harness/runtime/session-activation.sequence:admission")
@pytest.mark.parametrize("kind", ["user", "resume", "model", "tool", "external"])
def test_all_inputs_are_identified_serializable_events(make_input_event, kind):
    """Given any input kind, when serialized, then preserve its event identity and payload."""
    event = make_input_event(kind)
    assert event.session_id == "session" and event.event_id == "input"
    restored = decode_event(encode_event(event))
    assert restored == event
    assert restored.session_id == "session" and restored.event_id == "input"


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


@pytest.mark.requirement("EVT-002", "EVT-003")
@pytest.mark.parametrize("fault", ["source", "name", "payload"])
def test_external_input_requires_named_source_and_persistable_payload(fault):
    """Given malformed external input, when constructing its event, then reject it explicitly."""
    from duraagent.harness.domain import ExternalInputEvent

    fields = dict(session_id="session", source="builder", name="done", value={"code": 0})
    fields[{"source": "source", "name": "name", "payload": "value"}[fault]] = (
        float("nan") if fault == "payload" else ""
    )
    with pytest.raises(ValueError):
        ExternalInputEvent(**fields)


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
