import pytest

from duraagent.harness.codec import decode_event, encode_event
from duraagent.harness.domain import Event, ToolReceipt, UserInputEvent
from duraagent.harness.runtime import ModelResponse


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
                report=ToolReceipt(
                    session_id="session",
                    call_id="tool",
                    assignment_id="assignment",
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


@pytest.mark.spec("EVT-001", "EVT-003")
@pytest.mark.terms("Event", "Input event")
@pytest.mark.diagram("harness/runtime/session-activation.sequence:admission")
@pytest.mark.parametrize("kind", ["user", "resume", "model", "tool", "external"])
def test_all_inputs_are_identified_serializable_events(make_input_event, kind):
    """Given any input kind, when serialized, then preserve its event identity and payload."""
    event = make_input_event(kind)
    assert isinstance(event, Event)
    assert event.session_id == "session" and event.event_id == "input"
    restored = decode_event(encode_event(event))
    assert type(restored) is type(event) and restored == event


@pytest.mark.spec("EVT-001", "RUN-006", "CAL-004", "SES-004")
def test_limit_notification_roundtrips_without_completing_or_failing_a_call(tool_session):
    """Given a limit notification, when replayed, then preserve its notice and unchanged Call."""
    from duraagent.harness.domain import Session, TurnLimitReachedEvent

    session, request, assignment = tool_session
    before = session.accept(assignment)
    notice = TurnLimitReachedEvent(session_id="session", turn_id="turn", limit=1, operations=1)
    assert decode_event(encode_event(notice)) == notice
    recorded = Session.replay(before.accept(notice).history)
    assert recorded.history[-1] == notice
    assert recorded.calls == before.calls
    assert recorded.calls[request.call_id].result is None


@pytest.mark.spec("EVT-003", "CAL-004")
def test_report_event_is_not_itself_a_final_result(tool_session):
    """Given a report event, when applied directly, then reject bypassing result validation."""
    from duraagent.harness.domain import ToolReportedEvent

    session, request, assignment = tool_session
    session = session.accept(assignment)
    event = ToolReportedEvent(
        session_id="session",
        report=ToolReceipt(
            session_id="session",
            call_id=request.call_id,
            assignment_id=assignment.event_id,
            result=7,
        ),
    )
    with pytest.raises(ValueError):
        session.accept(event)
    assert session.calls[request.call_id].result is None


@pytest.mark.spec("EVT-002", "EVT-003")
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


@pytest.mark.spec("RUN-010", "CAL-005", "SES-004")
@pytest.mark.diagram("harness/execution/call-execution.activity:delivery")
def test_execution_identity_is_durable_and_distinct_from_processing_attempts(
    make_session, tool_session
):
    """Given model and tool starts, when replayed, then retain distinct execution identities."""
    from duraagent.harness.domain import CallStartedEvent, ModelCallRequestEvent, Session

    request = ModelCallRequestEvent(session_id="session")
    start = CallStartedEvent(session_id="session", call_id=request.call_id)
    model = Session.replay(make_session(request, start).history)
    session, tool, assignment = tool_session
    tool_state = Session.replay(session.accept(assignment).history)
    assert start.execution_id and assignment.execution_id
    assert model.calls[request.call_id].execution_id == start.execution_id
    assert tool_state.calls[tool.call_id].execution_id == assignment.execution_id
    assert start.execution_id != assignment.execution_id
    another = CallStartedEvent(session_id="other", call_id=request.call_id)
    assert another.execution_id != start.execution_id
