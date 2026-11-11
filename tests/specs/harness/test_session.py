from contextlib import suppress

import pytest

from duraagent.harness.codec import decode_event, encode_event
from duraagent.harness.domain import (
    ContributedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelToolCall,
    Session,
    SessionChoices,
    SessionCreatedEvent,
    ToolCallRequestEvent,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.extensions.api import SessionBinding, ToolDefinition
from duraagent.harness.runtime import prepare_model_input


@pytest.mark.spec("SES-001")
@pytest.mark.parametrize("history", [(), (UserInputEvent(session_id="s", content="hello"),)])
def test_session_cannot_exist_without_its_creation_event(history):
    """Given no creation event, when a Session is constructed, then construction fails."""
    with pytest.raises(ValueError):
        Session.replay(history)


@pytest.mark.spec("SES-001")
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


@pytest.mark.spec("EVT-001", "SES-002")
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


@pytest.mark.spec("EVT-002", "SES-001")
@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
def test_creation_revalidates_copied_metadata_before_accepting_history(number, altered):
    """Given mutated creation metadata, when replay begins, then nonfinite data is rejected."""
    creation = SessionCreatedEvent(
        session_id="session",
        config=SessionChoices(max_operations_per_run=4),
        metadata={"nested": [0]},
    )
    creation = altered(creation, {"metadata": {"nested": [0, number]}})
    with pytest.raises(ValueError):
        Session.replay((creation,))


@pytest.mark.spec("EVT-002", "SES-002", "SES-004")
@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("kind", ["extension", "model-output"])
def test_transitions_revalidate_copied_payloads_before_accepting_events(
    policy_session, start_model, number, kind, altered
):
    """Given mutated candidate data, when applied or replayed, then no invalid event is accepted."""
    session, request = policy_session
    if kind == "extension":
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
        event = altered(event, {"value": {"nested": [0, number]}})
    else:
        session = session.accept(start_model(request))
        event = ModelResultEvent(
            session_id="session",
            call_id=request.call_id,
            content="",
            tool_calls=(
                ModelToolCall(tool_call_id="read", name="read", arguments={"nested": [0]}),
            ),
        )
        proposal = altered(event.tool_calls[0], {"arguments": {"nested": [0, number]}})
        event = altered(event, {"tool_calls": (proposal,)})
    before = session.history
    with pytest.raises(ValueError):
        session.accept(event)
    with pytest.raises(ValueError):
        Session.replay((*before, event))
    assert session.history == before
    assert session.calls[request.call_id].result is None


@pytest.mark.spec("CAL-004", "SES-002", "SES-004")
def test_transitions_revalidate_copied_model_outcomes(
    make_session, start_model, finish_model, altered
):
    """Given an inconsistent copied result, when applied or replayed, then it cannot finish."""
    request = ModelCallRequestEvent(session_id="session")
    session = make_session(request, start_model(request))
    invalid = altered(finish_model(request), {"content": None})
    before = session.history
    with pytest.raises(ValueError):
        session.accept(invalid)
    with pytest.raises(ValueError):
        Session.replay((*before, invalid))
    assert session.history == before
    assert session.calls[request.call_id].result is None


@pytest.mark.spec("SES-003")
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


@pytest.mark.spec("SES-003")
@pytest.mark.parametrize("view", ["history", "call", "model-result"])
def test_tool_input_views_cannot_rewrite_committed_work(tool_session, view):
    """Given recorded tool input, when a public view is edited, then the original work is intact."""
    session, request, _ = tool_session
    before = session.history
    if view == "history":
        arguments = session.history[-1].arguments
    elif view == "call":
        arguments = session.calls[request.call_id].request.arguments
    else:
        arguments = session.call(request.origin.call_id).result.tool_calls[0].arguments
    with suppress(TypeError):
        arguments["key"] = "changed"
    assert session.history == before
    assert session.calls[request.call_id].request.arguments == {"key": "a"}


@pytest.mark.spec("SES-004")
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


@pytest.mark.spec("SES-001", "CAL-001", "CAL-002", "MOD-001")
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


@pytest.mark.spec("CAL-001", "CAL-002", "MOD-002")
@pytest.mark.terms("Model tool call", "Call request")
@pytest.mark.diagram(
    "harness/domain/records.class:proposal",
    "harness/domain/records.class:request",
    "harness/domain/session-progress.activity:proposals",
)
def test_tool_call_identity_is_scoped_to_its_model_response(
    make_session, start_model, finish_model, altered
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
                session.accept(altered(requested, {"call_id": calls[0].call_id}))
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
                altered(requested, {"event_id": f"duplicate-{index}", "call_id": f"extra-{index}"})
            )
        calls.append(requested)
    assert calls[0].call_id != calls[1].call_id
    continuation = session.next_request()
    session = session.accept(continuation)
    prepared = prepare_model_input(continuation, session, ())
    assert len([event for event in prepared.events if isinstance(event, ToolResultEvent)]) == 2


@pytest.mark.spec("CAL-002", "MOD-002")
@pytest.mark.diagram("harness/domain/session-progress.activity:proposals")
def test_root_model_request_cannot_skip_unaccepted_model_tool_calls(tool_session):
    """Given outstanding proposals, when starting another model Call, then reject lost tool work."""
    requested, _, _ = tool_session
    proposed = Session.replay(requested.history[:-1])
    with pytest.raises(ValueError):
        proposed.accept(ModelCallRequestEvent(session_id="session"))
    assert isinstance(proposed.next_request(), ToolCallRequestEvent)


@pytest.mark.spec("SES-003", "SES-004", "SES-005", "CAL-001")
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


@pytest.mark.spec("SES-003", "SES-004", "SES-005", "DEP-003")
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


@pytest.mark.spec("CAL-003", "CAL-005")
def test_success_cannot_skip_model_execution_start(make_session, finish_model):
    """Given an unstarted model Call, when success is claimed, then require a start fact."""
    request = ModelCallRequestEvent(session_id="session")
    session = make_session(request)
    with pytest.raises(ValueError):
        session.accept(finish_model(request))
    assert session.call(request.call_id).status == "before"
