"""Aggregate-owned relationships and failure of a source with outstanding work."""

from dataclasses import replace

import pytest

from duraagent.harness.domain import (
    CallStartedEvent,
    ContributedEvent,
    ModelCall,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelToolCall,
    Session,
    ToolCall,
    ToolCallRequestEvent,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.extensions.api import InterceptorBinding, SessionBinding
from duraagent.harness.runtime import ToolResultSpec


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


@pytest.mark.spec("CAL-001", "SES-004", "DEP-002", "DEP-003")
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
    family = ModelCall if kind == "model" else ToolCall
    assert isinstance(call, family)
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


@pytest.mark.spec("SES-002", "SES-004", "CAL-005", "DEP-003", "DEP-006")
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
    with pytest.raises(ValueError, match="started derived work"):
        session.failure_results(source.call_id, "Rejected")
    prefix = UserInputEvent(session_id="session", content="Must not commit")
    for batch in (
        (failure,),
        (prefix, failure),
        (failure, result(derived, cause=failure.event_id)),
        (failure, completion),
    ):
        with pytest.raises(ValueError, match="started derived work"):
            session.accept(*batch)
        with pytest.raises(ValueError, match="started derived work"):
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


@pytest.mark.spec("SES-002", "DEP-003", "DEP-006")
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
    with pytest.raises(ValueError, match="same batch"):
        session.accept(failure, result(intermediate, cause=failure.event_id))
    assert session.history == history
    session = session.accept(start(leaf))
    history = session.history
    with pytest.raises(ValueError, match="started derived work"):
        session.failure_results(source.call_id, "Rejected")
    with pytest.raises(ValueError, match="started derived work"):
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


@pytest.mark.spec("SES-002", "DEP-002", "DEP-003", "DEP-006", "CAL-005")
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
        with pytest.raises(ValueError, match="unaccepted model tool calls"):
            session.failure_results(source.call_id, "Rejected")
        with pytest.raises(ValueError, match="unaccepted model tool calls"):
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
    with pytest.raises(ValueError, match="started derived work"):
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


@pytest.mark.spec("DEP-006", "SES-002", "SES-004")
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
    with pytest.raises(ValueError, match="same batch"):
        session.accept(*failures[:-1])
    assert session.history == history
    finished = session.accept(*failures)
    assert local_result in finished.history
    assert tool in finished.history and tool.origin.call_id == local.call_id
    assert finished.history[-len(failures) :] == failures
    with pytest.raises(ValueError):
        finished.failure_results(root.call_id, "Again")
