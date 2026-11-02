from dataclasses import FrozenInstanceError, fields
from datetime import UTC, datetime

import pytest

from dura_agent.core.session.agent_session import AgentSession
from dura_agent.core.session.call import Call
from dura_agent.core.session.events import (
    ExtensionEvent,
    ModelCallAwaitingEvent,
    ModelCallFinishedEvent,
    ModelCallRequestedEvent,
    SessionStartedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    ToolCallRequestedEvent,
)
from dura_agent.core.session.models import AgentSessionConfig, InterceptorBinding, SessionBinding
from dura_agent.core.tools import ToolDispatch


def test_call_owns_lifecycle_rules_without_storing_status_or_results():
    requested = ModelCallRequestedEvent(session_id="session")
    call = Call(requested, (requested,))
    assert {field.name for field in fields(Call)} == {"requested", "history"}
    assert call.requested_event_index == 0 and call.events == (requested,)
    assert call.status == "pending" and not call.finished and not call.blocked
    assert call.result is call.dependency_wait is call.pending_dispatch is call.parent is None
    result = ModelCallFinishedEvent(
        session_id="session", operation_id=requested.operation_id, content="Done"
    )
    call.validate_fact(result)
    assert call.history == (requested,) and call.result is None
    completed = Call(requested, (*call.history, result))
    assert completed.finished and completed.status == "completed"
    assert completed.outcome == "succeeded" and completed.model_result == result
    assert completed.tool_result is completed.dependency_wait is None
    assert completed.dependencies == ()
    with pytest.raises(FrozenInstanceError):
        completed.requested = requested
    with pytest.raises(ValueError, match="already completed"):
        completed.validate_fact(result.model_copy(update={"event_id": "duplicate"}))
    with pytest.raises(ValueError, match="lifecycle"):
        call.validate_fact(requested)
    with pytest.raises(ValueError, match="committed request"):
        Call(requested, ())
    with pytest.raises(ValueError, match="different Session"):
        Call(requested, (requested, result.model_copy(update={"session_id": "foreign"})))


def test_call_binds_tool_dispatch_and_receipt_to_the_original_input():
    requested = ToolCallRequestedEvent(session_id="session", name="lookup")
    call = Call(requested, (requested,))
    dispatch = ToolCallDispatchedEvent(
        session_id="session",
        tool_call_id=requested.operation_id,
        tool_name=requested.name,
        tool_version="1",
        operation_fingerprint=requested.fingerprint,
        request=ToolDispatch(arguments={}, result_schema={"type": "integer"}),
    )
    call.validate_fact(dispatch)
    dispatched = Call(requested, (requested, dispatch))
    assert dispatched.pending_dispatch == dispatch and dispatched.result is None
    with pytest.raises(ValueError, match="different operation input"):
        call.validate_fact(dispatch.model_copy(update={"operation_fingerprint": "wrong"}))
    with pytest.raises(ValueError, match="tool operation"):
        dispatched.validate_fact(dispatch)
    result = ToolCallFinishedEvent(
        session_id="session",
        tool_call_id=requested.operation_id,
        request_id=dispatch.request.request_id,
        received_at=datetime.now(UTC),
        outcome="succeeded",
        result=7,
    )
    dispatched.validate_fact(result)
    completed = Call(requested, (requested, dispatch, result))
    assert completed.tool_result == result and completed.pending_dispatch is None
    for changes in ({"tool_call_id": "foreign"}, {"session_id": "foreign"}):
        with pytest.raises(ValueError, match="does not belong"):
            dispatched.validate_fact(result.model_copy(update=changes))
    with pytest.raises(ValueError, match="pending dispatch"):
        dispatched.validate_fact(result.model_copy(update={"request_id": "wrong"}))
    with pytest.raises(ValueError, match="uncertain receipt"):
        dispatched.validate_fact(result.model_copy(update={"outcome": "unknown"}))


def test_confirmation_is_an_event_owned_wait_not_a_separate_call_state():
    requested = ModelCallRequestedEvent(session_id="session")
    wait = ModelCallAwaitingEvent(
        session_id="session",
        operation_id=requested.operation_id,
        operation_fingerprint=requested.fingerprint,
        dependencies=(requested.event_id,),
        error="Confirm result",
    )
    call = Call(requested, (requested, wait))
    assert call.status == "blocked" and call.failure == wait
    assert call.dependency_wait == wait and call.dependencies == (requested,)
    with pytest.raises(ValueError, match="final result"):
        call.validate_fact(wait)
    result = ModelCallFinishedEvent(
        session_id="session", operation_id=requested.operation_id, content="Confirmed"
    )
    call.validate_fact(result)
    completed = Call(requested, (requested, wait, result))
    assert not completed.blocked and completed.dependency_wait is None
    assert completed.failure == wait and completed.dependencies == ()


@pytest.mark.parametrize(
    "changes",
    [
        {"dependencies": ("other-request",)},
        {"source_id": "policy"},
        {"dependencies": ("first", "second")},
    ],
)
def test_call_owns_final_confirmation_constraints_even_for_unvalidated_events(changes):
    requested = ModelCallRequestedEvent(session_id="session")
    call = Call(requested, (requested,))
    wait = ModelCallAwaitingEvent(
        session_id="session",
        operation_id=requested.operation_id,
        operation_fingerprint=requested.fingerprint,
        dependencies=(requested.event_id,),
        error="Confirm result",
    ).model_copy(update=changes)
    with pytest.raises(ValueError, match="final-result wait"):
        call.validate_fact(wait)
    assert call.history == (requested,) and call.dependency_wait is None


def test_call_assigns_child_ownership_without_replacing_proposed_input():
    parent = ToolCallRequestedEvent(
        session_id="session", name="deploy", correlation_id="interaction"
    )
    call = Call(parent, (parent,))
    proposed = ToolCallRequestedEvent(
        session_id="session", name="ask_user", arguments={"prompt": "Allow?"}
    )
    child = call.request_child(proposed, key="permission", source_id="approval")
    assert child.event_id == proposed.event_id and child.fingerprint == proposed.fingerprint
    assert child.parent_event_id == parent.event_id and child.child_key == "permission"
    assert child.source_id == "approval" and child.correlation_id == "interaction"
    child.arguments["prompt"] = "Changed"
    assert proposed.arguments == {"prompt": "Allow?"}
    assert proposed.parent_event_id is None and call.children == ()
    for changed in (proposed.model_copy(update={"session_id": "foreign"}),):
        with pytest.raises(ValueError, match="different Session"):
            call.request_child(changed, key="permission")
    with pytest.raises(ValueError, match="does not belong"):
        call.validate_child_request(proposed)


@pytest.mark.parametrize("kind", ["model", "tool"])
def test_call_cannot_execute_while_its_children_are_unfinished(kind):
    root = (
        ModelCallRequestedEvent(session_id="session")
        if kind == "model"
        else ToolCallRequestedEvent(session_id="session", name="deploy")
    )
    child = ModelCallRequestedEvent(
        session_id="session", parent_event_id=root.event_id, child_key="prepare"
    )
    call = Call(root, (root, child))
    execute = (
        ModelCallFinishedEvent(session_id="session", operation_id=root.operation_id, content="Done")
        if kind == "model"
        else ToolCallDispatchedEvent(
            session_id="session",
            tool_call_id=root.operation_id,
            tool_name=root.name,
            tool_version="1",
            operation_fingerprint=root.fingerprint,
            request=ToolDispatch(arguments={}),
        )
    )
    with pytest.raises(ValueError, match="pending child"):
        call.validate_fact(execute)
    completion = ModelCallFinishedEvent(
        session_id="session", operation_id=child.operation_id, content="Prepared"
    )
    Call(root, (*call.history, completion)).validate_fact(execute)


@pytest.mark.parametrize("hook", ["same", "different"])
def test_recursion_is_a_domain_rule_for_child_requests_and_replayed_facts(hook):
    root = ToolCallRequestedEvent(session_id="session", name="root")
    first = (
        ToolCallRequestedEvent(session_id="session", name="child")
        if hook == "same"
        else ModelCallRequestedEvent(session_id="session")
    ).model_copy(
        update={
            "parent_event_id": root.event_id,
            "child_key": "check",
            "source_id": "policy",
        }
    )
    from dura_agent.core.session.events import ToolCallAwaitingEvent

    session = AgentSession.from_history(
        (
            SessionStartedEvent(
                session_id="session",
                config=AgentSessionConfig(max_operations_per_run=10),
                binding=SessionBinding(
                    interceptors=tuple(
                        InterceptorBinding(hook=kind, id="policy", version="1", phases=("before",))
                        for kind in ("model_call", "tool_call")
                    )
                ),
            ),
            root,
            first,
            ToolCallAwaitingEvent(
                session_id="session",
                operation_id=root.operation_id,
                operation_fingerprint=root.fingerprint,
                dependencies=(first.event_id,),
            ),
        )
    )
    call = session.calls[first.operation_id]
    proposed = ToolCallRequestedEvent(session_id="session", name="another")
    persisted = proposed.model_copy(
        update={
            "parent_event_id": first.event_id,
            "child_key": "check",
            "source_id": "policy",
        }
    )
    before = session.history
    if hook == "same":
        for action in (
            lambda: call.request_child(proposed, key="check", source_id="policy"),
            lambda: session.apply(persisted),
            lambda: AgentSession.from_history((*before, persisted)),
        ):
            with pytest.raises(ValueError, match="recursive interceptor"):
                action()
        assert session.history == before
    else:
        assert call.request_child(proposed, key="check", source_id="policy") == persisted
        assert session.apply(persisted).calls[persisted.operation_id].parent.requested == first


@pytest.mark.parametrize("order", ["reply-first", "children-first"])
def test_session_selects_calls_by_unresolved_dependencies_without_a_suspended_stack(order):
    root = ModelCallRequestedEvent(session_id="session", operation_id="root")
    check = ExtensionEvent(
        session_id="session",
        operation_id=root.operation_id,
        source_id="policy",
        source_version="1",
        hook="model_call",
        phase="interception",
        name="check",
        value=None,
        reply_name="checked",
        reply_version=1,
    )
    first = ModelCallRequestedEvent(
        session_id="session",
        operation_id="first",
        parent_event_id=root.event_id,
        child_key="first",
        source_id="policy",
    )
    second = ModelCallRequestedEvent(
        session_id="session",
        operation_id="second",
        parent_event_id=root.event_id,
        child_key="second",
        source_id="policy",
        dependencies=(first.event_id,),
    )
    wait = ModelCallAwaitingEvent(
        session_id="session",
        operation_id=root.operation_id,
        source_id="policy",
        operation_fingerprint=root.fingerprint,
        dependencies=(check.event_id, second.event_id),
    )
    session = AgentSession.from_history(
        (
            SessionStartedEvent(
                session_id="session",
                config=AgentSessionConfig(max_operations_per_run=10),
                binding=SessionBinding(
                    interceptors=(
                        InterceptorBinding(
                            hook="model_call", id="policy", version="1", phases=("before",)
                        ),
                    )
                ),
            ),
            root,
            check,
            first,
            second,
            wait,
        )
    )
    snapshot = session.calls["root"]
    assert session.active_call.requested == first
    assert session.calls["first"].parent.requested == root
    assert session.pending_event_requests == (check,)
    if order == "reply-first":
        session = session.apply(check.reply("checked", True))
        assert session.active_call.requested == first
    session = session.apply(
        ModelCallFinishedEvent(session_id="session", operation_id=first.operation_id, content="One")
    )
    assert session.active_call.requested == second
    assert session.calls["second"].dependencies == ()
    session = session.apply(
        ModelCallFinishedEvent(
            session_id="session", operation_id=second.operation_id, content="Two"
        )
    )
    assert session.active_call.requested == root
    if order == "children-first":
        assert session.active_call.dependencies == (check,)
        session = session.apply(check.reply("checked", True))
    assert session.active_call.dependency_wait is None and session.active_call.dependencies == ()
    assert snapshot.dependency_wait == wait and len(snapshot.dependencies) == 2
    session = session.apply(
        ModelCallFinishedEvent(session_id="session", operation_id=root.operation_id, content="Done")
    )
    restored = AgentSession.from_history(session.history)
    assert restored.calls == session.calls
    assert restored.active_call is None and restored.pending_requests == ()
    assert set(vars(session)) == {"_history"}
    assert not hasattr(AgentSession, "_project")
