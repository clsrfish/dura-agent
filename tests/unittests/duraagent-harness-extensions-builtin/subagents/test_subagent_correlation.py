"""Unit tests for deterministic subagent correlation, status classification, and outcomes."""

from __future__ import annotations

import pytest

from duraagent.harness.domain import (
    CallAttemptFailedEvent,
    CallStartedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    Session,
    SessionCreatedEvent,
    UserInputEvent,
)
from duraagent.harness.extensions.builtin.subagents import (
    SUBAGENT_COMPLETED_EVENT_NAME,
    SUBAGENT_EVENT_SOURCE,
    SUBAGENT_FAILED_EVENT_NAME,
    SUBAGENT_METADATA_KEY,
    SubagentLink,
    SubagentStatus,
    build_outcome_event,
    classify_child_status,
    derive_child_session_id,
    derive_initial_message_event_id,
    derive_outcome_event_id,
    is_outcome_delivered,
    session_depth,
)
from duraagent.harness.runtime import Activation
from tests._support.spec import spec


def _activation(state: str) -> Activation:
    return Activation(state=state)


@spec(
    given="parent and call IDs",
    when="deriving IDs",
    then="results are stable and distinct",
)
def test_deterministic_identities_are_stable_and_distinct():
    child_a = derive_child_session_id("parent-1", "call-1")
    child_a_again = derive_child_session_id("parent-1", "call-1")
    child_b = derive_child_session_id("parent-1", "call-2")
    child_other_parent = derive_child_session_id("parent-2", "call-1")

    assert child_a == child_a_again
    assert child_a.startswith("subagent-")
    assert child_a != child_b
    assert child_a != child_other_parent

    assert derive_initial_message_event_id(child_a) == derive_initial_message_event_id(child_a)
    assert derive_initial_message_event_id(child_a) != derive_initial_message_event_id(child_b)

    assert derive_outcome_event_id("parent-1", child_a) == derive_outcome_event_id(
        "parent-1", child_a
    )
    assert derive_outcome_event_id("parent-1", child_a) != derive_outcome_event_id(
        "parent-1", child_b
    )


@spec(
    given="subagent link metadata",
    when="roundtripped",
    then="preserve link and compute depth",
)
def test_subagent_link_roundtrip_and_depth():
    link = SubagentLink(
        parent_session_id="parent-1",
        spawn_call_id="call-1",
        depth=2,
        name="researcher",
    )
    metadata = {SUBAGENT_METADATA_KEY: link.to_metadata()}
    assert SubagentLink.from_session_metadata(metadata) == link
    assert session_depth(metadata) == 2
    assert session_depth({}) == 0
    assert SubagentLink.from_session_metadata({SUBAGENT_METADATA_KEY: {"bad": True}}) is None


@spec(
    given="child lifecycle states",
    when="classified",
    then="return matching state and details",
)
def test_classify_child_status_covers_lifecycle_states():
    link = SubagentLink(parent_session_id="parent-1", spawn_call_id="call-1", depth=1, name="w")
    created = SessionCreatedEvent(
        session_id="child-1",
        metadata={SUBAGENT_METADATA_KEY: link.to_metadata()},
    )
    idle_session = Session.replay([created])

    assert (
        classify_child_status(idle_session, (), _activation("absent"), link=link).status == "idle"
    )
    assert (
        classify_child_status(idle_session, (), _activation("active"), link=link).status
        == "running"
    )
    assert (
        classify_child_status(
            idle_session,
            (UserInputEvent(session_id="child-1", content="go"),),
            _activation("idle"),
            link=link,
        ).status
        == "running"
    )

    req = ModelCallRequestEvent(session_id="child-1", call_id="m1")
    started = CallStartedEvent(session_id="child-1", call_id="m1")
    completed = Session.replay(
        [
            created,
            UserInputEvent(session_id="child-1", content="go"),
            req,
            started,
            ModelResultEvent(session_id="child-1", call_id="m1", content="done"),
        ]
    )
    done_status = classify_child_status(completed, (), _activation("idle"), link=link)
    assert done_status.status == "completed"
    assert done_status.output == "done"
    assert done_status.error is None

    failed_attempt = Session.replay(
        [
            created,
            UserInputEvent(session_id="child-1", content="go"),
            req,
            started,
            CallAttemptFailedEvent(session_id="child-1", call_id="m1", reason="provider crashed"),
        ]
    )
    failed_status = classify_child_status(failed_attempt, (), _activation("idle"), link=link)
    assert failed_status.status == "failed"
    assert failed_status.error == "provider crashed"


@spec(
    given="subagent statuses",
    when="building outcomes",
    then="emit events and check delivery",
)
def test_build_outcome_event_and_delivery_check():
    status = SubagentStatus(
        child_session_id="child-1",
        parent_session_id="parent-1",
        spawn_call_id="call-1",
        depth=1,
        name="worker",
        status="completed",
        output="result text",
    )
    event = build_outcome_event(status)
    assert event.session_id == "parent-1"
    assert event.source == SUBAGENT_EVENT_SOURCE
    assert event.name == SUBAGENT_COMPLETED_EVENT_NAME
    assert event.event_id == derive_outcome_event_id("parent-1", "child-1")
    assert event.value == status.to_json()

    failed = SubagentStatus(
        child_session_id="child-1",
        parent_session_id="parent-1",
        spawn_call_id="call-1",
        depth=1,
        status="failed",
        error="boom",
    )
    failed_event = build_outcome_event(failed)
    assert failed_event.name == SUBAGENT_FAILED_EVENT_NAME

    with pytest.raises(ValueError):
        build_outcome_event(
            SubagentStatus(
                child_session_id="child-1",
                parent_session_id="parent-1",
                spawn_call_id="call-1",
                depth=1,
                status="running",
            )
        )

    parent_created = SessionCreatedEvent(session_id="parent-1")
    parent_empty = Session.replay([parent_created])
    assert not is_outcome_delivered(parent_empty, (), outcome_event_id=event.event_id)
    assert is_outcome_delivered(parent_empty, (event,), outcome_event_id=event.event_id)
    parent_accepted = Session.replay([parent_created, event])
    assert is_outcome_delivered(parent_accepted, (), outcome_event_id=event.event_id)
