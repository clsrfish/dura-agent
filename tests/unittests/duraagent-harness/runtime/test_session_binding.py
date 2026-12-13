"""Unit tests for event-sourced SessionBindingUpdatedEvent and historical binding replay."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from duraagent.harness.codec import decode_event, encode_event
from duraagent.harness.domain import (
    CallOrigin,
    CallStartedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelToolCall,
    Session,
    SessionBindingUpdatedEvent,
    SessionCreatedEvent,
    ToolCallRequestEvent,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.domain.value_objects import ToolResultSpec
from duraagent.harness.extensions.api import InterceptorBinding, SessionBinding, ToolDefinition
from tests._support.spec import spec


@spec(
    given="a binding update event",
    when="validated and encoded",
    then="valid bindings survive",
)
def test_session_binding_updated_event_validation_and_codec_roundtrip():
    with pytest.raises(ValueError, match="SessionBinding"):
        SessionBindingUpdatedEvent(session_id="s1", binding="not-a-binding")  # type: ignore[arg-type]

    binding = SessionBinding(
        tools=(ToolDefinition(name="search", description="Search", version="2"),),
        interceptors=(
            InterceptorBinding(
                hook="tool_call",
                id="approval",
                version="2",
                phases=("before",),
                config={"default_action": "allow"},
            ),
        ),
    )
    event = SessionBindingUpdatedEvent(session_id="s1", binding=binding)
    decoded = decode_event(encode_event(event))
    assert decoded == event


@spec(
    given="historical derivations recorded under earlier bindings",
    when="SessionBinding replays history",
    then="validate each derivation against the binding active when it was recorded",
)
def test_session_binding_replay_and_historical_binding_at_fidelity():
    binding_v1 = SessionBinding(
        interceptors=(
            InterceptorBinding(
                hook="tool_call",
                id="legacy_approval",
                version="1",
                phases=("before",),
                config={"mode": "strict"},
            ),
        ),
    )
    binding_v2 = SessionBinding(
        interceptors=(
            InterceptorBinding(
                hook="tool_call",
                id="modern_approval",
                version="2",
                phases=("before",),
                config={"mode": "declarative"},
            ),
        ),
    )

    created = SessionCreatedEvent(session_id="s1", binding=binding_v1)
    user1 = UserInputEvent(session_id="s1", content="run tool")
    m1_req = ModelCallRequestEvent(session_id="s1", call_id="m1")
    m1_start = CallStartedEvent(session_id="s1", call_id="m1", model=None)
    m1_res = ModelResultEvent(
        session_id="s1",
        call_id="m1",
        outcome="succeeded",
        content="",
        tool_calls=(ModelToolCall(tool_call_id="tc1", name="echo", arguments={"text": "hi"}),),
    )
    t1_req = ToolCallRequestEvent(
        session_id="s1",
        call_id="t1",
        name="echo",
        arguments={"text": "hi"},
        origin=CallOrigin(call_id="m1", status="completed", point="result", key="tc1"),
    )
    # Derived by legacy_approval before rebinding
    derived_v1 = ToolCallRequestEvent(
        session_id="s1",
        call_id="inq1",
        name="inquire",
        arguments={"q": "allow?"},
        origin=CallOrigin(call_id="t1", status="before", point="legacy_approval", key="k1"),
    )
    now = datetime.now(UTC)
    inq1_start = CallStartedEvent(session_id="s1", call_id="inq1", result_spec=ToolResultSpec())
    inq1_res = ToolResultEvent(
        session_id="s1", call_id="inq1", outcome="succeeded", result="allow", received_at=now
    )
    t1_start = CallStartedEvent(session_id="s1", call_id="t1", result_spec=ToolResultSpec())
    t1_res = ToolResultEvent(
        session_id="s1", call_id="t1", outcome="succeeded", result="hi", received_at=now
    )
    m2_req = ModelCallRequestEvent(session_id="s1", call_id="m2")
    m2_start = CallStartedEvent(session_id="s1", call_id="m2", model=None)
    m2_res = ModelResultEvent(session_id="s1", call_id="m2", outcome="succeeded", content="done")

    rebind = SessionBindingUpdatedEvent(session_id="s1", binding=binding_v2)

    # Turn 2 uses modern_approval after rebinding
    user2 = UserInputEvent(session_id="s1", content="run again")
    m3_req = ModelCallRequestEvent(session_id="s1", call_id="m3")
    m3_start = CallStartedEvent(session_id="s1", call_id="m3", model=None)
    m3_res = ModelResultEvent(
        session_id="s1",
        call_id="m3",
        outcome="succeeded",
        content="",
        tool_calls=(ModelToolCall(tool_call_id="tc2", name="echo", arguments={"text": "bye"}),),
    )
    t2_req = ToolCallRequestEvent(
        session_id="s1",
        call_id="t2",
        name="echo",
        arguments={"text": "bye"},
        origin=CallOrigin(call_id="m3", status="completed", point="result", key="tc2"),
    )
    derived_v2 = ToolCallRequestEvent(
        session_id="s1",
        call_id="inq2",
        name="inquire",
        arguments={"q": "allow?"},
        origin=CallOrigin(call_id="t2", status="before", point="modern_approval", key="k2"),
    )

    session = Session.replay(
        (
            created,
            user1,
            m1_req,
            m1_start,
            m1_res,
            t1_req,
            derived_v1,
            inq1_start,
            inq1_res,
            t1_start,
            t1_res,
            m2_req,
            m2_start,
            m2_res,
            rebind,
            user2,
            m3_req,
            m3_start,
            m3_res,
            t2_req,
            derived_v2,
        )
    )
    assert session.binding == binding_v2
    assert session.binding_at(derived_v1.event_id) == binding_v1
    assert session.binding_at(derived_v2.event_id) == binding_v2

    # Old interceptor is no longer valid after rebinding
    stale_origin = ToolCallRequestEvent(
        session_id="s1",
        call_id="inq_stale",
        name="inquire",
        arguments={"q": "allow?"},
        origin=CallOrigin(call_id="t2", status="before", point="legacy_approval", key="k3"),
    )
    with pytest.raises(ValueError, match="not bound"):
        session.accept(stale_origin)


@spec(
    given="active or pending calls",
    when="rebinding",
    then="only a settled session accepts it",
)
def test_session_binding_update_requires_settled_calls():
    binding_v1 = SessionBinding()
    binding_v2 = SessionBinding(tools=(ToolDefinition(name="search", description="Search"),))
    created = SessionCreatedEvent(session_id="s1", binding=binding_v1)
    user = UserInputEvent(session_id="s1", content="hello")
    m1_req = ModelCallRequestEvent(session_id="s1", call_id="m1")
    m1_start = CallStartedEvent(session_id="s1", call_id="m1", model=None)

    # Unfinished call blocks rebinding
    active = Session.replay((created, user, m1_req, m1_start))
    with pytest.raises(ValueError, match="settled"):
        active.accept(SessionBindingUpdatedEvent(session_id="s1", binding=binding_v2))

    # Unaccepted model tool call also blocks rebinding
    m1_res_with_tool = ModelResultEvent(
        session_id="s1",
        call_id="m1",
        outcome="succeeded",
        content="",
        tool_calls=(ModelToolCall(tool_call_id="tc1", name="search", arguments={}),),
    )
    pending_tool = active.accept(m1_res_with_tool)
    with pytest.raises(ValueError, match="settled"):
        pending_tool.accept(SessionBindingUpdatedEvent(session_id="s1", binding=binding_v2))

    # Settled session accepts rebinding cleanly
    m1_res_plain = ModelResultEvent(
        session_id="s1", call_id="m1", outcome="succeeded", content="ok"
    )
    settled = active.accept(m1_res_plain)
    rebound = settled.accept(SessionBindingUpdatedEvent(session_id="s1", binding=binding_v2))
    assert rebound.binding == binding_v2
