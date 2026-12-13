"""Unit tests for event-sourced SessionConfigUpdatedEvent and historical config replay."""

from __future__ import annotations

import pytest

from duraagent.harness.codec import decode_event, encode_event
from duraagent.harness.domain import (
    CallStartedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelSettings,
    Session,
    SessionChoices,
    SessionConfigUpdatedEvent,
    SessionCreatedEvent,
    UserInputEvent,
)
from duraagent.harness.runtime import prepare_model_context
from tests._support.spec import spec


@spec(
    given="a config update event",
    when="validated and round-tripped",
    then="valid updates survive",
)
def test_session_config_updated_event_validation_and_codec_roundtrip():
    with pytest.raises(ValueError, match="at least one"):
        SessionConfigUpdatedEvent(session_id="s1")

    with pytest.raises(ValueError, match="positive integer"):
        SessionConfigUpdatedEvent(session_id="s1", max_operations_per_run=0)

    event = SessionConfigUpdatedEvent(
        session_id="s1",
        model=ModelSettings(
            name="p/v/m2",
            reasoning_effort="high",
            context_window_tokens=64000,
        ),
        max_operations_per_run=12,
    )
    decoded = decode_event(encode_event(event))
    assert decoded == event


@spec(
    given="a mid-session config update",
    when="replayed",
    then="calls keep historical config",
)
def test_session_config_replay_and_historical_config_at_fidelity():
    initial_model = ModelSettings(name="p/v/m1", reasoning_effort="low")
    updated_model = ModelSettings(
        name="p/v/m2",
        reasoning_effort="high",
        context_window_tokens=128000,
    )
    created = SessionCreatedEvent(
        session_id="s1",
        config=SessionChoices(
            system_prompt="You are helpful.",
            model=initial_model,
            max_operations_per_run=5,
        ),
    )
    user_input = UserInputEvent(session_id="s1", content="hello")
    call_req = ModelCallRequestEvent(session_id="s1", call_id="c1")
    call_start = CallStartedEvent(session_id="s1", call_id="c1", model=None)
    config_update = SessionConfigUpdatedEvent(
        session_id="s1",
        model=updated_model,
        max_operations_per_run=20,
    )
    call_res = ModelResultEvent(session_id="s1", call_id="c1", outcome="succeeded", content="hi")
    next_req = ModelCallRequestEvent(session_id="s1", call_id="c2")
    next_start = CallStartedEvent(session_id="s1", call_id="c2", model=None)

    session_inflight = Session.replay((created, user_input, call_req, call_start, config_update))
    assert session_inflight.config.model == updated_model
    assert session_inflight.config.max_operations_per_run == 20
    assert session_inflight.config.system_prompt == "You are helpful."

    # Earlier call started before config_update must still resolve initial_model (even on retry)
    assert session_inflight.config_at(call_start.event_id).model == initial_model
    assert session_inflight.config_at(call_start.event_id).max_operations_per_run == 5
    c1_input = prepare_model_context(call_req, session_inflight, ())
    assert c1_input.model == initial_model

    # Subsequent call started after config_update resolves updated_model
    session_next = Session.replay(
        (created, user_input, call_req, call_start, config_update, call_res, next_req, next_start)
    )
    assert session_next.config_at(next_start.event_id).model == updated_model
    assert session_next.config_at(next_start.event_id).max_operations_per_run == 20
    c2_input = prepare_model_context(next_req, session_next, ())
    assert c2_input.model == updated_model
