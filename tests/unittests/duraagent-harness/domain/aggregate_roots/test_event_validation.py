"""Defensive revalidation of corrupted objects, not public-input acceptance scenarios."""

from copy import deepcopy

import pytest

from duraagent.harness.domain import (
    CallStartedEvent,
    ContributedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelToolCall,
    Session,
    SessionCreatedEvent,
)
from duraagent.harness.extensions.api import InterceptorBinding, SessionBinding


@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
def test_replay_revalidates_corrupted_creation_metadata(number):
    creation = SessionCreatedEvent(session_id="session", metadata={"nested": [0]})
    corrupted = deepcopy(creation)
    object.__setattr__(corrupted, "metadata", {"nested": [0, number]})
    with pytest.raises(ValueError):
        Session.replay((corrupted,))
    assert Session.replay((creation,)).metadata == {"nested": [0]}


@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("kind", ["contribution", "model-output"])
def test_accept_and_replay_revalidate_corrupted_nested_payloads(number, kind):
    request = ModelCallRequestEvent(session_id="session")
    binding = SessionBinding(
        interceptors=(
            InterceptorBinding(
                hook="model_call", id="policy", version="1", phases=("before", "after")
            ),
        )
    )
    session = Session.replay((SessionCreatedEvent(session_id="session", binding=binding), request))
    if kind == "contribution":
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
        object.__setattr__(event, "value", {"nested": [0, number]})
    else:
        session = session.accept(CallStartedEvent(session_id="session", call_id=request.call_id))
        event = ModelResultEvent(
            session_id="session",
            call_id=request.call_id,
            content="",
            tool_calls=(
                ModelToolCall(tool_call_id="read", name="read", arguments={"nested": [0]}),
            ),
        )
        object.__setattr__(event.tool_calls[0], "arguments", {"nested": [0, number]})
    before = session.history
    with pytest.raises(ValueError):
        session.accept(event)
    with pytest.raises(ValueError):
        Session.replay((*before, event))
    assert session.history == before and session.call(request.call_id).result is None


def test_accept_and_replay_revalidate_corrupted_model_outcome():
    request = ModelCallRequestEvent(session_id="session")
    session = Session.replay(
        (
            SessionCreatedEvent(session_id="session"),
            request,
            CallStartedEvent(session_id="session", call_id=request.call_id),
        )
    )
    invalid = ModelResultEvent(session_id="session", call_id=request.call_id, content="done")
    object.__setattr__(invalid, "content", None)
    before = session.history
    with pytest.raises(ValueError):
        session.accept(invalid)
    with pytest.raises(ValueError):
        Session.replay((*before, invalid))
    assert session.history == before and session.call(request.call_id).result is None
