"""Shared specification fixtures using Harness contracts only."""

from copy import deepcopy
from datetime import UTC, datetime

import pytest


@pytest.fixture
def altered():
    def copy_with(value, changes):
        copied = deepcopy(value)
        for name, replacement in changes.items():
            getattr(copied, name)
            object.__setattr__(copied, name, replacement)
        return copied

    return copy_with


@pytest.fixture
def make_session():
    from duraagent.harness.domain import Session, SessionChoices, SessionCreatedEvent
    from duraagent.harness.extensions.api import SessionBinding

    def create(*events, session_id="session", config=None, binding=None, metadata=None):
        return Session.replay(
            (
                SessionCreatedEvent(
                    session_id=session_id,
                    config=config or SessionChoices(max_operations_per_run=16),
                    binding=binding or SessionBinding(),
                    metadata=metadata or {},
                ),
                *events,
            )
        )

    return create


@pytest.fixture
def finish_model():
    from duraagent.harness.domain import ModelResultEvent

    def result(request, *, content="done", outcome="succeeded", **fields):
        return ModelResultEvent(
            session_id=request.session_id,
            call_id=request.call_id,
            outcome=outcome,
            **{"content": content} if outcome == "succeeded" else {"error": content},
            **fields,
        )

    return result


@pytest.fixture
def tool_session(make_session, finish_model):
    from duraagent.harness.domain import (
        ModelCallRequestEvent,
        ToolAssignmentEvent,
        ToolProposal,
        UserInputEvent,
    )
    from duraagent.harness.runtime import AssignmentTerms

    model = ModelCallRequestEvent(session_id="session")
    session = make_session(
        UserInputEvent(session_id="session", content="Read the value"),
        model,
        finish_model(
            model,
            content="",
            tool_calls=(ToolProposal(proposal_id="read-1", name="read", arguments={"key": "a"}),),
        ),
    )
    request = session.next_request()
    session = session.accept(request)
    dispatch = ToolAssignmentEvent(
        session_id=session.session_id,
        call_id=request.call_id,
        tool_name=request.name,
        tool_version="1",
        terms=AssignmentTerms(arguments=request.arguments, result_schema={"type": "integer"}),
    )
    return (session, request, dispatch)


@pytest.fixture
def policy_session(make_session):
    from duraagent.harness.domain import ModelCallRequestEvent
    from duraagent.harness.extensions.api import InterceptorBinding, SessionBinding

    request = ModelCallRequestEvent(
        session_id="session", call_id="parent", correlation_id="interaction"
    )
    binding = SessionBinding(
        interceptors=(
            InterceptorBinding(
                hook="model_call", id="policy", version="1", phases=("before", "after")
            ),
        )
    )
    return (make_session(request, binding=binding), request)


@pytest.fixture
def receipt_time():
    return datetime(2030, 1, 1, tzinfo=UTC)
