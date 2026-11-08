"""Independent fixtures for the core behavior specification."""

from contextlib import AsyncExitStack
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
def storage_clock():
    class Clock:
        current = datetime(2030, 1, 1, tzinfo=UTC)

        @classmethod
        def now(cls):
            return cls.current

    return Clock


@pytest.fixture
def make_store(tmp_path, storage_clock):
    from duraagent.services.testing import create_store

    def create(name="contracts"):
        return create_store(location=tmp_path / name, now=storage_clock.now)

    return create


@pytest.fixture
def store_proxy():
    class StoreProxy:
        def __init__(self, store):
            self.store = store

        def __getattr__(self, name):
            return getattr(self.store, name)

        async def append(self, **kwargs):
            return await self.store.append(**kwargs)

        async def stage_result(self, **kwargs):
            return await self.store.stage_result(**kwargs)

        async def claim_tool_call(self, **kwargs):
            return await self.store.claim_tool_call(**kwargs)

        async def complete_tool_call(self, **kwargs):
            return await self.store.complete_tool_call(**kwargs)

    return StoreProxy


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


@pytest.fixture
def make_runtime(make_store):
    from duraagent.harness.runtime import create_runtime

    async def create(provider, *, extensions=(), config=None, store=None):
        storage = store if store is not None else make_store()
        runtime = create_runtime(
            store=storage,
            tool_executions=storage,
            provider=provider,
            extensions=extensions,
            default_session_config=config,
        )
        await runtime.initialize()
        return (runtime, storage)

    return create


@pytest.fixture
async def serve():
    from aiohttp.test_utils import TestServer

    from duraagent.services.interfaces.server import create_app

    async with AsyncExitStack() as stack:

        async def open_service(runtimes):
            server = await stack.enter_async_context(
                TestServer(create_app(runtimes, token="test-only-service-token-not-a-credential"))
            )
            return str(server.make_url("/")).rstrip("/")

        yield open_service
