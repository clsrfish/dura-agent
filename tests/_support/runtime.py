"""Opt-in concrete storage and network fixtures for Runtime and Service integration."""

from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import UTC, datetime

import pytest
from aiohttp.test_utils import TestServer

from duraagent.harness.domain import SessionChoices
from duraagent.harness.extensions.api import BoundTool, Extension, ToolDefinition
from duraagent.harness.runtime import create_runtime
from duraagent.harness.testing import MOCK_MODEL
from duraagent.services.bootstrap import create_app
from duraagent.services.testing import create_store


@pytest.fixture
def external_tool():
    @dataclass(frozen=True)
    class NoArguments:
        pass

    return Extension(
        id="external",
        version="1",
        tools=(
            BoundTool(
                definition=ToolDefinition(name="external"),
                arguments_type=NoArguments,
            ),
        ),
    )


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
    def create(name="contracts"):
        return create_store(location=tmp_path / name, now=storage_clock.now)

    return create


@pytest.fixture
def persist_history():
    async def persist(store, history, *, owner="worker", lease_seconds=60):
        session_id = history[0].session_id
        await store.initialize()
        assert await store.create_session(event=history[0])
        assert await store.acquire_run(
            session_id=session_id, owner=owner, lease_seconds=lease_seconds
        )
        if len(history) > 1:
            await store.append(
                session_id=session_id,
                owner=owner,
                lease_seconds=lease_seconds,
                expected_next_index=1,
                events=history[1:],
            )

    return persist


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
def make_runtime(make_store):
    async def create(provider, *, extensions=(), config=None, store=None):
        storage = store if store is not None else make_store()
        runtime = create_runtime(
            store=storage,
            tool_executions=storage,
            extensions=(*extensions, provider.extension()),
            default_session_config=SessionChoices(model=MOCK_MODEL) if config is None else config,
        )
        await runtime.initialize()
        return (runtime, storage)

    return create


@pytest.fixture
async def serve():
    async with AsyncExitStack() as stack:

        async def open_service(runtimes, *, allowed_origins=()):
            server = await stack.enter_async_context(
                TestServer(
                    create_app(
                        runtimes,
                        token="test-only-service-token-not-a-credential",
                        allowed_origins=allowed_origins,
                    )
                )
            )
            return str(server.make_url("/")).rstrip("/")

        yield open_service
