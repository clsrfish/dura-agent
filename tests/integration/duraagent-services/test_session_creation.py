"""Service Session creation contracts and Runtime-owned system prompt enforcement."""

import asyncio
from datetime import UTC, datetime
from threading import Barrier
from unittest.mock import AsyncMock, Mock

import pytest

from duraagent.harness.domain import ModelSettings, SessionChoices, SessionCreatedEvent
from duraagent.harness.runtime import SessionAlreadyExistsError, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.application.runtime import RuntimeEndpoint
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from duraagent.services.protocol import RequestError
from tests._support import local_tools
from tests._support.spec import spec


@spec(
    given="two concurrent creates for one session",
    when="racing",
    then="one wins and one fails",
)
@pytest.mark.parametrize("shared_runtime", [True, False])
@pytest.mark.parametrize("same_choices", [True, False])
async def test_concurrent_client_creation_has_one_winner(
    tmp_path, monkeypatch, shared_runtime, same_choices
):
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(MockModelProvider([]).extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    if shared_runtime:
        peer = runtime
    else:
        peer_store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
        peer = create_runtime(
            store=peer_store,
            tool_executions=peer_store,
            extensions=(
                local_tools.extension(),
                MockModelProvider([]).extension(),
            ),
            default_session_config=SessionChoices(model=MOCK_MODEL),
        )
        await peer.initialize()
    runtimes = [runtime, peer]
    endpoints = [RuntimeEndpoint(item) for item in runtimes]
    barrier = asyncio.Barrier(2)
    create = SqliteStore.create_session

    async def synchronized_create(self, *, event):
        await asyncio.wait_for(barrier.wait(), timeout=5)
        return await create(self, event=event)

    with monkeypatch.context() as patch:
        patch.setattr(SqliteStore, "create_session", synchronized_create)
        results = await asyncio.gather(
            *(
                endpoint.create(
                    session_id="same",
                    model=f"github-copilot/openai/model-{0 if same_choices else index}",
                    reasoning_effort=f"effort-{0 if same_choices else index}",
                )
                for index, endpoint in enumerate(endpoints)
            ),
            return_exceptions=True,
        )
    succeeded = [result for result in results if isinstance(result, dict)]
    rejected = [result for result in results if isinstance(result, RequestError)]
    assert len(succeeded) == len(rejected) == 1, results
    assert rejected[0].code == "session_exists"
    assert isinstance(rejected[0].__cause__, SessionAlreadyExistsError)
    winner = results.index(succeeded[0])
    choice = 0 if same_choices else winner
    assert succeeded[0]["config"]["model"]["name"] == f"github-copilot/openai/model-{choice}"
    assert succeeded[0]["config"]["model"]["reasoning_effort"] == f"effort-{choice}"
    history = await store.read_history(session_id="same")
    assert len(history) == 1 and isinstance(history[0].event, SessionCreatedEvent)
    restored = await runtimes[winner].restore(session_id="same")
    assert restored.binding == runtimes[winner].composition.binding
    assert restored.config.model.name == f"github-copilot/openai/model-{choice}"
    for endpoint in endpoints:
        assert (await endpoint.status(session_id="same"))["config"] == succeeded[0]["config"]
    assert await store.pending_inputs(session_id="same") == ()
    for rt in runtimes:
        mock_provider = rt.composition.providers["mock"].provider
        assert isinstance(mock_provider, MockModelProvider)
        assert not mock_provider.requests


@spec(
    given="two stores racing create_session",
    when="run concurrently",
    then="one returns True",
)
async def test_storage_creation_reports_one_winner_across_independent_transactions(tmp_path):
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    await store.initialize()
    events = [
        SessionCreatedEvent(
            session_id="same",
            config=SessionChoices(model=ModelSettings(name=f"model-{index}")),
            metadata={"writer": index},
        )
        for index in range(2)
    ]
    gate = Barrier(2, timeout=5)

    def create(event):
        independent = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
        gate.wait()
        return asyncio.run(independent.create_session(event=event))

    results = await asyncio.gather(*(asyncio.to_thread(create, event) for event in events))
    assert all(type(result) is bool for result in results)
    assert sorted(results) == [False, True]
    winner = results.index(True)
    history = await store.read_history(session_id="same")
    assert len(history) == 1 and history[0].event == events[winner]
    assert await store.create_session(event=events[1 - winner]) is False
    assert await store.read_history(session_id="same") == history


@spec(
    given="a leased session",
    when="creating with exist_ok True or False",
    then="lease holds",
)
async def test_strict_creation_does_not_change_default_idempotence_or_existing_leases(tmp_path):
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(MockModelProvider([]).extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    original = await runtime.create_session(
        session_id="session",
        metadata={"title": "Original"},
        config=SessionChoices(model=ModelSettings(name="original")),
        exist_ok=False,
    )
    assert await store.acquire_run(session_id="session", owner="held", lease_seconds=60)
    try:
        repeated = await runtime.create_session(
            session_id="session",
            metadata={"title": "Replacement"},
            config=SessionChoices(model=ModelSettings(name="replacement")),
        )
        assert repeated.history == original.history
        with pytest.raises(SessionAlreadyExistsError):
            await runtime.create_session(
                session_id="session",
                metadata={"title": "Replacement"},
                exist_ok=False,
            )
        assert not await store.acquire_run(
            session_id="session",
            owner="other",
            lease_seconds=60,
        )
        assert (await runtime.inspect(session_id="session")).history == original.history
    finally:
        await store.release_run(session_id="session", owner="held")


@spec(
    given="a clock failure during create_session",
    when="retried later",
    then="creation works",
)
async def test_failed_creation_rolls_back_before_a_successful_retry(tmp_path):
    clock = Mock(return_value=datetime.now(UTC), side_effect=OSError("Clock unavailable"))
    store = SqliteStore(location=tmp_path, now=clock)
    await store.initialize()
    event = SessionCreatedEvent(session_id="session")
    with pytest.raises(OSError, match="Clock unavailable"):
        await store.create_session(event=event)
    assert await store.read_history(session_id="session") == ()
    clock.side_effect = None
    assert await store.create_session(event=event) is True
    history = await store.read_history(session_id="session")
    assert len(history) == 1 and history[0].event == event
    clock.side_effect = AssertionError("Duplicate creation must not record a new timestamp")
    assert await store.create_session(event=SessionCreatedEvent(session_id="session")) is False
    assert await store.read_history(session_id="session") == history


@spec(
    given="a non-bool store create_session return",
    when="creating",
    then="TypeError is raised",
)
@pytest.mark.parametrize("invalid_result", [None, 0, "created"])
async def test_invalid_store_result_is_not_misreported_as_a_creation_conflict(
    tmp_path, monkeypatch, invalid_result
):
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(MockModelProvider([]).extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    create = AsyncMock(return_value=invalid_result)
    monkeypatch.setattr(store, "create_session", create)
    with pytest.raises(TypeError, match="must report whether it created"):
        await RuntimeEndpoint(runtime).create(
            session_id="session", model="github-copilot/openai/model"
        )
    create.assert_awaited_once()


@spec(
    given="OSError or ValueError from create_session",
    when="creating",
    then="it propagates",
)
@pytest.mark.parametrize("failure", [OSError("Storage unavailable"), ValueError("Invalid history")])
async def test_creation_faults_are_not_misreported_as_an_existing_session(
    tmp_path, monkeypatch, failure
):
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(MockModelProvider([]).extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    monkeypatch.setattr(store, "create_session", AsyncMock(side_effect=failure))
    with pytest.raises(type(failure)) as caught:
        await RuntimeEndpoint(runtime).create(
            session_id="session", model="github-copilot/openai/model"
        )
    assert caught.value is failure
