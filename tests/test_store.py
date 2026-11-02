import asyncio
import json
import sqlite3
from pathlib import Path

import pytest
from execution_helpers import completed_model_events, model_call_request, tool_call_request

from dura_agent.adapters.sqlite import ConcurrencyError, SqliteRuntimeStore
from dura_agent.core.session import AgentSessionConfig
from dura_agent.core.session.agent_session import AgentSession
from dura_agent.core.session.events import (
    ModelCallFinishedEvent,
    SessionStartedEvent,
    UserMessageEvent,
)
from dura_agent.runtime.model_context import project_model_events
from dura_agent.runtime.storage import EnqueueResult, RunLeaseLostError


@pytest.fixture
async def store(tmp_path: Path) -> SqliteRuntimeStore:
    instance = SqliteRuntimeStore(tmp_path / "runtime.db")
    await instance.initialize()
    return instance


async def test_initialization_uses_one_schema_and_preserves_current_data(tmp_path: Path) -> None:
    database = tmp_path / "runtime.db"
    store = SqliteRuntimeStore(database)
    await store.initialize()
    await _create_session(store)
    await store.enqueue(
        session_id="session-1", event=UserMessageEvent(session_id="session-1", content="keep")
    )
    with sqlite3.connect(database) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        assert tables == {
            "agent_sessions",
            "events",
            "inbox_events",
            "tool_executions",
        }
        assert connection.execute("PRAGMA user_version").fetchone() == (0,)
        before = list(connection.iterdump())
    await SqliteRuntimeStore(database).initialize()
    with sqlite3.connect(database) as connection:
        assert list(connection.iterdump()) == before


async def test_event_id_is_the_inbox_idempotency_key(
    store: SqliteRuntimeStore,
) -> None:
    await _create_session(store)
    event = UserMessageEvent(session_id="session-1", event_id="event-1", content="first payload")

    first = await store.enqueue(
        session_id="session-1",
        event=event,
    )
    duplicate = await store.enqueue(
        session_id="session-1",
        event=UserMessageEvent(
            session_id="session-1",
            event_id="event-1",
            content="different payload",
        ),
    )

    assert first == EnqueueResult(event=event, created=True)
    assert duplicate == EnqueueResult(event=event, created=False)


@pytest.mark.parametrize("collision", ["creation", "request", "result", "foreign"])
async def test_message_ids_already_in_history_are_rejected_without_blocking_the_inbox(
    store, collision
):
    await _create_session(store)
    owner = await _acquire_run(store, owner="writer")
    events = completed_model_events("session-1", content="Done")
    await store.append(
        session_id="session-1",
        owner=owner,
        lease_seconds=60,
        expected_next_index=1,
        events=events,
    )
    await store.release_run(session_id="session-1", owner=owner)
    history = await store.read_history(session_id="session-1")
    if collision == "foreign":
        foreign = await store.create_session(
            event=SessionStartedEvent(
                session_id="foreign", config=AgentSessionConfig(max_operations_per_run=10)
            )
        )
        collision_id = foreign.event.event_id
    else:
        collision_id = history[{"creation": 0, "request": 1, "result": 2}[collision]].event.event_id
    invalid = UserMessageEvent(session_id="session-1", event_id=collision_id, content="Rejected")
    valid = UserMessageEvent(session_id="session-1", content="Continue")
    rejected, accepted = await asyncio.gather(
        store.enqueue(session_id="session-1", event=invalid),
        store.enqueue(session_id="session-1", event=valid),
        return_exceptions=True,
    )
    assert isinstance(rejected, ValueError) and "already committed" in str(rejected)
    assert isinstance(accepted, EnqueueResult) and accepted.created
    assert await store.read_history(session_id="session-1") == history
    owner = await _acquire_run(store, owner="worker")
    promoted = await store.promote_next(session_id="session-1", owner=owner, lease_seconds=60)
    assert promoted.event == valid
    assert await store.promote_next(session_id="session-1", owner=owner, lease_seconds=60) is None
    before_retry = await store.read_history(session_id="session-1")
    duplicate = await store.enqueue(
        session_id="session-1", event=valid.model_copy(update={"content": "Ignored retry"})
    )
    assert duplicate == EnqueueResult(event=valid, created=False)
    assert await store.read_history(session_id="session-1") == before_retry
    await store.release_run(session_id="session-1", owner=owner)


async def test_message_cannot_reuse_a_staged_result_id(store):
    await _create_session(store)
    owner = await _acquire_run(store, owner="writer")
    request = model_call_request(session_id="session-1")
    await store.append(
        session_id="session-1",
        owner=owner,
        lease_seconds=60,
        expected_next_index=1,
        events=(request,),
    )
    result = ModelCallFinishedEvent(
        session_id="session-1", operation_id=request.operation_id, content="Actual result"
    )
    await store.stage_result(session_id="session-1", owner=owner, lease_seconds=60, event=result)
    with pytest.raises(ValueError, match="different event type"):
        await store.enqueue(
            session_id="session-1",
            event=UserMessageEvent(
                session_id="session-1", event_id=result.event_id, content="Invalid"
            ),
        )
    saved = await store.pending_result(
        session_id="session-1",
        operation_id=request.operation_id,
        owner=owner,
        lease_seconds=60,
    )
    assert saved == result
    await store.append(
        session_id="session-1",
        owner=owner,
        lease_seconds=60,
        expected_next_index=2,
        events=(result,),
        consume_result=result.event_id,
    )
    await store.release_run(session_id="session-1", owner=owner)


async def test_inbox_event_is_promoted_once(store: SqliteRuntimeStore) -> None:
    await _create_session(store)
    await store.enqueue(
        session_id="session-1",
        event=UserMessageEvent(session_id="session-1", content="hello"),
    )
    owner = await _acquire_run(store, owner="run-1")

    promoted = await store.promote_next(
        session_id="session-1",
        owner=owner,
        lease_seconds=60,
    )
    repeated = await store.promote_next(
        session_id="session-1",
        owner=owner,
        lease_seconds=60,
    )
    history = await store.read_history(session_id="session-1")

    assert promoted is not None
    assert isinstance(promoted.event, UserMessageEvent)
    assert promoted.event_index == 1
    assert repeated is None
    assert [item.event_index for item in history] == [0, 1]


async def test_session_start_is_returned_without_repeating_config_in_later_events(
    tmp_path: Path,
) -> None:
    database = tmp_path / "runtime.db"
    store = SqliteRuntimeStore(database)
    await store.initialize()
    created = await store.create_session(
        event=SessionStartedEvent(
            session_id="session-1",
            config=AgentSessionConfig(max_operations_per_run=32),
            metadata={"title": "Weather agent", "model": "test-model"},
        )
    )
    await store.enqueue(
        session_id="session-1",
        event=UserMessageEvent(session_id="session-1", content="hello"),
    )
    owner = await _acquire_run(store, owner="run-1")
    await store.promote_next(
        session_id="session-1",
        owner=owner,
        lease_seconds=60,
    )

    restored = await store.read_session_start(
        session_id="session-1",
    )
    with sqlite3.connect(database) as connection:
        row = connection.execute(
            """
            SELECT event_json
            FROM events
            WHERE session_id = ? AND event_index = 1
            """,
            ("session-1",),
        ).fetchone()

    assert restored is not None
    assert restored == created.event
    assert restored.config == AgentSessionConfig(max_operations_per_run=32)
    assert restored.metadata == {
        "title": "Weather agent",
        "model": "test-model",
    }
    assert row is not None
    event_payload = json.loads(row[0])
    assert event_payload["session_id"] == "session-1"
    assert "agent_id" not in event_payload
    assert "config" not in event_payload
    assert "metadata" not in event_payload


async def test_agent_session_restores_complete_history_plus_new_event(
    tmp_path: Path,
) -> None:
    database = tmp_path / "runtime.db"
    first_store = SqliteRuntimeStore(database)
    await first_store.initialize()
    await _create_session(first_store)
    await first_store.enqueue(
        session_id="session-1",
        event=UserMessageEvent(session_id="session-1", content="What is the weather?"),
    )
    first_owner = await _acquire_run(first_store, owner="run-1")
    await first_store.promote_next(
        session_id="session-1",
        owner=first_owner,
        lease_seconds=60,
    )
    history = await first_store.read_history(session_id="session-1")
    await first_store.append(
        session_id="session-1",
        owner=first_owner,
        lease_seconds=60,
        expected_next_index=len(history),
        events=completed_model_events("session-1", content="It is sunny."),
    )
    await first_store.release_run(
        session_id="session-1",
        owner=first_owner,
    )

    restarted_store = SqliteRuntimeStore(database)
    await restarted_store.initialize()
    await restarted_store.enqueue(
        session_id="session-1",
        event=UserMessageEvent(session_id="session-1", content="And tomorrow?"),
    )
    restarted_owner = await _acquire_run(restarted_store, owner="run-2")
    await restarted_store.promote_next(
        session_id="session-1",
        owner=restarted_owner,
        lease_seconds=60,
    )
    restored = AgentSession.from_history(
        item.event for item in await restarted_store.read_history(session_id="session-1")
    )

    events = project_model_events(restored)
    assert [event.event_type for event in events] == [
        "user_message",
        "model_call_finished",
        "user_message",
    ]
    assert events[0].content == "What is the weather?"
    assert events[1].content == "It is sunny."
    assert events[2].content == "And tomorrow?"
    assert events == tuple(
        event
        for event in restored.history
        if isinstance(event, UserMessageEvent | ModelCallFinishedEvent)
    )


async def test_append_rejects_stale_expected_index(
    store: SqliteRuntimeStore,
) -> None:
    await _create_session(store)
    await store.enqueue(
        session_id="session-1",
        event=UserMessageEvent(session_id="session-1", content="hello"),
    )
    owner = await _acquire_run(store, owner="run-1")
    await store.promote_next(
        session_id="session-1",
        owner=owner,
        lease_seconds=60,
    )

    with pytest.raises(ConcurrencyError):
        await store.append(
            session_id="session-1",
            owner=owner,
            lease_seconds=60,
            expected_next_index=1,
            events=[
                ModelCallFinishedEvent(
                    session_id="session-1",
                    operation_id="model",
                    content="stale",
                )
            ],
        )


async def test_expired_run_cannot_promote_or_append(
    tmp_path: Path,
) -> None:
    database = tmp_path / "runtime.db"
    store = SqliteRuntimeStore(database)
    await store.initialize()
    await _create_session(store)
    await store.enqueue(
        session_id="session-1",
        event=UserMessageEvent(session_id="session-1", content="hello"),
    )
    stale_owner = await _acquire_run(store, owner="stale-run")
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            UPDATE agent_sessions
            SET run_lease_until = ?
            WHERE session_id = ?
            """,
            ("2000-01-01T00:00:00+00:00", "session-1"),
        )
        connection.commit()

    assert not await store.renew_run(
        session_id="session-1",
        owner=stale_owner,
        lease_seconds=60,
    )
    current_owner = await _acquire_run(store, owner="current-run")

    with pytest.raises(RunLeaseLostError):
        await store.promote_next(
            session_id="session-1",
            owner=stale_owner,
            lease_seconds=60,
        )

    promoted = await store.promote_next(
        session_id="session-1",
        owner=current_owner,
        lease_seconds=60,
    )
    assert promoted is not None

    with pytest.raises(RunLeaseLostError):
        await store.append(
            session_id="session-1",
            owner=stale_owner,
            lease_seconds=60,
            expected_next_index=2,
            events=[
                ModelCallFinishedEvent(
                    session_id="session-1",
                    operation_id="model",
                    content="stale",
                )
            ],
        )


async def test_session_creation_rejects_different_configuration(
    store: SqliteRuntimeStore,
) -> None:
    await _create_session(store)

    with pytest.raises(
        ValueError,
        match="already exists with different configuration",
    ):
        await store.create_session(
            event=SessionStartedEvent(
                session_id="session-1",
                config=AgentSessionConfig(max_operations_per_run=7),
                metadata={},
            )
        )


async def test_tool_execution_ids_are_scoped_to_agent_session(
    store: SqliteRuntimeStore,
) -> None:
    await _create_session(store)
    await store.create_session(
        event=SessionStartedEvent(
            session_id="session-2",
            config=AgentSessionConfig(max_operations_per_run=32),
            metadata={},
        )
    )
    for session_id in ("session-1", "session-2"):
        assert await store.acquire_run(session_id=session_id, owner="test-run", lease_seconds=60)

    first = await store.claim_tool_call(
        session_id="session-1",
        owner="test-run",
        operation=tool_call_request(
            session_id="session-1", operation_id="shared-id", name="first", arguments={"value": 1}
        ),
    )
    second = await store.claim_tool_call(
        session_id="session-2",
        owner="test-run",
        operation=tool_call_request(
            session_id="session-2", operation_id="shared-id", name="second", arguments={"value": 2}
        ),
    )

    assert first.state == "claimed"
    assert second.state == "claimed"


async def test_tool_ledger_rejects_model_operations_before_backend_access(tmp_path: Path) -> None:
    database = tmp_path / "uninitialized.db"
    store = SqliteRuntimeStore(database)
    with pytest.raises(ValueError, match="requires a tool operation"):
        await store.claim_tool_call(
            session_id="session",
            owner="owner",
            operation=model_call_request(session_id="session"),
        )
    assert not database.exists()


@pytest.mark.parametrize("update", [{"name": "different"}, {"arguments": {"text": "different"}}])
async def test_tool_operation_claim_pins_input_and_reuses_completed_result(
    store: SqliteRuntimeStore, update
) -> None:
    await _create_session(store)
    owner = await _acquire_run(store, owner="owner")
    operation = tool_call_request(
        session_id="session-1", operation_id="call", name="echo", arguments={"text": "hello"}
    )
    key = {"session_id": "session-1", "owner": owner}
    assert (await store.claim_tool_call(**key, operation=operation)).state == "claimed"
    with pytest.raises(ValueError, match="reused with different call"):
        await store.claim_tool_call(**key, operation=operation.model_copy(update=update))
    completed = await store.complete_tool_call(
        **key, tool_call_id=operation.operation_id, outcome="succeeded", result="hello"
    )
    assert completed.state == "completed"
    assert await store.claim_tool_call(**key, operation=operation) == completed


async def _create_session(store: SqliteRuntimeStore) -> None:
    await store.create_session(
        event=SessionStartedEvent(
            session_id="session-1",
            config=AgentSessionConfig(max_operations_per_run=32),
            metadata={},
        )
    )


async def _acquire_run(
    store: SqliteRuntimeStore,
    *,
    owner: str,
) -> str:
    acquired = await store.acquire_run(
        session_id="session-1",
        owner=owner,
        lease_seconds=60,
    )
    assert acquired
    return owner
