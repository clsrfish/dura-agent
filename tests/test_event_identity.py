import json
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime
from inspect import signature
from pathlib import Path

import pytest
from pydantic import ValidationError

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.core.approval import ApprovalResponse
from dura_agent.core.events import (
    EVENT_ADAPTER,
    ApprovalResolvedEvent,
    SessionStartedEvent,
    UserMessageEvent,
)
from dura_agent.core.operations import Operation
from dura_agent.core.session import AgentSessionConfig, AgentSessionRecord
from dura_agent.core.session.state import AgentSession
from dura_agent.core.storage import EventEnvelope, RunLeaseLostError
from dura_agent.runtime import AgentRuntime

KEY = {"session_id": "session"}


def test_event_requires_ownership_before_storage() -> None:
    with pytest.raises(ValidationError, match="session_id"):
        UserMessageEvent(content="hello")


def test_event_roundtrip_retains_identity_without_storage_record() -> None:
    event = UserMessageEvent(**KEY, content="hello")
    assert EVENT_ADAPTER.validate_json(event.model_dump_json()) == event
    envelope = EventEnvelope(event=event, event_index=0, recorded_at=datetime.now(UTC))
    assert set(envelope.model_dump()) == {"event", "event_index", "recorded_at"}
    assert envelope.model_dump()["event"]["session_id"] == KEY["session_id"]
    assert not hasattr(envelope, "session_id")
    assert not hasattr(envelope, "agent_id")
    assert EventEnvelope.model_validate_json(envelope.model_dump_json()) == envelope
    with pytest.raises(ValidationError, match="Extra inputs"):
        EventEnvelope.model_validate({**envelope.model_dump(), **KEY})


def test_business_event_import_does_not_load_storage_or_runtime() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import dura_agent.core.events as events
assert not hasattr(events, "EventEnvelope")
assert not any(name.startswith((
    "dura_agent.core.storage", "dura_agent.runtime", "dura_agent.adapters",
)) for name in sys.modules)
from dura_agent.core.storage import EventEnvelope
assert EventEnvelope.__module__ == "dura_agent.core.storage"
""",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_session_rejects_foreign_fact_without_changing_projection() -> None:
    now = datetime.now(UTC)
    record = AgentSessionRecord(
        **KEY,
        config=AgentSessionConfig(max_operations_per_run=10),
        created_at=now,
        updated_at=now,
    )
    session = AgentSession(record=record)
    valid = UserMessageEvent(**KEY, content="ours")
    foreign = UserMessageEvent(**(KEY | {"session_id": "other"}), content="not ours")
    with pytest.raises(ValueError, match="different agent session"):
        session.validate_events((valid, foreign))
    with pytest.raises(ValueError, match="different agent session"):
        session.apply(EventEnvelope(event=foreign, event_index=0, recorded_at=now))
    assert session.history == ()
    assert session.next_operation() is None


async def initialized_store(tmp_path: Path) -> SqliteRuntimeStore:
    store = SqliteRuntimeStore(tmp_path / "identity.db")
    await store.initialize()
    await store.create_session(
        event=SessionStartedEvent(
            **KEY, config=AgentSessionConfig(max_operations_per_run=10), metadata={}
        )
    )
    assert await store.acquire_run(**KEY, owner="owner", lease_seconds=60)
    return store


async def test_store_rejects_foreign_input_and_batch_before_writing(tmp_path: Path) -> None:
    store = await initialized_store(tmp_path)
    foreign = UserMessageEvent(**(KEY | {"session_id": "other"}), content="not ours")
    for event in (
        foreign,
        ApprovalResolvedEvent(
            **(KEY | {"session_id": "other"}),
            response=ApprovalResponse(request_id="unknown", actor_id="actor", approved=True),
        ),
    ):
        with pytest.raises(ValueError, match="different agent session"):
            await store.enqueue(**KEY, event=event)
    with pytest.raises(ValueError, match="different agent session"):
        await store.append(
            **KEY,
            owner="owner",
            lease_seconds=60,
            expected_next_index=1,
            events=(UserMessageEvent(**KEY, content="ours"), foreign),
        )
    assert [item.event.event_type for item in await store.read_history(**KEY)] == [
        "session_started"
    ]
    assert await store.ready_sessions() == []
    with sqlite3.connect(tmp_path / "identity.db") as connection:
        assert connection.execute("SELECT count(*) FROM inbox_events").fetchone() == (0,)


async def test_history_read_and_rebuild_reject_misfiled_payload(tmp_path: Path) -> None:
    store = await initialized_store(tmp_path)
    event = UserMessageEvent(**KEY, content="hello")
    await store.append(
        **KEY, owner="owner", lease_seconds=60, expected_next_index=1, events=(event,)
    )
    with sqlite3.connect(tmp_path / "identity.db") as connection:
        connection.execute(
            "UPDATE events SET event_json = ?",
            (json.dumps(event.model_dump(mode="json") | {"session_id": "other"}),),
        )
    with pytest.raises(ValueError, match="different agent session"):
        await store.read_history(**KEY)
    with pytest.raises(ValueError, match="different agent session"):
        await store.rebuild_scheduling_projection()


async def test_inbox_promotion_rejects_misfiled_payload_atomically(tmp_path: Path) -> None:
    store = await initialized_store(tmp_path)
    event = UserMessageEvent(**KEY, content="hello")
    await store.enqueue(**KEY, event=event)
    with sqlite3.connect(tmp_path / "identity.db") as connection:
        connection.execute(
            "UPDATE inbox_events SET event_json = ?",
            (json.dumps(event.model_dump(mode="json") | {"session_id": "other"}),),
        )
    with pytest.raises(ValueError, match="different agent session"):
        await store.promote_next(**KEY, owner="owner", lease_seconds=60)
    assert [item.event.event_type for item in await store.read_history(**KEY)] == [
        "session_started"
    ]
    with sqlite3.connect(tmp_path / "identity.db") as connection:
        assert connection.execute("SELECT consumed_event_index FROM inbox_events").fetchone() == (
            None,
        )


def test_no_secondary_identity_in_domain_or_runtime_api() -> None:
    from dura_agent.core import events
    from dura_agent.core.execution import (
        AfterInterception,
        BeforeInterception,
        CallObservationContext,
        RunContext,
    )
    from dura_agent.core.session.models import SessionRunFailure, SessionRunSuccess

    assert not hasattr(events, "AgentId")
    for model in (UserMessageEvent, AgentSessionRecord, SessionRunSuccess, SessionRunFailure):
        assert "agent_id" not in model.model_fields
    for context in (CallObservationContext, BeforeInterception, AfterInterception, RunContext):
        assert "agent_id" not in signature(context).parameters
    for name in (
        "create_session",
        "submit_message",
        "submit_approval",
        "run",
        "restore",
        "history",
        "resolve_operation",
    ):
        parameters = signature(getattr(AgentRuntime, name)).parameters
        assert "session_id" in parameters
        assert "agent_id" not in parameters
    with pytest.raises(ValidationError, match="Extra inputs"):
        UserMessageEvent.model_validate({"session_id": "s", "agent_id": "old", "content": "hi"})


async def test_schema_keys_and_session_config_have_one_identity(tmp_path: Path) -> None:
    store = await initialized_store(tmp_path)
    with sqlite3.connect(tmp_path / "identity.db") as connection:
        for table, expected_key in (
            ("agent_sessions", ["session_id"]),
            ("scheduling_projection", ["session_id"]),
            ("events", ["session_id", "event_index"]),
            ("tool_executions", ["session_id", "tool_call_id"]),
            ("inbox_events", ["inbox_index"]),
        ):
            columns = connection.execute(f"PRAGMA table_info({table})").fetchall()
            assert "agent_id" not in {row[1] for row in columns}
            assert [
                row[1] for row in sorted(columns, key=lambda row: row[5]) if row[5]
            ] == expected_key
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
    with pytest.raises(ValueError, match="different configuration"):
        await store.create_session(
            event=SessionStartedEvent(
                **KEY, config=AgentSessionConfig(max_operations_per_run=20), metadata={}
            )
        )
    record = await store.read_session(**KEY)
    assert record is not None and record.config.max_operations_per_run == 10


async def test_leases_and_same_tool_call_id_are_isolated_by_session(tmp_path: Path) -> None:
    store = await initialized_store(tmp_path)
    await store.create_session(
        event=SessionStartedEvent(
            session_id="other", config=AgentSessionConfig(max_operations_per_run=10), metadata={}
        )
    )
    assert not await store.acquire_run(**KEY, owner="second", lease_seconds=60)
    assert await store.acquire_run(session_id="other", owner="second", lease_seconds=60)
    assert not await store.renew_run(**KEY, owner="second", lease_seconds=60)
    await store.release_run(**KEY, owner="second")
    assert not await store.acquire_run(**KEY, owner="third", lease_seconds=60)

    operation = Operation(kind="tool", name="echo", operation_id="same-call", arguments={})
    for session_id, owner in (("session", "owner"), ("other", "second")):
        claim = await store.claim_tool_call(session_id=session_id, owner=owner, operation=operation)
        assert claim.state == "claimed"
    with pytest.raises(RunLeaseLostError):
        await store.complete_tool_call(
            **KEY, owner="second", tool_call_id="same-call", outcome="succeeded", result="wrong"
        )
    for session_id, owner in (("session", "owner"), ("other", "second")):
        await store.complete_tool_call(
            session_id=session_id,
            owner=owner,
            tool_call_id="same-call",
            outcome="succeeded",
            result=session_id,
        )
        await store.release_run(session_id=session_id, owner=owner)
    restarted = SqliteRuntimeStore(tmp_path / "identity.db")
    await restarted.initialize()
    for session_id in ("session", "other"):
        assert await restarted.acquire_run(session_id=session_id, owner="new", lease_seconds=60)
        claim = await restarted.claim_tool_call(
            session_id=session_id, owner="new", operation=operation
        )
        assert claim.state == "completed" and claim.result == session_id
