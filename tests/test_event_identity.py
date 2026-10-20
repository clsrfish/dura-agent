import json
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime
from inspect import signature
from pathlib import Path
from typing import get_args

import pytest
from execution_helpers import model_call_request, tool_call_request
from pydantic import ValidationError

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.core.execution import Wait
from dura_agent.core.session import AgentSessionConfig
from dura_agent.core.session import events as event_types
from dura_agent.core.session.agent_session import AgentSession
from dura_agent.core.session.events import (
    EVENT_ADAPTER,
    DurableEvent,
    ExtensionEvent,
    ModelCallAwaitingEvent,
    ModelCallFinishedEvent,
    ModelCallRequestedEvent,
    SessionStartedEvent,
    ToolCallAwaitingEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    ToolCallRequestedEvent,
    UserMessageEvent,
)
from dura_agent.core.storage import EventEnvelope, RunLeaseLostError
from dura_agent.core.tools import ToolCall, ToolDispatch
from dura_agent.runtime import AgentRuntime

KEY = {"session_id": "session"}


def test_event_requires_ownership_before_storage() -> None:
    with pytest.raises(ValidationError, match="session_id"):
        UserMessageEvent(content="hello")


def test_base_event_contains_shared_identity_causality_and_dependencies() -> None:
    assert set(DurableEvent.model_fields) == {
        "session_id",
        "event_id",
        "causation_id",
        "correlation_id",
        "dependencies",
    }
    schema = EVENT_ADAPTER.json_schema()
    assert "schema_version" not in json.dumps(schema)


def test_event_schema_contains_only_concrete_call_facts() -> None:
    mapping = EVENT_ADAPTER.json_schema()["discriminator"]["mapping"]
    assert set(mapping) == {
        "session_started",
        "user_message",
        "extension_event",
        "tool_call_dispatched",
        *(
            f"{kind}_call_{phase}"
            for kind in ("model", "tool")
            for phase in (
                "requested",
                "awaiting",
                "finished",
            )
        ),
    }


def test_every_event_directly_inherits_the_shared_envelope() -> None:
    for event_type in get_args(get_args(event_types.Event)[0]):
        assert event_type.__bases__ == (DurableEvent,)


@pytest.mark.parametrize("phase", ["Started", "Blocked", "Cancelled", "Resolved"])
def test_removed_lifecycle_events_have_no_compatibility_exports(phase) -> None:
    for prefix in ("Call", "ModelCall", "ToolCall"):
        assert not hasattr(event_types, f"{prefix}{phase}Event")


@pytest.mark.parametrize("event_type", [ModelCallAwaitingEvent, ToolCallAwaitingEvent])
@pytest.mark.parametrize(
    "payload",
    [
        {"dependencies": ()},
        {
            "dependencies": ("request",),
            "error": "Pending confirmation",
            "source_id": "policy",
        },
        {"dependencies": ("first", "second"), "error": "Failed"},
        {
            "dependencies": ("request",),
            "details": {"error": "Failed"},
        },
    ],
)
def test_awaiting_requires_consistent_dependency_and_error_fields(event_type, payload) -> None:
    with pytest.raises(ValidationError):
        event_type(**KEY, operation_id="operation", operation_fingerprint="fingerprint", **payload)


def test_interceptor_decisions_cannot_claim_a_runtime_result_wait() -> None:
    assert "until" not in Wait.model_fields
    assert Wait.model_json_schema()["properties"]["dependencies"]["type"] == "array"
    with pytest.raises(ValidationError):
        Wait(dependencies=("request",), error="not an interceptor decision")


def test_event_dependencies_have_no_typed_wrappers_or_compatibility_exports():
    for name in ("OperationDependency", "EventDependency", "ResultDependency", "WaitCondition"):
        assert not hasattr(event_types, name)
    with pytest.raises(ValidationError, match="Extra inputs"):
        Wait(dependencies=("request",), until={"kind": "event", "request_id": "request"})


def test_queued_children_finish_only_with_their_failed_parent() -> None:
    operation = model_call_request(session_id=KEY["session_id"])
    child = tool_call_request(session_id=KEY["session_id"], name="prepare")
    facts = [
        SessionStartedEvent(**KEY, config=AgentSessionConfig(max_operations_per_run=10)),
        operation.model_copy(update={**KEY}),
        child.model_copy(
            update={
                **KEY,
                "parent_event_id": operation.event_id,
                "child_key": "prepare",
            }
        ),
    ]
    session = AgentSession.from_history(facts)
    with pytest.raises(ValueError, match="pending child"):
        session.apply(
            *(
                ModelCallFinishedEvent(
                    **KEY,
                    operation_id=operation.operation_id,
                    content="Bypass",
                ),
            )
        )
    failed = ModelCallFinishedEvent(
        **KEY, operation_id=operation.operation_id, outcome="failed", error="Stopped"
    )
    skipped = ToolCallFinishedEvent(
        **KEY,
        tool_call_id=child.operation_id,
        outcome="failed",
        result="Stopped",
        causation_id=failed.event_id,
    )
    with pytest.raises(ValueError, match="failed parent result"):
        session.apply(*(skipped,))
    with pytest.raises(ValueError, match="caused by its failed parent"):
        session.apply(*(failed, skipped.model_copy(update={"causation_id": "wrong"})))
    failed_parent = session.apply(failed)
    assert not failed_parent.operations[child.operation_id].finished
    assert failed_parent.history == (*session.history, failed)
    updated = session.apply(failed, skipped)
    restored = AgentSession.from_history((*facts, failed, skipped))
    assert updated.history == restored.history
    assert not session.operations[operation.operation_id].finished
    assert all(
        state.finished and state.outcome == "failed" for state in restored.operations.values()
    )
    assert restored.active_operation is None
    assert restored.scheduler.pending_tools == 0 and not restored.scheduler.model_pending


def test_model_finished_defines_the_output_protocol() -> None:
    event = ModelCallFinishedEvent(
        **KEY,
        operation_id="model",
        content="done",
        input_tokens=4,
        output_tokens=0,
        stop_reason="stop",
        response_model="actual-model",
        response_id="response",
    )
    assert set(ModelCallFinishedEvent.model_fields) == {
        *DurableEvent.model_fields,
        "event_type",
        "operation_id",
        "outcome",
        "content",
        "tool_calls",
        "stop_reason",
        "input_tokens",
        "output_tokens",
        "response_model",
        "response_id",
        "error",
    }
    payload = event.model_dump(mode="json")
    assert payload["content"] == "done" and payload["input_tokens"] == 4
    assert payload["output_tokens"] == 0 and payload["response_id"] == "response"
    assert "response" not in payload
    assert "ModelResponse" not in EVENT_ADAPTER.json_schema()["$defs"]
    assert EVENT_ADAPTER.validate_json(event.model_dump_json()) == event
    rejected = ModelCallFinishedEvent(
        **KEY, operation_id="model", outcome="failed", error="not permitted"
    )
    assert rejected.content is None and rejected.tool_calls == ()
    assert EVENT_ADAPTER.validate_json(rejected.model_dump_json()) == rejected


def test_model_finished_allows_tool_calls_without_text() -> None:
    event = ModelCallFinishedEvent(
        **KEY,
        operation_id="model",
        content="",
        tool_calls=(ToolCall(tool_call_id="tool", name="echo", arguments={}),),
    )
    assert EVENT_ADAPTER.validate_json(event.model_dump_json()) == event


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"outcome": "failed"},
        {"outcome": "failed", "error": "denied", "response": {"content": "fake response"}},
        {"outcome": "failed", "error": "denied", "content": ""},
        {"content": "done", "error": "failed"},
        {"outcome": "failed", "error": ""},
        {"response": {"content": "done"}},
    ],
)
def test_model_finished_rejects_contradictory_outcomes(payload) -> None:
    with pytest.raises(ValidationError):
        ModelCallFinishedEvent(**KEY, operation_id="model", **payload)


@pytest.mark.parametrize(
    "output",
    [
        {"tool_calls": (ToolCall(tool_call_id="tool", name="echo", arguments={}),)},
        {"stop_reason": "stop"},
        {"input_tokens": 0},
        {"output_tokens": 0},
        {"response_model": "actual-model"},
        {"response_id": "response"},
    ],
)
def test_failed_model_finished_cannot_carry_output(output) -> None:
    with pytest.raises(ValidationError, match="without model output"):
        ModelCallFinishedEvent(
            **KEY, operation_id="model", outcome="failed", error="denied", **output
        )


@pytest.mark.parametrize(
    "event",
    [
        ModelCallFinishedEvent(**KEY, operation_id="model", outcome="failed", error="Denied"),
        ToolCallFinishedEvent(**KEY, tool_call_id="tool", outcome="failed", result="Denied"),
    ],
)
def test_refusal_uses_failure_information_without_rejection_metadata(event) -> None:
    payload = event.model_dump()
    assert "rejected_by" not in payload
    assert EVENT_ADAPTER.validate_json(event.model_dump_json()) == event
    with pytest.raises(ValidationError, match="Extra inputs"):
        EVENT_ADAPTER.validate_python(payload | {"rejected_by": {"id": "approval", "version": "1"}})


@pytest.mark.parametrize(
    "requested_type,awaiting_type,kind",
    [
        (ModelCallRequestedEvent, ToolCallAwaitingEvent, "model"),
        (ToolCallRequestedEvent, ModelCallAwaitingEvent, "tool"),
    ],
)
def test_call_family_must_match_its_operation(requested_type, awaiting_type, kind) -> None:
    opposite = (
        tool_call_request(**KEY, name="call") if kind == "model" else model_call_request(**KEY)
    )
    with pytest.raises(ValidationError):
        requested_type.model_validate(opposite.model_dump())
    operation = (
        model_call_request(session_id=KEY["session_id"])
        if kind == "model"
        else tool_call_request(session_id=KEY["session_id"], name="call")
    )
    requested = operation.model_copy(update={**KEY})
    session = AgentSession.from_history(
        (
            SessionStartedEvent(**KEY, config=AgentSessionConfig(max_operations_per_run=10)),
            requested,
        )
    )
    with pytest.raises(ValueError, match="call kind"):
        session.apply(
            *(
                awaiting_type(
                    **KEY,
                    operation_id=operation.operation_id,
                    operation_fingerprint=operation.fingerprint,
                    dependencies=(requested.event_id,),
                    error="Pending result",
                ),
            )
        )


@pytest.mark.parametrize(
    "event",
    [
        SessionStartedEvent(**KEY, config=AgentSessionConfig(max_operations_per_run=10)),
        UserMessageEvent(**KEY, content="hello"),
    ],
)
def test_session_facts_have_no_operation_or_obsolete_version_field(event) -> None:
    assert not hasattr(event, "operation_id")
    for field, value in (("operation_id", "operation"), ("schema_version", 1)):
        with pytest.raises(ValidationError, match="Extra inputs"):
            EVENT_ADAPTER.validate_python(event.model_dump() | {field: value})


@pytest.mark.parametrize("field", ["session_id", "event_id", "causation_id", "correlation_id"])
def test_present_event_identifiers_cannot_be_empty(field) -> None:
    with pytest.raises(ValidationError, match=field):
        UserMessageEvent.model_validate({**KEY, "content": "hello", field: ""})


@pytest.mark.parametrize(
    "event",
    [
        ToolCallDispatchedEvent(
            **KEY,
            tool_call_id="call",
            tool_name="echo",
            tool_version="1",
            operation_fingerprint="fingerprint",
            request=ToolDispatch(arguments={}),
        ),
        ToolCallFinishedEvent(**KEY, tool_call_id="call", outcome="failed", result="not permitted"),
    ],
)
def test_operation_identity_is_derived_without_a_duplicate_field(event) -> None:
    payload = event.model_dump(mode="json")
    assert "operation_id" not in payload
    assert event.operation_id == "call"
    assert EVENT_ADAPTER.validate_json(event.model_dump_json()).operation_id == "call"
    with pytest.raises(ValidationError, match="Extra inputs"):
        EVENT_ADAPTER.validate_python(payload | {"operation_id": "another"})


@pytest.mark.parametrize(
    "event",
    [
        ModelCallFinishedEvent(**KEY, operation_id="operation", content="done"),
        ExtensionEvent(
            **KEY,
            operation_id="operation",
            source_id="extension",
            source_version="1",
            hook="tool_call",
            phase="interception",
            name="requested",
            value={},
        ),
        ModelCallAwaitingEvent(
            **KEY,
            operation_id="operation",
            operation_fingerprint="fingerprint",
            dependencies=("request",),
            error="Provider unavailable",
        ),
        ToolCallAwaitingEvent(
            **KEY,
            operation_id="operation",
            operation_fingerprint="fingerprint",
            dependencies=("request",),
            error="Tool result uncertain",
        ),
        ModelCallAwaitingEvent(
            **KEY,
            operation_id="operation",
            operation_fingerprint="fingerprint",
            dependencies=("child",),
        ),
        ToolCallAwaitingEvent(
            **KEY,
            operation_id="operation",
            operation_fingerprint="fingerprint",
            dependencies=("child",),
        ),
    ],
)
def test_operation_facts_require_nonempty_operation_identity(event) -> None:
    assert EVENT_ADAPTER.validate_json(event.model_dump_json()) == event
    payload = event.model_dump(mode="json")
    payload.pop("operation_id")
    for values in (payload, payload | {"operation_id": None}, payload | {"operation_id": ""}):
        with pytest.raises(ValidationError, match="operation_id"):
            EVENT_ADAPTER.validate_python(values)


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
import dura_agent.core.session.events as events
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
    creation = SessionStartedEvent(**KEY, config=AgentSessionConfig(max_operations_per_run=10))
    session = AgentSession.from_history((creation,))
    valid = UserMessageEvent(**KEY, content="ours")
    foreign = UserMessageEvent(**(KEY | {"session_id": "other"}), content="not ours")
    with pytest.raises(ValueError, match="different agent session"):
        session.apply(*(valid, foreign))
    with pytest.raises(ValueError, match="different agent session"):
        session.apply(foreign)
    assert session.history == (creation,)
    assert session.next_operation() is None


def test_result_wait_must_refer_to_its_own_call_request() -> None:
    operation = model_call_request(session_id=KEY["session_id"])
    events = [
        SessionStartedEvent(**KEY, config=AgentSessionConfig(max_operations_per_run=10)),
        operation.model_copy(update={**KEY}),
    ]
    session = AgentSession.from_history(events)
    with pytest.raises(ValueError, match="own call request"):
        session.apply(
            *(
                ModelCallAwaitingEvent(
                    **KEY,
                    operation_id=operation.operation_id,
                    operation_fingerprint=operation.fingerprint,
                    dependencies=(events[0].event_id,),
                    error="Failed",
                ),
            )
        )
    assert session.active_operation.failure is None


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
        ToolCallFinishedEvent(
            **KEY | {"session_id": "other"},
            request_id="unknown",
            tool_call_id="unknown",
            outcome="succeeded",
            result={"approved": True},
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
    from dura_agent.core.execution import (
        AfterInterception,
        BeforeInterception,
        CallContext,
        RunContext,
    )
    from dura_agent.core.session import events

    assert not hasattr(events, "AgentId")
    for model in (UserMessageEvent, SessionStartedEvent):
        assert "agent_id" not in model.model_fields
    for context in (CallContext, BeforeInterception, AfterInterception, RunContext):
        assert "agent_id" not in signature(context).parameters
    for name in (
        "create_session",
        "submit_message",
        "submit_tool_result",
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
    creation = await store.read_session_start(**KEY)
    assert creation is not None and creation.config.max_operations_per_run == 10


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

    for session_id, owner in (("session", "owner"), ("other", "second")):
        operation = ToolCallRequestedEvent(
            session_id=session_id, name="echo", operation_id="same-call"
        )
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
        operation = ToolCallRequestedEvent(
            session_id=session_id, name="echo", operation_id="same-call"
        )
        claim = await restarted.claim_tool_call(
            session_id=session_id, owner="new", operation=operation
        )
        assert claim.state == "completed" and claim.result == session_id


def test_concrete_requests_store_identity_and_input_without_an_operation_wrapper():
    model = ModelCallRequestedEvent(**KEY, operation_id="model", prompt="Analyze")
    tool = ToolCallRequestedEvent(
        **KEY, operation_id="tool", name="echo", arguments={"text": "hello"}
    )
    for request in (model, tool):
        payload = request.model_dump(mode="json")
        assert payload["operation_id"] == request.operation_id
        assert not {"operation", "kind", "fingerprint"} & payload.keys()
        assert EVENT_ADAPTER.validate_json(request.model_dump_json()) == request
    assert not hasattr(model, "name") and not hasattr(model, "arguments")
    assert model.prompt == "Analyze" and model.kind == "model"
    assert tool.name == "echo" and tool.arguments == {"text": "hello"} and tool.kind == "tool"


@pytest.mark.parametrize(
    "fields",
    [
        {"operation_id": ""},
        {"prompt": 1},
        {"prompt": ""},
        {"prompt": " \n"},
        {"prompt": "Analyze", "events": []},
        {"messages": [{"role": "user", "content": "Legacy"}]},
        {"arguments": {"prompt": "Analyze"}},
        {"name": "model"},
        {"kind": "model"},
        {"operation": {"kind": "model", "name": "model"}},
    ],
)
def test_model_request_rejects_invalid_or_generic_inputs(fields):
    with pytest.raises(ValidationError):
        ModelCallRequestedEvent(**KEY, **fields)


@pytest.mark.parametrize(
    "call_request,changed",
    [
        (ModelCallRequestedEvent(**KEY, prompt="Analyze"), {"prompt": "Summarize"}),
        (
            ToolCallRequestedEvent(**KEY, name="echo", arguments={"a": 1, "b": 2}),
            {"arguments": {"a": 2, "b": 2}},
        ),
        (ToolCallRequestedEvent(**KEY, name="echo"), {"name": "deploy"}),
    ],
)
def test_request_fingerprint_binds_input_but_not_publication_metadata(call_request, changed):
    published = call_request.model_copy(
        update={
            "event_id": "published",
            "causation_id": "cause",
            "correlation_id": "correlation",
            "parent_event_id": "parent-request",
            "child_key": "child",
            "source_id": "policy",
        }
    )
    assert published.fingerprint == call_request.fingerprint
    assert (
        EVENT_ADAPTER.validate_json(published.model_dump_json()).fingerprint
        == call_request.fingerprint
    )
    assert call_request.model_copy(update=changed).fingerprint != call_request.fingerprint
    assert (
        call_request.model_copy(update={"operation_id": "another"}).fingerprint
        != call_request.fingerprint
    )


def test_tool_request_fingerprint_is_canonical_and_distinguishes_call_family():
    tool = ToolCallRequestedEvent(
        **KEY, operation_id="call", name="echo", arguments={"a": 1, "b": 2}
    )
    reordered = tool.model_copy(update={"arguments": {"b": 2, "a": 1}})
    assert tool.fingerprint == reordered.fingerprint
    assert tool.fingerprint != ModelCallRequestedEvent(**KEY, operation_id="call").fingerprint


async def test_tool_claim_rejects_foreign_request_before_backend_access(tmp_path):
    database = tmp_path / "uninitialized.db"
    store = SqliteRuntimeStore(database)
    request = ToolCallRequestedEvent(session_id="foreign", name="echo")
    with pytest.raises(ValueError, match="different agent session"):
        await store.claim_tool_call(**KEY, owner="owner", operation=request)
    assert not database.exists()


def test_model_input_rejects_a_request_from_another_session():
    from dura_agent.runtime.model_context import build_model_request

    session = AgentSession.from_history(
        (SessionStartedEvent(**KEY, config=AgentSessionConfig(max_operations_per_run=10)),)
    )
    with pytest.raises(ValueError, match="different Session"):
        build_model_request(ModelCallRequestedEvent(session_id="foreign"), session, ())
