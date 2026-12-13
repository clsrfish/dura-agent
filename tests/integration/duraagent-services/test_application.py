"""Service application use cases for Session creation, messaging, and history."""

import asyncio
import json
import sqlite3
from copy import deepcopy
from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock

import pytest

from duraagent.harness.codec import encode_event
from duraagent.harness.domain import ModelToolCall, SessionChoices, UserInputEvent
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.runtime import (
    ModelResponse,
    RunLeaseLostError,
    SessionNotFoundError,
    create_runtime,
)
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.application.runtime import RuntimeEndpoint
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from duraagent.services.protocol import CreateSessionInput, RequestError, SendMessageInput
from tests._support import local_tools
from tests._support.spec import spec


@pytest.fixture
def provider(request):
    return MockModelProvider(getattr(request, "param", []))


@pytest.fixture
async def core(tmp_path, provider):
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(provider.extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    await runtime.start()
    yield RuntimeEndpoint(runtime), runtime, store
    await runtime.close()


@spec(
    given="an unknown session ID",
    when="any operation runs",
    then="session_not_found raises",
)
@pytest.mark.parametrize(
    ("method", "arguments"),
    [
        ("send", {"content": "work"}),
        ("resume", {}),
        ("status", {}),
        ("history", {}),
        ("update_metadata", {"metadata": {"k": "v"}}),
        ("submit_tool_result", {"call_id": "call", "result": {}}),
    ],
)
async def test_missing_session_has_one_protocol_code_on_every_operation(core, method, arguments):
    endpoint, _, store = core
    with pytest.raises(RequestError) as caught:
        await getattr(endpoint, method)(session_id="missing", **arguments)
    error = caught.value
    assert error.code == "session_not_found"
    assert json.loads(json.dumps(error.as_dict())) == {
        "code": "session_not_found",
        "message": "Unknown Session: missing",
    }
    if method != "history":
        assert isinstance(error.__cause__, SessionNotFoundError)
    assert await store.read_history(session_id="missing") == ()


@spec(
    given="invalid request fields",
    when="calling endpoint",
    then="invalid_request fails early",
)
@pytest.mark.parametrize(
    ("method", "arguments"),
    [
        ("create", {"model": ""}),
        ("create", {"model": "mock/vendor/model", "system_prompt": "override"}),
        ("create", {"model": "mock/vendor/model", "system_prompt": 7}),
        ("create", {"model": "mock/vendor/model", "metadata": ["not-an-object"]}),
        ("create", {"model": "mock/vendor/model", "metadata": {"bad": float("nan")}}),
        ("update_metadata", {"metadata": ["not-an-object"]}),
        ("update_metadata", {"metadata": {"bad": float("inf")}}),
        ("update_metadata", {"metadata": {"ok": 1}, "event_id": "   "}),
        ("send", {"content": 7}),
        ("send", {"content": "work", "input_id": ""}),
        ("resume", {"input_id": ""}),
        ("submit_event", {"event": {}}),
        ("submit_tool_result", {"call_id": "", "result": "known"}),
        (
            "submit_tool_result",
            {
                "call_id": "call",
                "result": float("inf"),
            },
        ),
    ],
)
async def test_invalid_request_values_are_rejected_before_storage(
    core, monkeypatch, method, arguments
):
    endpoint, _, store = core
    read = AsyncMock(side_effect=AssertionError("Invalid input reached storage"))
    monkeypatch.setattr(store, "read_history", read)
    with pytest.raises(RequestError) as caught:
        await getattr(endpoint, method)(session_id="session", **arguments)
    assert caught.value.code == "invalid_request"
    assert isinstance(caught.value.__cause__, ValueError)
    read.assert_not_called()


@spec(
    given="a blank session_id",
    when="inspecting or resuming",
    then="invalid_request is raised",
)
@pytest.mark.parametrize("method", ["resume", "status", "history", "update_metadata"])
async def test_inspection_and_resume_validate_the_session_identifier(core, method):
    endpoint, _, _ = core
    extra = {"metadata": {"k": "v"}} if method == "update_metadata" else {}
    with pytest.raises(RequestError) as caught:
        await getattr(endpoint, method)(session_id=" ", **extra)
    assert caught.value.code == "invalid_request"


@spec(
    given="an existing session",
    when="create repeats",
    then="session_exists keeps history",
)
async def test_duplicate_creation_is_a_conflict_not_a_reconfiguration(core):
    endpoint, _, store = core
    await endpoint.create(session_id="session", model="mock/vendor/original")
    before = await store.read_history(session_id="session")
    with pytest.raises(RequestError) as caught:
        await endpoint.create(session_id="session", model="mock/vendor/replacement")
    assert caught.value.code == "session_exists"
    assert await store.read_history(session_id="session") == before


@spec(
    given="a mismatched binding",
    when="inspecting or sending",
    then="reads pass and writes fail",
)
async def test_binding_mismatch_does_not_prevent_inspection_or_admit_input(core):
    endpoint, _, store = core
    await endpoint.create(session_id="session", model="mock/vendor/model")
    differently_bound = RuntimeEndpoint(
        create_runtime(
            store=store,
            tool_executions=store,
            extensions=(
                local_tools.extension(),
                MockModelProvider([], provider_id="other").extension(),
            ),
            default_session_config=SessionChoices(model=MOCK_MODEL),
        )
    )
    assert (await differently_bound.status(session_id="session"))["calls"] == []
    assert await differently_bound.history(session_id="session")
    with pytest.raises(RequestError) as caught:
        await differently_bound.send(session_id="session", content="Do not admit")
    assert caught.value.code == "binding_mismatch"
    with pytest.raises(RequestError) as generic:
        await differently_bound.submit_event(
            session_id="session",
            event=json.loads(encode_event(UserInputEvent(session_id="session", content="Work"))),
        )
    assert generic.value.code == "binding_mismatch"
    assert await store.pending_inputs(session_id="session") == ()


@spec(
    given="corrupt stored state",
    when="admitting input",
    then="ValueError propagates raw",
)
@pytest.mark.parametrize("operation", ["send", "submit_event", "submit_tool_result"])
async def test_ingress_does_not_reclassify_corrupt_stored_state(core, monkeypatch, operation):
    endpoint, _, store = core
    await endpoint.create(session_id="session", model="mock/vendor/model")
    failure = ValueError("Invalid persisted aggregate")
    monkeypatch.setattr(store, "_session", Mock(side_effect=failure))
    arguments = {
        "send": {"content": "Work"},
        "submit_event": {
            "event": json.loads(encode_event(UserInputEvent(session_id="session", content="Work"))),
        },
        "submit_tool_result": {
            "call_id": "call",
            "result": {"answer": True},
        },
    }[operation]
    with pytest.raises(ValueError) as caught:
        await getattr(endpoint, operation)(session_id="session", **arguments)
    assert caught.value is failure
    assert await store.pending_inputs(session_id="session") == ()


@spec(
    given="corrupt prior queued input",
    when="sending",
    then="ValueError is not reclassified",
)
async def test_invalid_prior_queued_input_is_not_reclassified_as_new_input_rejection(
    core, monkeypatch
):
    endpoint, _, store = core
    await endpoint.create(session_id="session", model="mock/vendor/model")
    before = await store.read_history(session_id="session")
    with monkeypatch.context() as patch:
        patch.setattr(
            store,
            "_pending_inputs",
            lambda connection, session_id: (UserInputEvent(session_id="foreign", content="Wrong"),),
        )
        with pytest.raises(ValueError) as caught:
            await endpoint.send(session_id="session", content="Work")
        assert type(caught.value) is ValueError
    assert await store.read_history(session_id="session") == before
    assert await store.pending_inputs(session_id="session") == ()


@spec(
    given="an unknown tool call_id",
    when="submitting a result",
    then="invalid_request raises",
)
async def test_unknown_execution_has_an_explicit_code(core):
    endpoint, _, store = core
    await endpoint.create(session_id="session", model="mock/vendor/model")
    with pytest.raises(RequestError) as caught:
        await endpoint.submit_tool_result(
            session_id="session", call_id="call", result={"answer": True}
        )
    assert caught.value.code == "invalid_request"
    assert await store.pending_inputs(session_id="session") == ()


@spec(
    given="a length-stopped model response",
    when="run",
    then="no partial content is exposed",
)
@pytest.mark.parametrize(
    "provider",
    [
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="partial",
                stop_reason="length",
            ),
        ],
    ],
    indirect=True,
)
async def test_nondefinitive_model_report_cannot_be_exposed_as_a_final_result(core, provider):
    endpoint, runtime, store = core
    await endpoint.create(session_id="session", model="mock/vendor/model")
    assert (await endpoint.send(session_id="session", content="work"))["created"]
    with pytest.raises(ValueError, match="not definitive"):
        await runtime.wait_idle(session_id="session")
    report = await endpoint.status(session_id="session")
    assert report["calls"] == []
    history = await endpoint.history(session_id="session")
    final = history[-1]["event"]["record"]["fields"]
    assert final["content"] is None
    assert "not definitive" in final["error"]
    assert await store.pending_inputs(session_id="session") == ()
    assert len(provider.requests) == 1


@spec(
    given="an active run lease held elsewhere",
    when="resuming",
    then="both inputs stay pending",
)
async def test_busy_run_stays_pending_and_keeps_both_inputs(core):
    endpoint, runtime, store = core
    await endpoint.create(session_id="session", model="mock/vendor/model")
    await runtime.submit_message(session_id="session", content="work", event_id="input")
    assert await store.acquire_run(session_id="session", owner="other", lease_seconds=60)
    try:
        assert (await endpoint.resume(session_id="session"))["created"]
        assert len(await runtime.store.pending_inputs(session_id="session")) == 2
    finally:
        await store.release_run(session_id="session", owner="other")


@spec(
    given="a resume request",
    when="admitted",
    then="it returns without awaiting wait_idle",
)
async def test_admission_does_not_wait_for_execution_authority(core, monkeypatch):
    endpoint, runtime, _ = core
    execute = AsyncMock(side_effect=RunLeaseLostError("Lease expired"))
    await endpoint.create(session_id="session", model="mock/vendor/model")
    monkeypatch.setattr(runtime, "wait_idle", execute)
    receipt = await endpoint.resume(session_id="session")
    assert receipt["created"]
    execute.assert_not_awaited()


@spec(
    given="a storage fault or cancellation on status",
    when="called",
    then="it propagates raw",
)
@pytest.mark.parametrize(
    "failure",
    [
        ValueError("Invalid persisted state"),
        KeyError("corrupt"),
        sqlite3.DatabaseError("Broken storage"),
        TypeError("Implementation bug"),
        asyncio.CancelledError(),
    ],
)
async def test_internal_faults_and_cancellation_are_not_reclassified(core, monkeypatch, failure):
    endpoint, _, store = core
    monkeypatch.setattr(store, "read_snapshot", AsyncMock(side_effect=failure))
    with pytest.raises(type(failure)) as caught:
        await endpoint.status(session_id="session")
    assert caught.value is failure


@spec(
    given="a model failure during execution",
    when="sending",
    then="error records in history",
)
@pytest.mark.parametrize(
    "provider",
    [
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                outcome="failed",
                error="Model declined",
            ),
        ],
    ],
    indirect=True,
)
async def test_failed_execution_is_still_a_result_not_a_request_error(core):
    endpoint, runtime, _ = core
    await endpoint.create(session_id="session", model="mock/vendor/model")
    report = await endpoint.send(session_id="session", content="work")
    assert report["created"]
    await runtime.wait_idle(session_id="session")
    history = await endpoint.history(session_id="session")
    assert history[-1]["event"]["record"]["fields"]["error"] == "Model declined"


@spec(
    given="status and history payloads",
    when="mutated by callers",
    then="later reads stay intact",
)
async def test_runtime_endpoint_returns_detached_json_data(tmp_path):
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="one", name="add", arguments={"left": 2, "right": 3}
                    ),
                ),
            ),
        ]
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            local_tools.extension(),
            builtin(require_approval=("add",)),
            provider.extension(),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    await runtime.start()
    connection = RuntimeEndpoint(runtime)
    with pytest.raises(RequestError) as error:
        await connection.send(session_id="missing", content="Do not implicitly create")
    assert error.value.code == "session_not_found"
    assert await store.read_history(session_id="missing") == ()
    create_input: CreateSessionInput = {
        "session_id": "session",
        "model": "mock/vendor/model",
    }
    created = await connection.create(**create_input)
    assert json.loads(json.dumps(created, allow_nan=False)) == created
    send_input: SendMessageInput = {
        "session_id": "session",
        "content": "Add 2 and 3",
        "input_id": "input",
    }
    receipt = await connection.send(**send_input)
    assert receipt == {"session_id": "session", "created": True, "event_id": "input"}
    await runtime.wait_idle(session_id="session")
    waiting = await connection.status(session_id="session")
    assert json.loads(json.dumps(waiting, allow_nan=False)) == waiting
    original = deepcopy(waiting)
    inquiry = next(
        call for call in waiting["calls"] if call["kind"] == "tool" and call["start"] is not None
    )
    start = inquiry["start"]
    assert start is not None
    start.clear()
    inquiry["request"].clear()
    waiting["config"]["model"]["name"] = "changed"
    refreshed = await connection.status(session_id="session")
    assert refreshed == original
    history = await connection.history(session_id="session")
    assert json.loads(json.dumps(history, allow_nan=False)) == history
    history[0]["event"].clear()
    assert (await connection.history(session_id="session"))[0]["event"]
    assert len(provider.requests) == 1
    await runtime.close()


@spec(
    given="metadata patches",
    when="replayed with same event_id",
    then="updates stay idempotent",
)
async def test_create_with_metadata_and_update_metadata_are_durable_and_idempotent(core):
    endpoint, _, store = core
    created = await endpoint.create(
        session_id="meta",
        model="mock/vendor/model",
        metadata={"keep": 1, "drop": "old", "nested": {"a": True}},
    )
    assert created["metadata"] == {"keep": 1, "drop": "old", "nested": {"a": True}}

    updated = await endpoint.update_metadata(
        session_id="meta",
        metadata={"drop": None, "added": "new"},
        event_id="meta-evt-1",
    )
    assert updated["session_id"] == "meta"
    assert updated["model"] == "mock/vendor/model"
    assert updated["metadata"] == {"keep": 1, "nested": {"a": True}, "added": "new"}
    assert updated["execution_state"] == "idle"
    assert updated["waiting_call_count"] == 0
    assert updated["pending_input_count"] == 0
    assert updated["created_at"] <= updated["updated_at"]
    history_after_first = await store.read_history(session_id="meta")
    assert len(history_after_first) == 2

    # Idempotent replay with the same event_id does not append another event
    replayed = await endpoint.update_metadata(
        session_id="meta",
        metadata={"drop": None, "added": "new"},
        event_id="meta-evt-1",
    )
    assert replayed == updated
    assert await store.read_history(session_id="meta") == history_after_first

    # Returned summary metadata is detached from internal state
    replayed["metadata"]["nested"] = "mutated"
    listed = await endpoint.sessions()
    assert len(listed) == 1
    assert listed[0]["metadata"] == {"keep": 1, "nested": {"a": True}, "added": "new"}
