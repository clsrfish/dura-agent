import asyncio
import json
import sqlite3
from copy import deepcopy
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest

import duraagent.harness.extensions.arithmetic as arithmetic_extension
from duraagent.harness.domain import ToolProposal
from duraagent.harness.runtime import (
    ConfirmationRejectedError,
    ModelResponse,
    RunLeaseLostError,
    SessionNotFoundError,
    create_runtime,
)
from duraagent.harness.testing import MockModelProvider
from duraagent.services.application.runtime import RuntimeEndpoint
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from duraagent.services.protocol import RequestError, RuntimeProtocol


@pytest.fixture
async def core(tmp_path):
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=MockModelProvider([]),
    )
    await runtime.initialize()
    return RuntimeEndpoint(runtime), runtime, store


@pytest.mark.parametrize(
    ("method", "arguments"),
    [
        ("send", {"content": "work"}),
        ("resume", {}),
        ("status", {}),
        ("history", {}),
        ("answer", {"question_id": "question", "value": True}),
        ("confirm", {"call_id": "call", "outcome": "succeeded", "result": "known"}),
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


@pytest.mark.parametrize(
    ("method", "arguments"),
    [
        ("create", {"model": ""}),
        ("create", {"model": "github_copilot/model", "system_prompt": 7}),
        ("send", {"content": 7}),
        ("send", {"content": "work", "input_id": ""}),
        ("answer", {"question_id": "", "value": True}),
        ("answer", {"question_id": "question", "value": float("nan")}),
        ("confirm", {"call_id": "", "outcome": "succeeded", "result": "known"}),
        ("confirm", {"call_id": "call", "outcome": "unknown", "result": "known"}),
        ("confirm", {"call_id": "call", "outcome": "succeeded", "result": float("inf")}),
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


@pytest.mark.parametrize("method", ["resume", "status", "history"])
async def test_inspection_and_resume_validate_the_session_identifier(core, method):
    endpoint, _, _ = core
    with pytest.raises(RequestError) as caught:
        await getattr(endpoint, method)(session_id=" ")
    assert caught.value.code == "invalid_request"


async def test_duplicate_creation_is_a_conflict_not_a_reconfiguration(core):
    endpoint, _, store = core
    await endpoint.create(session_id="session", model="github_copilot/original")
    before = await store.read_history(session_id="session")
    with pytest.raises(RequestError) as caught:
        await endpoint.create(session_id="session", model="github_copilot/replacement")
    assert caught.value.code == "session_exists"
    assert await store.read_history(session_id="session") == before


async def test_binding_mismatch_does_not_prevent_inspection_or_admit_input(core):
    endpoint, _, store = core
    await endpoint.create(session_id="session", model="github_copilot/model")
    differently_bound = RuntimeEndpoint(
        create_runtime(
            store=store,
            tool_executions=store,
            provider=MockModelProvider([]),
            extensions=(arithmetic_extension.arithmetic(),),
        )
    )
    assert (await differently_bound.status(session_id="session"))["state"] == "idle"
    assert await differently_bound.history(session_id="session")
    with pytest.raises(RequestError) as caught:
        await differently_bound.send(session_id="session", content="Do not admit")
    assert caught.value.code == "binding_mismatch"
    assert await store.pending_inputs(session_id="session") == ()


async def test_closed_or_foreign_question_has_an_explicit_code(core):
    endpoint, _, store = core
    await endpoint.create(session_id="session", model="github_copilot/model")
    with pytest.raises(RequestError) as caught:
        await endpoint.answer(session_id="session", question_id="not-open", value=True)
    assert caught.value.code == "question_not_open"
    assert await store.pending_inputs(session_id="session") == ()


async def test_confirmation_rejection_preserves_state_and_allows_correct_confirmation(core):
    endpoint, runtime, store = core
    runtime.provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="partial",
                stop_reason="length",
            ),
        ]
    )
    await endpoint.create(session_id="session", model="github_copilot/model")
    report = await endpoint.send(session_id="session", content="work")
    assert report["state"] == "unresolved"
    call_id = report["active_calls"][0]["call_id"]
    before = await store.read_history(session_id="session")
    with pytest.raises(RequestError) as caught:
        await endpoint.confirm(
            session_id="session",
            call_id=call_id,
            outcome="succeeded",
            result=5,
        )
    assert caught.value.code == "confirmation_rejected"
    assert isinstance(caught.value.__cause__, ConfirmationRejectedError)
    assert await store.read_history(session_id="session") == before
    confirmed = await endpoint.confirm(
        session_id="session",
        call_id=call_id,
        outcome="succeeded",
        result="known answer",
    )
    assert confirmed["state"] == "idle"
    assert confirmed["latest_model_result"]["content"] == "known answer"
    assert len(runtime.provider.requests) == 1


async def test_busy_run_stays_pending_but_confirmation_reports_execution_conflict(core):
    endpoint, runtime, store = core
    await endpoint.create(session_id="session", model="github_copilot/model")
    await runtime.submit_message(session_id="session", content="work", event_id="input")
    assert await store.acquire_run(session_id="session", owner="other", lease_seconds=60)
    try:
        assert (await endpoint.resume(session_id="session"))["state"] == "pending"
        with pytest.raises(RequestError) as caught:
            await endpoint.confirm(
                session_id="session",
                call_id="call",
                outcome="succeeded",
                result="known",
            )
        assert caught.value.code == "execution_conflict"
        assert isinstance(caught.value.__cause__, RunLeaseLostError)
    finally:
        await store.release_run(session_id="session", owner="other")


async def test_run_lease_loss_is_reported_without_retrying(core, monkeypatch):
    endpoint, runtime, _ = core
    execute = AsyncMock(side_effect=RunLeaseLostError("Lease expired"))
    monkeypatch.setattr(runtime, "run", execute)
    with pytest.raises(RequestError) as caught:
        await endpoint.resume(session_id="session")
    assert caught.value.code == "execution_conflict"
    execute.assert_awaited_once_with(session_id="session")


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


async def test_failed_execution_is_still_a_result_not_a_request_error(core):
    endpoint, runtime, _ = core
    runtime.provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                outcome="failed",
                error="Model declined",
            ),
        ]
    )
    await endpoint.create(session_id="session", model="github_copilot/model")
    report = await endpoint.send(session_id="session", content="work")
    assert report["state"] == "failed"
    assert report["latest_model_result"]["error"] == "Model declined"


def test_error_view_is_detached_and_has_a_stable_code():
    error = RequestError(code="invalid_request", message="Invalid value")
    view = error.as_dict()
    view["message"] = "Changed by caller"
    assert error.message == "Invalid value"
    assert str(error) == "[invalid_request] Invalid value"


async def test_runtime_endpoint_returns_detached_json_data(tmp_path):
    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ToolProposal(proposal_id="one", name="add", arguments={"left": 2, "right": 3}),
                ),
            ),
        ]
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(arithmetic_extension.approved_arithmetic(),),
    )
    await runtime.initialize()
    connection: RuntimeProtocol = RuntimeEndpoint(runtime)
    with pytest.raises(RequestError) as error:
        await connection.send(session_id="missing", content="Do not implicitly create")
    assert error.value.code == "session_not_found"
    assert await store.read_history(session_id="missing") == ()
    created = await connection.create(session_id="session", model="github_copilot/model")
    assert json.loads(json.dumps(created, allow_nan=False)) == created
    waiting = await connection.send(session_id="session", content="Add 2 and 3", input_id="input")
    assert waiting["state"] == "waiting"
    assert json.loads(json.dumps(waiting, allow_nan=False)) == waiting
    original = deepcopy(waiting)
    waiting["questions"][0]["value"]["arguments"]["left"] = 999
    waiting["active_calls"][0]["dependencies"].clear()
    waiting["choices"]["model"]["name"] = "changed"
    refreshed = await connection.status(session_id="session")
    original.pop("admission")
    assert refreshed == original
    history = await connection.history(session_id="session")
    assert json.loads(json.dumps(history, allow_nan=False)) == history
    history[0]["event"].clear()
    assert (await connection.history(session_id="session"))[0]["event"]
    assert len(provider.requests) == 1
