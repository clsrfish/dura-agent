"""Receipt admission idempotency and concurrent turn serialization."""

import asyncio
import json
import logging
from dataclasses import replace
from datetime import UTC, datetime
from threading import Barrier
from typing import cast

import pytest

from duraagent.clients.cli import console
from duraagent.clients.cli.transport import Connection
from duraagent.harness.domain import (
    ModelToolCall,
    SessionChoices,
    ToolResponse,
    UserInputEvent,
)
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.runtime import ModelResponse, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.application.runtime import RuntimeEndpoint
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from duraagent.services.protocol import RequestError
from tests._support import local_tools
from tests._support.spec import spec


@pytest.fixture
async def waiting(tmp_path, monkeypatch):
    effects = []
    add = local_tools.add

    async def counted_add(arguments, context):
        effects.append((arguments.left, arguments.right))
        return await add(arguments, context)

    monkeypatch.setattr(local_tools, "add", counted_add)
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
            ModelResponse(session_id="template", call_id="template", content="finished"),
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
    endpoint = RuntimeEndpoint(runtime)
    try:
        await endpoint.create(session_id="session", model="mock/vendor/model")
        assert (await endpoint.send(session_id="session", content="Add 2 and 3"))["created"]
        await runtime.wait_idle(session_id="session")
        session = await runtime.inspect(session_id="session")
        inquiry = next(
            call
            for call in session.calls.values()
            if call.request.kind == "tool" and not call.finished and call.start is not None
        )
    finally:
        await runtime.close()
    yield runtime, store, provider, effects, inquiry
    await runtime.close()


def report(inquiry, value):
    return ToolResponse(
        session_id="session",
        call_id=inquiry.request.call_id,
        result={"answer": value},
    )


@pytest.fixture
def console_stderr(capsys):
    """Keep embedded console diagnostics on stderr under pytest's logging capture."""
    logger = logging.getLogger(console.__name__)
    handler = logging.StreamHandler()
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()


@spec(
    given="concurrent tool receipts",
    when="equal or conflicting",
    then="only conflicts fail",
)
@pytest.mark.parametrize("values", [(True, True), (False, False), (True, False)])
async def test_concurrent_receipts_deduplicate_equal_results_and_reject_conflicts(waiting, values):
    runtime, store, provider, effects, inquiry = waiting
    gate = Barrier(2, timeout=5)

    def submit(value):
        independent = SqliteStore(location=store.path.parent, now=lambda: datetime.now(UTC))
        gate.wait()
        return asyncio.run(
            independent.admit_response(session_id="session", response=report(inquiry, value))
        )

    outcomes = await asyncio.gather(
        *(asyncio.to_thread(submit, value) for value in values),
        return_exceptions=True,
    )
    admissions = [item for item in outcomes if not isinstance(item, BaseException)]
    conflicts = [item for item in outcomes if isinstance(item, ValueError)]
    assert sum(item.created for item in admissions) == 1
    assert len(conflicts) == int(values[0] != values[1]), outcomes
    winner = next(item for item in admissions if item.created)
    assert isinstance(winner.response, ToolResponse)
    assert isinstance(winner.response.result, dict)
    assert await store.read_response(session_id="session", call_id=inquiry.request.call_id) == (
        winner.response
    )
    assert effects == []
    await runtime.start()
    await runtime.activate(session_id="session")
    await runtime.wait_idle(session_id="session")
    assert effects == ([(2, 3)] if winner.response.result["answer"] else [])
    assert len(provider.requests) == 2
    assert await store.pending_inputs(session_id="session") == ()
    duplicate = await store.admit_response(
        session_id="session",
        response=winner.response,
        response_id=winner.response_id,
    )
    assert duplicate.created is False
    assert duplicate.response_id == winner.response_id
    assert duplicate.response == winner.response
    with pytest.raises(ValueError, match="Conflicting"):
        await store.admit_response(
            session_id="session",
            response=replace(
                winner.response,
                result={"answer": not winner.response.result["answer"]},
            ),
            response_id=winner.response_id,
        )
    assert len(provider.requests) == 2


@spec(
    given="a receipt conflict in console",
    when="submitted",
    then="console stays connected",
)
@pytest.mark.usefixtures("console_stderr")
async def test_console_remains_connected_after_receipt_conflict(waiting, capsys):
    runtime, store, provider, effects, inquiry = waiting
    prefix = f"shared session receipt session {inquiry.request.call_id}"

    async def commands():
        yield prefix + """ '{"answer":true}'"""
        yield prefix + """ '{"answer":false}'"""
        yield "shared session status session"
        yield "quit"

    await console.run({"shared": cast(Connection, RuntimeEndpoint(runtime))}, commands())
    output = capsys.readouterr()
    assert "[invalid_request]" in output.err
    receipt, end = json.JSONDecoder().raw_decode(output.out)
    resource = json.loads(output.out[end:])
    assert receipt["created"] and receipt["session_id"] == "session"
    assert any(call["call_id"] == inquiry.request.call_id for call in resource["calls"])
    assert resource["pending_inputs"] == []
    stored = await store.read_response(session_id="session", call_id=inquiry.request.call_id)
    assert stored is not None and stored.result == {"answer": True}
    assert effects == []
    await runtime.start()
    await runtime.activate(session_id="session")
    await runtime.wait_idle(session_id="session")
    assert effects == [(2, 3)] and len(provider.requests) == 2


@spec(
    given="an invalid tool receipt",
    when="submitted",
    then="history and queue stay unchanged",
)
@pytest.mark.parametrize(
    "changes",
    [
        {"call_id": "wrong-call"},
        {"call_id": "start-event"},
        {"result": {}},
        {"result": {"answer": True, "extra": 1}},
        {"outcome": "unknown"},
    ],
)
async def test_invalid_receipt_is_rejected_without_changing_history_or_queue(waiting, changes):
    runtime, store, _, effects, inquiry = waiting
    before = await store.read_history(session_id="session")
    incoming = report(inquiry, True)
    if changes == {"call_id": "start-event"}:
        changes = {"call_id": inquiry.start.event_id}
    incoming = replace(incoming, **changes)
    with pytest.raises((ValueError, KeyError)):
        await runtime.submit_response(session_id="session", response=incoming)
    assert await store.read_history(session_id="session") == before
    assert await store.pending_inputs(session_id="session") == ()
    assert effects == []


@spec(
    given="a queued message event_id",
    when="admitting a receipt with it",
    then="ValueError",
)
@pytest.mark.parametrize("report_first", [False, True])
async def test_receipt_retry_cannot_use_another_inputs_identity(waiting, report_first):
    _, store, _, effects, inquiry = waiting
    receipt = report(inquiry, True)
    message = UserInputEvent(session_id="session", content="Next")
    if report_first:
        await store.admit_response(session_id="session", response=receipt)
        await store.enqueue(session_id="session", item=message)
    else:
        await store.enqueue(session_id="session", item=message)
        await store.admit_response(session_id="session", response=receipt)
    before = await store.read_snapshot(session_id="session")
    with pytest.raises(ValueError):
        await store.admit_response(
            session_id="session", response=receipt, response_id=message.event_id
        )
    assert await store.read_snapshot(session_id="session") == before
    assert effects == []


@spec(
    given="another session's call_id",
    when="submitting a receipt",
    then="invalid_request",
)
async def test_receipt_for_another_session_is_not_admitted(waiting):
    runtime, store, _, _, inquiry = waiting
    endpoint = RuntimeEndpoint(runtime)
    await endpoint.create(session_id="other", model="mock/vendor/model")
    with pytest.raises(RequestError) as caught:
        await endpoint.submit_tool_result(
            session_id="other",
            call_id=inquiry.request.call_id,
            result={"answer": True},
        )
    assert caught.value.code == "invalid_request"
    assert await store.pending_inputs(session_id="other") == ()
    assert await store.pending_inputs(session_id="session") == ()
