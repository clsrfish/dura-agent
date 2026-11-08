import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from threading import Barrier

import pytest

import duraagent.harness.extensions.arithmetic as arithmetic_extension
from duraagent.clients.cli import console
from duraagent.harness.domain import AnswerEvent, ToolProposal, ToolResultEvent
from duraagent.harness.extensions.api import CallContributions, Extension
from duraagent.harness.runtime import (
    AnswerRejectedError,
    Continue,
    ModelResponse,
    create_runtime,
)
from duraagent.harness.runtime._contracts import Admission
from duraagent.harness.testing import MockModelProvider
from duraagent.services.application.runtime import RuntimeEndpoint
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from duraagent.services.protocol import RequestError


@pytest.fixture
async def waiting(tmp_path, monkeypatch):
    effects = []
    add = arithmetic_extension.add

    async def counted_add(arguments):
        effects.append((arguments.left, arguments.right))
        return await add(arguments)

    monkeypatch.setattr(arithmetic_extension, "add", counted_add)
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
            ModelResponse(session_id="template", call_id="template", content="finished"),
        ]
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(arithmetic_extension.approved_arithmetic(),),
    )
    await runtime.initialize()
    endpoint = RuntimeEndpoint(runtime)
    await endpoint.create(session_id="session", model="github_copilot/model")
    assert (await endpoint.send(session_id="session", content="Add 2 and 3"))["state"] == "waiting"
    question = (await runtime.inspect(session_id="session")).required_questions[0]
    return runtime, store, provider, effects, question


@pytest.mark.parametrize("values", [(True, True), (False, False), (True, False)])
async def test_concurrent_clients_get_one_admission_and_one_protocol_rejection(
    waiting, monkeypatch, values
):
    runtime, store, provider, effects, question = waiting
    peer_store = SqliteStore(location=store.path.parent, now=lambda: datetime.now(UTC))
    peer = create_runtime(
        store=peer_store,
        tool_executions=peer_store,
        provider=provider,
        extensions=(arithmetic_extension.approved_arithmetic(),),
    )
    endpoints = [RuntimeEndpoint(runtime), RuntimeEndpoint(peer)]
    barrier = asyncio.Barrier(2)
    enqueue = SqliteStore.enqueue

    async def synchronized_enqueue(self, *, session_id, item):
        if isinstance(item, AnswerEvent):
            await asyncio.wait_for(barrier.wait(), timeout=5)
        return await enqueue(self, session_id=session_id, item=item)

    monkeypatch.setattr(SqliteStore, "enqueue", synchronized_enqueue)
    before = await store.read_history(session_id="session")
    assert await store.acquire_run(session_id="session", owner="held", lease_seconds=60)
    try:
        results = await asyncio.gather(
            *(
                endpoint.answer(session_id="session", question_id=question.event_id, value=value)
                for endpoint, value in zip(endpoints, values, strict=True)
            ),
            return_exceptions=True,
        )
        admitted = [result for result in results if isinstance(result, dict)]
        rejected = [result for result in results if isinstance(result, RequestError)]
        assert len(admitted) == len(rejected) == 1, results
        assert rejected[0].code == "answer_rejected"
        pending = await store.pending_inputs(session_id="session")
        assert len(pending) == 1 and isinstance(pending[0], AnswerEvent)
        assert admitted[0]["admission"] == {"created": True, "event_id": pending[0].event_id}
        assert await store.read_history(session_id="session") == before
        assert effects == []
    finally:
        await store.release_run(session_id="session", owner="held")
    monkeypatch.setattr(SqliteStore, "enqueue", enqueue)
    resumed_store = SqliteStore(location=store.path.parent, now=lambda: datetime.now(UTC))
    resumed = create_runtime(
        store=resumed_store,
        tool_executions=resumed_store,
        provider=provider,
        extensions=(arithmetic_extension.approved_arithmetic(),),
    )
    final = await RuntimeEndpoint(resumed).resume(session_id="session")
    assert final["state"] == "idle"
    history = (await resumed.inspect(session_id="session")).history
    answers = [event for event in history if isinstance(event, AnswerEvent)]
    assert answers == list(pending)
    results = [event for event in history if isinstance(event, ToolResultEvent)]
    assert len(results) == 1
    assert results[0].outcome == ("succeeded" if pending[0].value else "failed")
    assert effects == ([(2, 3)] if pending[0].value else [])
    assert await resumed_store.pending_inputs(session_id="session") == ()
    await RuntimeEndpoint(resumed).resume(session_id="session")
    assert len(provider.requests) == 2


async def test_independent_transactions_admit_only_one_answer_and_preserve_identity_retries(
    waiting,
):
    runtime, store, provider, effects, question = waiting
    gate = Barrier(2, timeout=5)

    def submit(value):
        independent = SqliteStore(location=store.path.parent, now=lambda: datetime.now(UTC))
        answer = question.answer(question.answer_kind, value)
        gate.wait()
        return asyncio.run(independent.enqueue(session_id="session", item=answer))

    outcomes = await asyncio.gather(
        asyncio.to_thread(submit, True),
        asyncio.to_thread(submit, False),
        return_exceptions=True,
    )
    admitted = [item for item in outcomes if isinstance(item, Admission)]
    rejected = [item for item in outcomes if isinstance(item, AnswerRejectedError)]
    assert len(admitted) == len(rejected) == 1, outcomes
    winner = admitted[0].item
    assert isinstance(winner, AnswerEvent)
    assert await store.pending_inputs(session_id="session") == (winner,)
    retry = replace(winner, value=not winner.value)
    assert await store.enqueue(session_id="session", item=retry) == Admission(
        created=False,
        item=winner,
    )
    await runtime.run(session_id="session")
    assert await store.enqueue(session_id="session", item=retry) == Admission(
        created=False,
        item=winner,
    )
    before = await store.read_history(session_id="session")
    with pytest.raises(AnswerRejectedError):
        await store.enqueue(
            session_id="session",
            item=question.answer(question.answer_kind, winner.value),
        )
    assert await store.read_history(session_id="session") == before
    assert await store.pending_inputs(session_id="session") == ()
    await runtime.run(session_id="session")
    assert effects == ([(2, 3)] if winner.value else [])
    assert len(provider.requests) == 2


async def test_console_remains_connected_after_an_answer_admission_conflict(waiting, capsys):
    runtime, store, provider, effects, question = waiting

    async def commands():
        yield f"shared answer session {question.event_id} true"
        yield f"shared answer session {question.event_id} false"
        yield "shared status session"
        yield "quit"

    assert await store.acquire_run(session_id="session", owner="held", lease_seconds=60)
    try:
        await console.run({"shared": RuntimeEndpoint(runtime)}, commands())
        output = capsys.readouterr()
        assert "[answer_rejected]" in output.err
        assert output.out.count('"state": "waiting"') == 2
        pending = await store.pending_inputs(session_id="session")
        assert len(pending) == 1 and pending[0].value is True
        assert effects == []
    finally:
        await store.release_run(session_id="session", owner="held")
    assert (await RuntimeEndpoint(runtime).resume(session_id="session"))["state"] == "idle"
    assert effects == [(2, 3)] and len(provider.requests) == 2


@pytest.mark.parametrize(
    "changes",
    [
        {"name": "wrong-kind"},
        {"origin_id": "wrong-origin"},
        {"data_version": 2},
    ],
)
async def test_answer_context_mismatch_is_rejected_without_changing_the_queue(waiting, changes):
    runtime, store, _, _, question = waiting
    before = await store.read_history(session_id="session")
    answer = replace(question.answer(question.answer_kind, True), **changes)
    with pytest.raises(AnswerRejectedError) as caught:
        await runtime.submit_event(answer)
    assert isinstance(caught.value.__cause__, ValueError)
    assert await store.read_history(session_id="session") == before
    assert await store.pending_inputs(session_id="session") == ()


async def test_invalid_prior_queued_state_is_not_reported_as_a_new_answer_rejection(
    waiting, monkeypatch
):
    _, store, _, _, question = waiting
    before = await store.read_history(session_id="session")
    invalid_pending = tuple(question.answer(question.answer_kind, value) for value in (True, False))
    with monkeypatch.context() as patch:
        patch.setattr(store, "_pending_inputs", lambda connection, session_id: invalid_pending)
        with pytest.raises(ValueError) as caught:
            await store.enqueue(
                session_id="session",
                item=question.answer(question.answer_kind, True),
            )
        assert type(caught.value) is ValueError
    assert await store.read_history(session_id="session") == before
    assert await store.pending_inputs(session_id="session") == ()


async def test_open_question_without_a_required_dependency_is_a_request_rejection(tmp_path):
    entered, release = asyncio.Event(), asyncio.Event()

    class InformationalQuestion:
        id, version, phases, binding = "information", "1", ("before",), {}

        async def intercept(self, context):
            return Continue(
                events=(
                    context.question("information", None, answer_kind="reply", answer_version=1),
                )
            )

    class PausedProvider:
        async def complete(self, context):
            entered.set()
            await release.wait()
            return ModelResponse(
                session_id=context.session_id,
                call_id=context.request.call_id,
                content="done",
            )

    store = SqliteStore(location=tmp_path, now=lambda: datetime.now(UTC))
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=PausedProvider(),
        extensions=(
            Extension(
                id="information",
                version="1",
                model_call=CallContributions(interceptors=(InformationalQuestion(),)),
            ),
        ),
    )
    await runtime.initialize()
    endpoint = RuntimeEndpoint(runtime)
    await endpoint.create(session_id="session", model="github_copilot/model")
    executing = asyncio.create_task(endpoint.send(session_id="session", content="work"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        report = await endpoint.status(session_id="session")
        question = report["questions"][0]
        assert question["required"] is False
        with pytest.raises(RequestError) as caught:
            await endpoint.answer(
                session_id="session",
                question_id=question["question_id"],
                value=True,
            )
        assert caught.value.code == "answer_rejected"
        assert await store.pending_inputs(session_id="session") == ()
    finally:
        release.set()
        await asyncio.wait_for(executing, timeout=5)
    assert (await executing)["state"] == "idle"
