"""Persisted Session identity discovery through storage, HTTP and the standalone CLI."""

import asyncio
import json
import os
import sys
from unittest.mock import AsyncMock

import pytest
from aiohttp import ClientSession

from duraagent.clients.cli.transport import HttpConnection, ServiceError
from duraagent.harness.domain import ModelToolCall, SessionCreatedEvent
from duraagent.harness.runtime import ModelResponse, SessionBindingError
from duraagent.harness.testing import MockModelProvider
from duraagent.services.protocol import RequestError

TOKEN = "test-only-service-token-not-a-credential"

pytestmark = pytest.mark.contract


def client(url, runtime="main", token=TOKEN):
    return HttpConnection(url, runtime=runtime, token=token)


@pytest.mark.requirement("SVC-006")
@pytest.mark.mechanism("RuntimeStore")
@pytest.mark.diagram("services/protocol/session-interaction.sequence:discovery")
async def test_store_directory_is_complete_sorted_unique_and_survives_reopening(make_store):
    """Given persisted identities, when reopening their store, then list each in lexical order."""
    store = make_store()
    await store.initialize()
    assert await store.list_sessions() == ()
    identities = ("z", "\u4f1a\u8bdd", "a/b", "A", "a", "..", "a%2Fb")
    for session_id in identities:
        assert await store.create_session(event=SessionCreatedEvent(session_id=session_id))
    assert not await store.create_session(event=SessionCreatedEvent(session_id="z"))
    expected = tuple(sorted(identities))
    assert await store.list_sessions() == expected
    reopened = make_store()
    await reopened.initialize()
    assert await reopened.list_sessions() == expected


@pytest.mark.requirement("SVC-006", "SVC-002")
@pytest.mark.diagram("services/protocol/session-interaction.sequence:discovery")
async def test_http_directory_uses_the_selected_store_not_runtime_residency(
    make_runtime, make_store, serve
):
    """Given separate and shared stores, when creating through HTTP, then discover by store."""
    main, _ = await make_runtime(MockModelProvider([]), store=make_store("shared"))
    alias, _ = await make_runtime(MockModelProvider([]), store=make_store("shared"))
    other, _ = await make_runtime(MockModelProvider([]), store=make_store("other"))
    url = await serve({"main": main, "alias": alias, "other": other})
    assert await client(url).sessions() == []
    assert await client(url, "alias").sessions() == []
    for session_id in ("z", "a/b", "A", "a", "\u4f1a\u8bdd"):
        await client(url).create(session_id=session_id, model="mock/vendor/model")
    await client(url, "other").create(session_id="other-only", model="mock/vendor/model")
    expected_ids = ["A", "a", "a/b", "z", "\u4f1a\u8bdd"]
    main_sessions = await client(url).sessions()
    alias_sessions = await client(url, "alias").sessions()
    other_sessions = await client(url, "other").sessions()
    assert [item["session_id"] for item in main_sessions] == expected_ids
    assert alias_sessions == main_sessions
    assert [item["session_id"] for item in other_sessions] == ["other-only"]
    assert all(
        item["model"] == "mock/vendor/model"
        and item["metadata"] == {}
        and item["execution_state"] == "idle"
        and item["waiting_call_count"] == 0
        and item["pending_input_count"] == 0
        for item in main_sessions
    )
    async with (
        ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as http,
        http.get(url + "/v1/runtimes/main/sessions") as result,
    ):
        assert result.status == 200 and await result.json() == main_sessions
    assert (await alias.inspect_activation(session_id="z")).state == "absent"


@pytest.mark.requirement("SVC-006", "SVC-002")
@pytest.mark.diagram("services/protocol/session-interaction.sequence:discovery")
async def test_reopened_directory_includes_idle_settled_and_external_waiting_without_replay(
    make_runtime, external_tool, serve, monkeypatch
):
    """Given retired work and an external wait, when listed with new bindings, then never replay."""
    provider = MockModelProvider(
        [
            ModelResponse(session_id="template", call_id="template", content="done"),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(ModelToolCall(tool_call_id="tool", name="external", arguments={}),),
            ),
        ]
    )
    original, store = await make_runtime(provider, extensions=(external_tool,))
    await original.create_session(session_id="idle")
    for session_id in ("settled", "waiting"):
        await original.submit_message(session_id=session_id, content="Work")
        await original.run(session_id=session_id)
    settled = await original.inspect(session_id="settled")
    waiting = await original.inspect(session_id="waiting")
    assert settled.quiescent and settled.calls == {}
    assert waiting.active_call.start is not None and waiting.active_call.result is None
    assert await store.pending_sessions() == ()
    identities = ("idle", "settled", "waiting")
    snapshots = {
        identity: await store.read_snapshot(session_id=identity) for identity in identities
    }
    turns = {identity: await store.read_turn(session_id=identity) for identity in identities}
    await original.close()

    reader_provider = MockModelProvider([])
    reopened, reader_store = await make_runtime(reader_provider)
    with pytest.raises(SessionBindingError):
        await reopened.restore(session_id="waiting")
    url = await serve({"main": reopened})
    with monkeypatch.context() as patch:
        forbidden = []
        for target, names in (
            (reader_store, ("read_history", "read_snapshot", "enqueue", "acquire_run", "append")),
            (reopened, ("inspect", "inspect_state", "restore", "activate", "run", "submit_event")),
            (reader_provider, ("models",)),
        ):
            for name in names:
                operation = AsyncMock(side_effect=AssertionError(f"Discovery must not call {name}"))
                patch.setattr(target, name, operation)
                forbidden.append(operation)
        summaries = await client(url).sessions()
        assert [item["session_id"] for item in summaries] == list(identities)
        by_id = {item["session_id"]: item for item in summaries}
        assert by_id["idle"]["execution_state"] == "idle"
        assert by_id["settled"]["execution_state"] == "idle"
        assert by_id["waiting"]["execution_state"] == "waiting"
        assert by_id["waiting"]["waiting_call_count"] == 1
        for operation in forbidden:
            operation.assert_not_awaited()
    for identity in identities:
        assert await reader_store.read_snapshot(session_id=identity) == snapshots[identity]
        assert await reader_store.read_turn(session_id=identity) == turns[identity]
        assert (await reopened.inspect_activation(session_id=identity)).state == "absent"
    assert reader_provider.requests == []
    assert len(provider.requests) == 2


@pytest.mark.requirement("SVC-006")
@pytest.mark.diagram("services/protocol/session-interaction.sequence:discovery")
async def test_directory_does_not_consume_pending_input_or_take_execution_authority(make_runtime):
    """Given queued work with an execution owner, when listing, then preserve all durable work."""
    provider = MockModelProvider([])
    runtime, store = await make_runtime(provider)
    await runtime.submit_message(session_id="pending", content="Work", event_id="input")
    assert await store.acquire_run(session_id="pending", owner="held", lease_seconds=60)
    before = await store.read_snapshot(session_id="pending")
    turn = await store.read_turn(session_id="pending")
    try:
        assert await store.list_sessions() == ("pending",)
        assert await store.read_snapshot(session_id="pending") == before
        assert await store.read_turn(session_id="pending") == turn
        assert not await store.acquire_run(session_id="pending", owner="other", lease_seconds=60)
        assert (await runtime.inspect_activation(session_id="pending")).state == "absent"
        assert provider.requests == []
    finally:
        await store.release_run(session_id="pending", owner="held")


@pytest.mark.requirement("SVC-006", "SVC-005")
@pytest.mark.diagram("services/protocol/session-interaction.sequence:discovery")
async def test_directory_authentication_precedes_runtime_lookup_and_storage(
    make_runtime, serve, monkeypatch
):
    """Given missing authority or Runtime, when listing, then reject without querying storage."""
    runtime, store = await make_runtime(MockModelProvider([]))
    url = await serve({"main": runtime})
    listing = AsyncMock(side_effect=AssertionError("Rejected requests must not read the store"))
    monkeypatch.setattr(store, "read_snapshots", listing)
    for runtime_name in ("main", "missing"):
        with pytest.raises(RequestError) as denied:
            await client(url, runtime_name, token="wrong").sessions()
        assert denied.value.code == "unauthorized"
        async with (
            ClientSession() as http,
            http.get(f"{url}/v1/runtimes/{runtime_name}/sessions") as response,
        ):
            assert response.status == 401
    with pytest.raises(RequestError) as missing:
        await client(url, "missing").sessions()
    assert missing.value.code == "runtime_not_found"
    listing.assert_not_awaited()


@pytest.mark.requirement("SVC-006", "SVC-004")
@pytest.mark.diagram("services/protocol/session-interaction.sequence:discovery")
async def test_directory_storage_failures_are_logged_not_empty_results(
    make_runtime, serve, monkeypatch, caplog
):
    """Given a storage failure, when listing, then expose a generic HTTP 500 and log details."""
    runtime, store = await make_runtime(MockModelProvider([]))
    url = await serve({"main": runtime})
    monkeypatch.setattr(
        store, "read_snapshots", AsyncMock(side_effect=OSError("private storage diagnostic"))
    )
    with pytest.raises(ServiceError, match="HTTP 500: Internal service failure"):
        await client(url).sessions()
    async with (
        ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as http,
        http.get(url + "/v1/runtimes/main/sessions") as response,
    ):
        assert response.status == 500
        assert await response.json() == {
            "error": {"code": "internal_error", "message": "Internal service failure"}
        }
    assert "Service operation failed" in caplog.text
    assert "private storage diagnostic" in caplog.text


@pytest.mark.requirement("SVC-006", "ARC-003", "SVC-004", "SVC-005")
@pytest.mark.diagram("services/protocol/session-interaction.sequence:discovery")
@pytest.mark.parametrize("case", ["empty", "populated", "unknown", "unauthorized", "failure"])
async def test_standalone_cli_lists_selected_runtime_or_exits_with_an_error(
    make_runtime, make_store, serve, monkeypatch, case
):
    """Given a hosted directory, when running the independent CLI, then print JSON or fail."""
    main, _ = await make_runtime(MockModelProvider([]), store=make_store("main"))
    selected, store = await make_runtime(MockModelProvider([]), store=make_store("selected"))
    await main.create_session(session_id="not-selected")
    if case == "populated":
        for identity in ("z", "a"):
            await selected.create_session(session_id=identity)
    url = await serve({"main": main, "selected": selected})
    if case == "failure":
        monkeypatch.setattr(
            store, "read_snapshots", AsyncMock(side_effect=OSError("private storage diagnostic"))
        )
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import runpy, sys; sys.modules['duraagent.harness'] = None; "
        "runpy.run_module('duraagent.clients.cli', run_name='__main__')",
        "--url",
        url,
        "--runtime",
        "missing" if case == "unknown" else "selected",
        "session",
        "list",
        "--json",
        env={**os.environ, "DURA_AGENT_TOKEN": "wrong" if case == "unauthorized" else TOKEN},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        output, error = await asyncio.wait_for(process.communicate(), timeout=15)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    if case in {"empty", "populated"}:
        assert process.returncode == 0 and error == b""
        payload = json.loads(output)
        assert [item["session_id"] for item in payload] == ([] if case == "empty" else ["a", "z"])
    else:
        assert process.returncode == 1 and output == b""
        expected = {
            "unknown": "runtime_not_found",
            "unauthorized": "unauthorized",
            "failure": "HTTP 500: Internal service failure",
        }
        assert expected[case] in error.decode()
        assert "private storage diagnostic" not in error.decode()
