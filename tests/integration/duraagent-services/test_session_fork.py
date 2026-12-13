"""Integration tests for event-sourced Session Forking across Runtime, Storage, HTTP, and CLI."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import dataclass

import pytest

from duraagent.clients.cli.transport import HttpConnection
from duraagent.harness.domain import ModelResultEvent, ModelToolCall, UserInputEvent
from duraagent.harness.extensions.api import BoundTool, Extension, Json, ToolContext, ToolDefinition
from duraagent.harness.runtime import (
    InvalidForkBoundaryError,
    ModelResponse,
    session_fork_source,
)
from duraagent.harness.testing import MockModelProvider
from duraagent.services.protocol import RequestError
from tests._support.spec import spec

TOKEN = "test-only-service-token-not-a-credential"


def _client(url: str) -> HttpConnection:
    return HttpConnection(url, token=TOKEN)


async def _run_cli(url: str, *args: str) -> tuple[int, str, str]:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "duraagent.clients.cli",
        "--url",
        url,
        *args,
        env={**os.environ, "DURA_AGENT_TOKEN": TOKEN},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(process.communicate(), timeout=15)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    return process.returncode or 0, out.decode(), err.decode()


@spec(
    given="a Session with multi-turn history",
    when="forked at an arbitrary sequence",
    then=(
        "preserve the exact prefix, isolate parent and fork divergence, and stay deterministic "
        "across restarts"
    ),
)
async def test_fork_at_arbitrary_sequence_isolation_divergence_and_restart_determinism(
    make_runtime, make_store, serve
):
    shared_store = make_store("fork-isolation")
    provider = MockModelProvider(
        [
            ModelResponse(session_id="t", call_id="t", content="Turn 1 reply"),
            ModelResponse(session_id="t", call_id="t", content="Turn 2 reply"),
            ModelResponse(session_id="t", call_id="t", content="Fork divergent reply"),
            ModelResponse(session_id="t", call_id="t", content="Parent turn 3 reply"),
        ]
    )
    runtime, store = await make_runtime(provider, store=shared_store)
    await runtime.start()
    try:
        await runtime.create_session(session_id="src-main", metadata={"title": "Main"})
        await runtime.submit_message(session_id="src-main", content="First prompt")
        await runtime.wait_idle(session_id="src-main")
        history_after_turn_1 = await store.read_history(session_id="src-main")
        turn_1_seq = history_after_turn_1[-1].index

        await runtime.submit_message(session_id="src-main", content="Second prompt")
        await runtime.wait_idle(session_id="src-main")
        history_after_turn_2 = await store.read_history(session_id="src-main")
        assert len(history_after_turn_2) > len(history_after_turn_1)

        # Fork from Turn 1 (historical sequence, NOT latest)
        forked = await runtime.fork_session(
            source_session_id="src-main",
            target_session_id="fork-branch-1",
            up_to_sequence=turn_1_seq,
            metadata={"title": "Branch 1"},
            request_id="req-fork-1",
        )
        assert forked.session_id == "fork-branch-1"
        fork_history_initial = await store.read_history(session_id="fork-branch-1")
        assert len(fork_history_initial) == turn_1_seq + 2  # 0..turn_1_seq + metadata event

        # Lineage metadata recorded cleanly
        source_meta = session_fork_source(forked.metadata)
        assert source_meta is not None
        assert source_meta.parent_session_id == "src-main"
        assert source_meta.fork_sequence == turn_1_seq

        # Exact prefix event content matches source 0..turn_1_seq
        for idx in range(turn_1_seq + 1):
            assert type(fork_history_initial[idx].event) is type(history_after_turn_1[idx].event)
            assert fork_history_initial[idx].event.session_id == "fork-branch-1"

        # Diverge fork and parent independently
        await runtime.submit_message(session_id="fork-branch-1", content="Fork divergent prompt")
        await runtime.wait_idle(session_id="fork-branch-1")
        await runtime.submit_message(session_id="src-main", content="Parent third prompt")
        await runtime.wait_idle(session_id="src-main")

        fork_msgs = [
            e.event.content
            for e in await store.read_history(session_id="fork-branch-1")
            if isinstance(e.event, (UserInputEvent, ModelResultEvent))
        ]
        parent_msgs = [
            e.event.content
            for e in await store.read_history(session_id="src-main")
            if isinstance(e.event, (UserInputEvent, ModelResultEvent))
        ]
        assert fork_msgs == [
            "First prompt",
            "Turn 1 reply",
            "Fork divergent prompt",
            "Fork divergent reply",
        ]
        assert parent_msgs == [
            "First prompt",
            "Turn 1 reply",
            "Second prompt",
            "Turn 2 reply",
            "Parent third prompt",
            "Parent turn 3 reply",
        ]
    finally:
        await runtime.close()

    # Restart Runtime over the same store and verify deterministic replay + idempotent retry
    restarted, restarted_store = await make_runtime(
        MockModelProvider([]), store=make_store("fork-isolation")
    )
    restored_fork = await restarted.restore(session_id="fork-branch-1")
    assert restored_fork.metadata["title"] == "Branch 1"
    assert session_fork_source(restored_fork.metadata) == source_meta
    assert [
        e.event.content
        for e in await restarted_store.read_history(session_id="fork-branch-1")
        if isinstance(e.event, (UserInputEvent, ModelResultEvent))
    ] == fork_msgs
    assert [
        e.event.content
        for e in await restarted_store.read_history(session_id="src-main")
        if isinstance(e.event, (UserInputEvent, ModelResultEvent))
    ] == parent_msgs

    # Idempotent retry across restart returns the same forked session without duplicating
    retried = await restarted.fork_session(
        source_session_id="src-main",
        target_session_id="fork-branch-1",
        up_to_sequence=turn_1_seq,
        metadata={"title": "Branch 1"},
        request_id="req-fork-1",
    )
    assert retried.session_id == "fork-branch-1"


@spec(
    given="the HTTP fork endpoint and CLI `session fork`",
    when="invoked with valid, duplicate, and invalid requests",
    then="handle success, idempotency, and errors accurately",
)
async def test_fork_http_endpoint_errors_idempotency_and_cli(make_runtime, make_store, serve):
    shared_store = make_store("fork-http")
    other_store = make_store("fork-other-tenant")

    @dataclass(frozen=True)
    class EchoArgs:
        text: str = ""

    async def echo_tool(arguments: EchoArgs, context: ToolContext) -> Json:
        return {"echo": arguments.text}

    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="t",
                call_id="t",
                content="",
                tool_calls=(
                    ModelToolCall(tool_call_id="tc-1", name="echo", arguments={"text": "ping"}),
                ),
            ),
            ModelResponse(session_id="t", call_id="t", content="Done with echo"),
        ]
    )
    runtime, _ = await make_runtime(
        provider,
        store=shared_store,
        extensions=(
            Extension(
                id="echo-ext",
                version="1",
                tools=(
                    BoundTool(
                        definition=ToolDefinition(name="echo"),
                        arguments_type=EchoArgs,
                        handler=echo_tool,
                    ),
                ),
            ),
        ),
    )
    other_runtime, _ = await make_runtime(MockModelProvider([]), store=other_store)

    url = await serve(runtime)
    other_url = await serve(other_runtime)
    conn = _client(url)
    other_conn = _client(other_url)

    await conn.create(session_id="src-http", model="mock/vendor/model")
    await conn.send(session_id="src-http", content="Run echo")
    await runtime.wait_idle(session_id="src-http")
    history = await shared_store.read_history(session_id="src-http")

    # Find an invalid mid-call sequence (ModelResultEvent requesting tool calls)
    mid_tool_seq = next(
        entry.index
        for entry in history
        if isinstance(entry.event, ModelResultEvent) and entry.event.tool_calls
    )

    # 1. Invalid boundary -> HTTP 400 (invalid_request)
    with pytest.raises(RequestError) as exc_info:
        await conn.fork(session_id="src-http", up_to_sequence=mid_tool_seq)
    assert exc_info.value.code == "invalid_request"

    # 2. Unknown source session -> HTTP 404 (session_not_found)
    with pytest.raises(RequestError) as not_found_exc:
        await conn.fork(session_id="does-not-exist")
    assert not_found_exc.value.code == "session_not_found"

    # 3. Tenant isolation: other runtime cannot fork src-http
    with pytest.raises(RequestError) as other_exc:
        await other_conn.fork(session_id="src-http")
    assert other_exc.value.code == "session_not_found"

    # 4. Successful fork with request_id + idempotent retry + parameter conflict rejection
    created = await conn.fork(
        session_id="src-http",
        target_session_id="fork-http-1",
        metadata={"title": "HTTP Fork"},
        request_id="http-req-1",
    )
    assert created["session_id"] == "fork-http-1"
    assert created["metadata"]["title"] == "HTTP Fork"
    assert created["metadata"]["fork_source"] == {
        "parent_session_id": "src-http",
        "fork_sequence": history[-1].index,
    }

    replayed = await conn.fork(
        session_id="src-http",
        target_session_id="fork-http-1",
        metadata={"title": "HTTP Fork"},
        request_id="http-req-1",
    )
    assert replayed["session_id"] == "fork-http-1"

    # Conflicting parameters for the same request_id -> invalid_request
    with pytest.raises(RequestError) as conflict_req:
        await conn.fork(
            session_id="src-http",
            target_session_id="fork-http-1",
            up_to_sequence=0,
            request_id="http-req-1",
        )
    assert conflict_req.value.code == "invalid_request"

    # Duplicate target_session_id with a different request_id -> session_exists (409)
    with pytest.raises(RequestError) as dup_exc:
        await conn.fork(
            session_id="src-http",
            target_session_id="fork-http-1",
            request_id="http-req-2",
        )
    assert dup_exc.value.code == "session_exists"

    # 5. CLI `session fork` plain text & --json output (zero ANSI escape codes)
    code, out, err = await _run_cli(
        url,
        "session",
        "fork",
        "src-http",
        "--target-session-id",
        "fork-cli-1",
        "--up-to-sequence",
        "0",
        "--title",
        "CLI Fork",
    )
    assert code == 0, err
    assert "\x1b[" not in out
    assert "fork-cli-1" in out
    assert "parent=src-http" in out
    assert "seq=0" in out

    code_j, out_j, err_j = await _run_cli(
        url,
        "session",
        "fork",
        "src-http",
        "--target-session-id",
        "fork-cli-2",
        "--json",
    )
    assert code_j == 0, err_j
    parsed = json.loads(out_j)
    assert parsed["session_id"] == "fork-cli-2"
    assert parsed["metadata"]["fork_source"]["parent_session_id"] == "src-http"


@spec(
    given="a Session in Runtime",
    when="Runtime.fork_session is called with an out-of-range sequence",
    then="raise InvalidForkBoundaryError",
)
async def test_fork_rejects_invalid_boundary_directly_in_runtime(make_runtime, make_store):
    runtime, _ = await make_runtime(MockModelProvider([]), store=make_store("fork-bounds"))
    await runtime.create_session(session_id="s-bounds")
    with pytest.raises(InvalidForkBoundaryError):
        await runtime.fork_session(source_session_id="s-bounds", up_to_sequence=99)
