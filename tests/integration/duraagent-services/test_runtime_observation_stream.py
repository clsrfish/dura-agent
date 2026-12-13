"""Integration tests for Service Runtime-level live observation WebSocket stream."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

import pytest
from aiohttp import ClientSession, WSMsgType
from aiohttp.test_utils import TestServer

from duraagent.clients.cli.transport import HttpConnection
from duraagent.harness.domain import ExternalInputEvent, ModelToolCall, SessionChoices
from duraagent.harness.extensions.builtin.subagents import subagents
from duraagent.harness.runtime import ModelContext, ModelResponse, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.bootstrap import create_app
from duraagent.services.protocol import RequestError, RuntimeObservationItem
from tests._support.spec import spec

TOKEN = "test-only-service-token-not-a-credential"


async def _next_matching(
    stream,
    predicate: Callable[[RuntimeObservationItem], bool],
    *,
    timeout: float = 5.0,
) -> tuple[RuntimeObservationItem, list[RuntimeObservationItem]]:
    seen: list[RuntimeObservationItem] = []

    async def search() -> RuntimeObservationItem:
        async for item in stream:
            seen.append(item)
            if predicate(item):
                return item
        raise AssertionError("Runtime observation stream ended before matching item arrived")

    match = await asyncio.wait_for(search(), timeout=timeout)
    return match, seen


@spec(
    given="bad auth, queries, or writes on /v1/events",
    when="connected",
    then="WS rejects",
)
async def test_runtime_events_rejects_unauthenticated_unknown_runtime_and_queries(
    make_runtime, serve
):
    runtime, _ = await make_runtime(MockModelProvider([]))
    url = await serve(runtime)

    # Invalid bearer token
    with pytest.raises(RequestError) as bad_auth:
        async with HttpConnection(url, token="wrong-token").runtime_events():
            pytest.fail("Unauthenticated runtime stream must not open")
    assert bad_auth.value.code == "unauthorized"

    # Malformed auth frame over raw WS
    async with (
        ClientSession() as http,
        http.ws_connect(f"{url}/v1/events") as ws,
    ):
        await ws.send_json({"type": "hello"})
        frame = await ws.receive_json(timeout=5)
        assert frame["type"] == "error"
        assert frame["error"]["code"] == "unauthorized"
        close_msg = await ws.receive(timeout=5)
        assert close_msg.type == WSMsgType.CLOSE and ws.close_code == 1008

    # Query parameters rejected
    async with (
        ClientSession() as http,
        http.ws_connect(f"{url}/v1/events?extra=1") as ws,
    ):
        await ws.send_json({"type": "authenticate", "token": TOKEN})
        frame = await ws.receive_json(timeout=5)
        assert frame["type"] == "error"
        assert frame["error"]["code"] == "invalid_request"

    # Read-only enforcement after ready
    async with (
        ClientSession() as http,
        http.ws_connect(f"{url}/v1/events") as ws,
    ):
        await ws.send_json({"type": "authenticate", "token": TOKEN})
        assert await ws.receive_json(timeout=5) == {"type": "ready"}
        await ws.send_json({"type": "unexpected"})
        frame = await ws.receive_json(timeout=5)
        assert frame["type"] == "error"
        assert frame["error"]["code"] == "invalid_request"

    assert runtime.has_runtime_subscribers() is False


@spec(
    given="a runtime subscriber",
    when="a session runs and waits",
    then="transitions stream",
)
async def test_runtime_events_streams_created_metadata_and_waiting_idle_transitions(
    make_runtime, external_tool, serve
):
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(ModelToolCall(tool_call_id="tc-ext", name="external", arguments={}),),
                stop_reason="tool_calls",
            ),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="finished",
                stop_reason="stop",
            ),
        ]
    )
    runtime, _ = await make_runtime(provider, extensions=(external_tool,))
    url = await serve(runtime)
    conn = HttpConnection(url, token=TOKEN)

    assert runtime.has_runtime_subscribers() is False
    async with conn.runtime_events() as stream:
        assert runtime.has_runtime_subscribers() is True

        # 1. session_created
        await conn.create(
            session_id="s1",
            model=MOCK_MODEL.name,
            metadata={"role": "coordinator"},
        )
        created, _ = await _next_matching(
            stream,
            lambda item: item["kind"] == "session_created" and item["session_id"] == "s1",
        )
        listed = await conn.sessions()
        assert created["summary"] == listed[0]
        assert created["summary"]["metadata"] == {"role": "coordinator"}
        assert created["summary"]["execution_state"] == "idle"

        # 2. session_metadata_updated
        updated_summary = await conn.update_metadata(
            session_id="s1",
            metadata={"role": "lead", "tag": "live"},
        )
        meta_updated, _ = await _next_matching(
            stream,
            lambda item: item["kind"] == "session_metadata_updated" and item["session_id"] == "s1",
        )
        assert meta_updated["summary"] == updated_summary
        assert meta_updated["summary"]["metadata"] == {"role": "lead", "tag": "live"}

        # 3. session_state_changed -> waiting
        await conn.send(session_id="s1", content="call external tool")
        waiting, _ = await _next_matching(
            stream,
            lambda item: (
                item["kind"] == "session_state_changed"
                and item["session_id"] == "s1"
                and item["summary"]["execution_state"] == "waiting"
                and item["summary"]["waiting_call_count"] == 1
            ),
        )
        assert waiting["summary"]["waiting_call_count"] == 1

        # 4. Submit tool receipt -> session_state_changed -> idle
        status = await conn.status(session_id="s1")
        waiting_call = next(
            c for c in status["calls"] if c["kind"] == "tool" and c["status"] == "executing"
        )
        await conn.submit_tool_result(
            session_id="s1",
            call_id=waiting_call["call_id"],
            result={"ok": True},
        )
        settled, _ = await _next_matching(
            stream,
            lambda item: (
                item["kind"] == "session_state_changed"
                and item["session_id"] == "s1"
                and item["summary"]["execution_state"] == "idle"
                and item["summary"]["waiting_call_count"] == 0
            ),
        )
        assert settled["summary"]["execution_state"] == "idle"
        assert settled["summary"]["waiting_call_count"] == 0

    # Subscriber cleaned up after disconnect
    deadline = asyncio.get_running_loop().time() + 2.0
    while runtime.has_runtime_subscribers() and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.02)
    assert runtime.has_runtime_subscribers() is False


@spec(
    given="a parent spawning a subagent",
    when="observing /v1/events",
    then="child and wake stream",
)
async def test_runtime_events_streams_child_session_spawned_by_builtin_subagents(make_store):
    type CompleteFn = Callable[[ModelContext, str, str], Awaitable[ModelResponse]]

    class RoutingProvider(MockModelProvider):
        def __init__(self, handler: CompleteFn) -> None:
            super().__init__([])
            self._handler = handler

        async def complete(
            self, model_context: ModelContext, *, session_id: str, call_id: str
        ) -> ModelResponse:
            return await self._handler(model_context, session_id, call_id)

    async def handler(model_context: ModelContext, session_id: str, call_id: str) -> ModelResponse:
        if session_id == "parent":
            ext_events = [e for e in model_context.events if isinstance(e, ExternalInputEvent)]
            if ext_events:
                return ModelResponse(
                    session_id=session_id,
                    call_id=call_id,
                    content="parent complete",
                    stop_reason="stop",
                )
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-spawn",
                        name="spawn_subagent",
                        arguments={"prompt": "do child work", "name": "worker"},
                    ),
                ),
                stop_reason="tool_calls",
            )
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            content="child done",
            stop_reason="stop",
        )

    store = make_store("runtime-obs-subagents")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(RoutingProvider(handler).extension(), subagents()),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    app = create_app(runtime, token=TOKEN)

    async with TestServer(app) as server:
        conn = HttpConnection(str(server.make_url("/")), token=TOKEN)
        async with conn.runtime_events() as stream:
            await conn.create(session_id="parent", model=MOCK_MODEL.name)
            await conn.send(session_id="parent", content="delegate work")

            child_created, _ = await _next_matching(
                stream,
                lambda item: item["kind"] == "session_created" and item["session_id"] != "parent",
            )
            child_id = child_created["session_id"]
            assert child_created["summary"]["session_id"] == child_id

            # Child eventually settles to idle as well
            child_idle, _ = await _next_matching(
                stream,
                lambda item: (
                    item["kind"] == "session_state_changed"
                    and item["session_id"] == child_id
                    and item["summary"]["execution_state"] == "idle"
                ),
            )
            assert child_idle["summary"]["execution_state"] == "idle"

            # Parent is woken by the subagent outcome and attributed as "subagent"
            parent_done, _ = await _next_matching(
                stream,
                lambda item: (
                    item["kind"] == "session_state_changed"
                    and item["session_id"] == "parent"
                    and item["summary"]["execution_state"] == "idle"
                    and item["summary"]["last_wake_source"] == "subagent"
                ),
            )
            assert parent_done["summary"]["needs_attention"] is False

        deadline = asyncio.get_running_loop().time() + 2.0
        while runtime.has_runtime_subscribers() and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.02)
        assert runtime.has_runtime_subscribers() is False


@spec(
    given="a slow /v1/events client",
    when="shutting down",
    then="runtime runs and WS closes",
)
async def test_slow_runtime_ws_client_never_blocks_runtime_and_shutdown_closes_socket(
    make_runtime, caplog
):
    runtime, _ = await make_runtime(MockModelProvider([]))
    async with (
        TestServer(create_app(runtime, token=TOKEN)) as server,
        ClientSession() as http,
        http.ws_connect(server.make_url("/v1/events")) as ws,
    ):
        await ws.send_json({"type": "authenticate", "token": TOKEN})
        assert await ws.receive_json(timeout=5) == {"type": "ready"}
        assert runtime.has_runtime_subscribers() is True

        # Create many sessions while the WS client does not read; Runtime must not block
        conn = HttpConnection(str(server.make_url("/")), token=TOKEN)
        for index in range(10):
            await conn.create(session_id=f"s-{index}", model=MOCK_MODEL.name)
        assert len(await conn.sessions()) == 10

        # Host shutdown closes the runtime observation socket cleanly with code 1001
        async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
            tasks.create_task(server.close())
            message = await ws.receive()
            while message.type == WSMsgType.TEXT:
                message = await ws.receive()
            assert message.type == WSMsgType.CLOSE and ws.close_code == 1001
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]
    assert runtime.has_runtime_subscribers() is False


@spec(
    given="external events",
    when="replayed or waiting",
    then="idempotency and attention hold",
)
async def test_external_event_ingress_idempotency_wakeup_attribution_and_attention(
    make_runtime, external_tool, serve
):
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="user reply",
                stop_reason="stop",
            ),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(ModelToolCall(tool_call_id="tc-ext", name="external", arguments={}),),
                stop_reason="tool_calls",
            ),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="external handled",
                stop_reason="stop",
            ),
        ]
    )
    runtime, _ = await make_runtime(provider, extensions=(external_tool,))
    url = await serve(runtime)
    conn = HttpConnection(url, token=TOKEN)

    async with conn.runtime_events() as stream:
        await conn.create(session_id="s1", model=MOCK_MODEL.name)
        created, _ = await _next_matching(
            stream,
            lambda item: item["kind"] == "session_created" and item["session_id"] == "s1",
        )
        assert created["summary"]["last_wake_source"] is None
        assert created["summary"]["needs_attention"] is False

        # User wake-up
        await conn.send(session_id="s1", content="hi")
        after_user, _ = await _next_matching(
            stream,
            lambda item: (
                item["kind"] == "session_state_changed"
                and item["session_id"] == "s1"
                and item["summary"]["execution_state"] == "idle"
                and item["summary"]["last_wake_source"] == "user"
            ),
        )
        assert after_user["summary"]["needs_attention"] is False

        # External event wakes idle session, idempotent on identical event_id
        receipt1 = await conn.submit_external_event(
            session_id="s1",
            source="webhook",
            name="github.pr",
            value={"number": 43},
            event_id="ext-evt-1",
            correlation_id="corr-43",
        )
        assert receipt1 == {"session_id": "s1", "event_id": "ext-evt-1", "created": True}

        receipt2 = await conn.submit_external_event(
            session_id="s1",
            source="webhook",
            name="github.pr",
            value={"number": 43},
            event_id="ext-evt-1",
            correlation_id="corr-43",
        )
        assert receipt2 == {"session_id": "s1", "event_id": "ext-evt-1", "created": False}

        # Conflicting payload for same event_id -> 400 invalid_request
        with pytest.raises(RequestError) as conflict:
            await conn.submit_external_event(
                session_id="s1",
                source="webhook",
                name="github.pr",
                value={"number": 99},
                event_id="ext-evt-1",
            )
        assert conflict.value.code == "invalid_request"

        # Runtime WS observes waiting + needs_attention=True + external wake source
        waiting, _ = await _next_matching(
            stream,
            lambda item: (
                item["kind"] == "session_state_changed"
                and item["session_id"] == "s1"
                and item["summary"]["execution_state"] == "waiting"
                and item["summary"]["needs_attention"] is True
            ),
        )
        assert waiting["summary"]["last_wake_source"] == "external:webhook/github.pr"
        assert waiting["summary"]["waiting_call_count"] == 1

        # Submitting receipt resolves attention and settles to idle
        status = await conn.status(session_id="s1")
        waiting_call = next(
            c for c in status["calls"] if c["kind"] == "tool" and c["status"] == "executing"
        )
        await conn.submit_tool_result(
            session_id="s1",
            call_id=waiting_call["call_id"],
            result={"ok": True},
        )
        settled, _ = await _next_matching(
            stream,
            lambda item: (
                item["kind"] == "session_state_changed"
                and item["session_id"] == "s1"
                and item["summary"]["execution_state"] == "idle"
                and item["summary"]["needs_attention"] is False
            ),
        )
        assert settled["summary"]["last_wake_source"] == "external:webhook/github.pr"

        # Invalid source / missing session errors
        with pytest.raises(RequestError) as blank_source:
            await conn.submit_external_event(session_id="s1", source="   ", name="ev", value=None)
        assert blank_source.value.code == "invalid_request"

        with pytest.raises(RequestError) as missing_session:
            await conn.submit_external_event(
                session_id="missing", source="webhook", name="ev", value=None
            )
        assert missing_session.value.code == "session_not_found"
