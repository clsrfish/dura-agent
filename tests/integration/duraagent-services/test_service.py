"""Network acceptance uses real loopback sockets, Harness execution and durable storage."""

import asyncio
import json
import logging
import os
import sys
from unittest.mock import AsyncMock

import pytest
from aiohttp import ClientSession, WSMsgType, web
from aiohttp.test_utils import TestServer

from duraagent.clients.cli.transport import HttpConnection, ServiceError
from duraagent.harness.codec import encode_event
from duraagent.harness.domain import ModelToolCall
from duraagent.harness.runtime import ModelDescriptor, ModelResponse
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.bootstrap import create_app
from duraagent.services.protocol import HistoryItem, Json, RequestError
from tests._support.spec import spec

TOKEN = "test-only-service-token-not-a-credential"


def _record(item: HistoryItem) -> dict[str, Json]:
    record = item["event"]["record"]
    assert isinstance(record, dict)
    return record


def _record_fields(item: HistoryItem) -> dict[str, Json]:
    fields = _record(item)["fields"]
    assert isinstance(fields, dict)
    return fields


def client(url):
    return HttpConnection(url, token=TOKEN)


def response(text="done"):
    return ModelResponse(session_id="template", call_id="template", content=text)


pytestmark = pytest.mark.contract


@spec(
    given="a hosted Runtime",
    when="hosting succeeds or fails",
    then="start and close cleanly",
)
@pytest.mark.parametrize("startup_failure", [False, True])
async def test_host_manages_runtime_lifecycle_and_handles_startup_failure(
    make_runtime, make_store, monkeypatch, startup_failure
):
    runtime, _ = await make_runtime(MockModelProvider([]), store=make_store("main"))
    start = AsyncMock(wraps=runtime.start)
    close = AsyncMock(wraps=runtime.close)
    monkeypatch.setattr(runtime, "start", start)
    monkeypatch.setattr(runtime, "close", close)
    if startup_failure:
        start.side_effect = OSError("Runtime startup unavailable")
    server = TestServer(create_app(runtime, token=TOKEN))
    try:
        if startup_failure:
            with pytest.raises(OSError, match="Runtime startup unavailable"):
                await server.start_server()
        else:
            await server.start_server()
            close.assert_not_awaited()
    finally:
        await server.close()
    start.assert_awaited_once()
    if startup_failure:
        close.assert_not_awaited()
    else:
        close.assert_awaited_once()


@spec(
    given="a subscription",
    when="the host stops",
    then="close without a protocol or server error",
)
@pytest.mark.parametrize("authenticated", [False, True])
async def test_host_shutdown_closes_live_endpoint_subscriptions(
    make_runtime, caplog, authenticated
):
    runtime, _ = await make_runtime(MockModelProvider([]))
    await runtime.create_session(session_id="session")
    async with (
        TestServer(create_app(runtime, token=TOKEN)) as server,
        ClientSession() as http,
        http.ws_connect(server.make_url("/v1/sessions/session/events")) as ws,
    ):
        if authenticated:
            await ws.send_json({"type": "authenticate", "token": TOKEN})
            assert (await ws.receive_json())["type"] == "checkpoint"
        async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
            tasks.create_task(server.close())
            message = await ws.receive()
            assert message.type == WSMsgType.CLOSE and ws.close_code == 1001
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]


@spec(
    given="two same-type instances",
    when="queried over HTTP",
    then="preserve distinct model names",
)
async def test_model_catalog_routes_by_service_and_preserves_provider_instance_identity(
    make_runtime, make_store, serve
):
    urls, providers = {}, {}
    for instance in ("personal", "work"):
        providers[instance] = MockModelProvider(
            [],
            provider_id=instance,
            provider_type="same-type",
            models=(
                ModelDescriptor(
                    provider_id=instance,
                    provider_type="same-type",
                    vendor="vendor",
                    model_id="model",
                ),
            ),
        )
        runtime, _ = await make_runtime(
            providers[instance],
            store=make_store(instance),
        )
        urls[instance] = await serve(runtime)
    for instance, url in urls.items():
        catalog = await client(url).models()
        assert catalog == [
            {
                "name": f"{instance}/vendor/model",
                "provider_id": instance,
                "provider_type": "same-type",
                "vendor": "vendor",
                "model_id": "model",
            }
        ]
        assert providers[instance].requests == []
        with pytest.raises(RequestError) as caught:
            await client(url).status(session_id="not-created")
        assert caught.value.code == "session_not_found"
    async with (
        ClientSession() as http,
        http.get(urls["work"] + "/v1/models") as denied,
    ):
        assert denied.status == 401


@spec(
    given="failed discovery",
    when="Service is queried",
    then="return a logged error",
)
@pytest.mark.parametrize(
    "failure", [ConnectionError("Unavailable"), ValueError("Malformed catalog")]
)
async def test_catalog_failure_is_an_explicit_service_error(make_runtime, serve, failure, caplog):

    class Provider(MockModelProvider):
        async def models(self):
            raise failure

    runtime, _ = await make_runtime(Provider([]))
    with pytest.raises(ServiceError, match="HTTP 500"):
        await client(await serve(runtime)).models()
    assert "Service operation failed" in caplog.text


@spec(
    given="offline discovery",
    when="creating or replaying a Session",
    then="retain its choice",
)
async def test_session_creation_and_replay_keep_choices_without_catalog_queries(make_runtime):

    class Provider(MockModelProvider):
        async def models(self):
            raise AssertionError("Session reconstruction must not discover models")

    runtime, _ = await make_runtime(Provider([]))
    from duraagent.harness.domain import ModelSettings, SessionChoices

    await runtime.create_session(
        session_id="session",
        config=SessionChoices(model=ModelSettings(name="work/vendor/model")),
    )
    before = await runtime.inspect(session_id="session")
    restored, _ = await make_runtime(Provider([]))
    after = await restored.restore(session_id="session")
    assert after.config.model.name == "work/vendor/model"
    assert after.history == before.history


@spec(
    given="a catalog",
    when="the standalone CLI queries it",
    then="no Session or Harness is needed",
)
async def test_real_cli_queries_models_without_session_or_harness_import(make_runtime, serve):
    model = ModelDescriptor(
        provider_id="work",
        provider_type="type",
        vendor="vendor",
        model_id="model",
    )
    runtime, _ = await make_runtime(
        MockModelProvider(
            [], models=(model,), provider_id=model.provider_id, provider_type=model.provider_type
        )
    )
    url = await serve(runtime)
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import runpy, sys; sys.modules['duraagent.harness'] = None; "
        "runpy.run_module('duraagent.clients.cli', run_name='__main__')",
        "--url",
        url,
        "model",
        "list",
        "--json",
        env={**os.environ, "DURA_AGENT_TOKEN": TOKEN},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        output, error = await asyncio.wait_for(process.communicate(), timeout=15)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    assert process.returncode == 0, error.decode()
    assert json.loads(output) == [
        {
            "name": model.name,
            "provider_id": "work",
            "provider_type": "type",
            "vendor": "vendor",
            "model_id": "model",
        }
    ]


@spec(
    given="a capped Session",
    when="explicitly resumed over HTTP",
    then="stream one bounded turn",
)
@pytest.mark.parametrize("request_kind", ["client", "identified"])
async def test_continuation_admits_resume_and_streams_one_new_limit_notification(
    make_runtime, serve, external_tool, request_kind
):
    from duraagent.harness.domain import ResumeRequestedEvent, SessionChoices, TurnLimitReachedEvent

    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(ModelToolCall(tool_call_id="external", name="external", arguments={}),),
            )
        ]
    )
    runtime, _ = await make_runtime(
        provider,
        extensions=(external_tool,),
        config=SessionChoices(model=MOCK_MODEL, max_operations_per_run=1),
    )
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    stopped = await runtime.restore(session_id="session")
    assert sum(isinstance(event, TurnLimitReachedEvent) for event in stopped.history) == 1
    connection = client(await serve(runtime))
    before = await connection.history(session_id="session")
    async with connection.events(session_id="session") as stream:
        if request_kind == "client":
            await connection.resume(session_id="session")
        else:
            async with (
                ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as http,
                http.post(
                    connection.session_url("session") + "/continuations",
                    json={"input_id": "resume"},
                ) as accepted,
            ):
                assert accepted.status == 200
        async with asyncio.timeout(10):
            while True:
                session = await runtime.restore(session_id="session")
                notices = [
                    event for event in session.history if isinstance(event, TurnLimitReachedEvent)
                ]
                if len(notices) == 2:
                    break
                await asyncio.sleep(0.01)
        expected = await connection.history(session_id="session")
        pushed = [await asyncio.wait_for(anext(stream), timeout=5) for _ in expected[len(before) :]]
        assert pushed == expected[len(before) :]
    resumes = [event for event in session.history if isinstance(event, ResumeRequestedEvent)]
    assert len(resumes) == 1 and resumes[0].event_id
    assert len({notice.turn_id for notice in notices}) == 2
    assert all(notice.operations == notice.limit == 1 for notice in notices)
    assert sum(_record(item)["type"] == "UserInputEvent" for item in expected) == 1
    assert any(call.start is not None for call in session.calls.values())
    if request_kind == "identified":
        assert resumes[0].event_id == "resume"
        async with (
            ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as http,
            http.post(
                connection.session_url("session") + "/continuations",
                json={"input_id": "resume"},
            ) as retried,
        ):
            assert retried.status == 200
        await runtime.run(session_id="session")
        assert await connection.history(session_id="session") == expected
    assert len(provider.requests) == 1


@spec(
    given="an inbox left by a prior process",
    when="Service starts",
    then="Runtime resumes it",
)
async def test_service_startup_advances_durable_input_without_a_client_command(make_runtime, serve):
    provider = MockModelProvider([response()])
    previous, _ = await make_runtime(provider)
    await previous.submit_message(session_id="session", content="Work")
    runtime, _ = await make_runtime(provider)
    await serve(runtime)
    async with asyncio.timeout(10):
        while True:
            session = await runtime.restore(session_id="session")
            if session.quiescent and session.history[-1].content == "done":
                break
            await asyncio.sleep(0.01)
    assert session.history[-1].content == "done"
    assert len(provider.requests) == 1


@spec(
    given="an authorized external notification",
    when="posted",
    then="admit and process its event",
)
async def test_external_event_endpoint_uses_automatic_harness_ingress(make_runtime, serve):
    from duraagent.harness.domain import ExternalInputEvent, ModelResultEvent

    provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content="Build handled")]
    )
    runtime, _ = await make_runtime(provider)
    await runtime.create_session(session_id="session")
    url = await serve(runtime)
    event = ExternalInputEvent(
        session_id="session",
        event_id="external",
        source="builder",
        name="build.finished",
        value={"ok": True},
    )
    async with (
        ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as http,
        http.post(
            url + "/v1/sessions/session/events",
            json={"event": json.loads(encode_event(event))},
        ) as admitted,
    ):
        assert admitted.status == 200
        assert await admitted.json() == {
            "session_id": "session",
            "event_id": "external",
            "created": True,
        }
    async with asyncio.timeout(10):
        while True:
            session = await runtime.restore(session_id="session")
            if session.quiescent and any(
                isinstance(item, ModelResultEvent) for item in session.history
            ):
                break
            await asyncio.sleep(0.01)
    assert event in session.history
    assert len(provider.requests) == 1 and provider.requests[0].events == (event,)


@spec(
    given="a Service",
    when="resources change",
    then="Harness guarantees survive the wire",
)
@pytest.mark.parametrize(
    "session_id",
    [
        "session",
        "space / encoded",
        ".",
        "..",
        "a?b#c%",
    ],
)
async def test_rest_resources_preserve_harness_creation_admission_and_final_results(
    make_runtime, serve, session_id
):
    provider = MockModelProvider([response()])
    runtime, _ = await make_runtime(provider)
    connection = client(await serve(runtime))
    created = await connection.create(session_id=session_id, model="mock/vendor/model")
    assert set(created) == {
        "session_id",
        "version",
        "config",
        "metadata",
        "calls",
        "pending_inputs",
        "usage",
    }
    assert created["version"] == 1 and created["calls"] == []
    with pytest.raises(RequestError) as rejected:
        await connection.create(session_id=session_id, model="replacement")
    assert rejected.value.code == "session_exists"
    result = await connection.send(session_id=session_id, content="work", input_id="input")
    assert result == {"session_id": session_id, "event_id": "input", "created": True}
    await runtime.wait_idle(session_id=session_id)
    history = await connection.history(session_id=session_id)
    assert all(set(item) == {"index", "recorded_at", "event"} for item in history)
    assert [_record(item)["type"] for item in history] == [
        "SessionCreatedEvent",
        "UserInputEvent",
        "ModelCallRequestEvent",
        "CallStartedEvent",
        "ModelResultEvent",
    ]
    assert all(item["event"]["version"] == 1 for item in history)
    assert _record_fields(history[1])["event_id"] == "input"
    assert _record_fields(history[-1])["content"] == "done"
    settled = await connection.status(session_id=session_id)
    assert set(settled) == set(created)
    assert settled["calls"] == [] and settled["version"] == len(history)
    retry = await connection.send(session_id=session_id, content="ignored", input_id="input")
    assert retry == {"session_id": session_id, "created": False, "event_id": "input"}
    assert await connection.history(session_id=session_id) == history
    receipt = await connection.resume(session_id=session_id, input_id="resume")
    assert receipt == {"session_id": session_id, "created": True, "event_id": "resume"}
    await runtime.wait_idle(session_id=session_id)
    settled = await connection.status(session_id=session_id)
    assert settled["version"] == len(history) + 1 and settled["calls"] == []
    assert len(provider.requests) == 1


@spec(
    given="external work",
    when="posting receipts",
    then="only a matching start completes",
)
async def test_external_tool_receipt_endpoint_preserves_call_identity(
    make_runtime, serve, external_tool
):
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(ModelToolCall(tool_call_id="external", name="external", arguments={}),),
            ),
            response(),
        ]
    )
    runtime, _ = await make_runtime(provider, extensions=(external_tool,))
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    pending = (await runtime.restore(session_id="session")).active_call
    url = await serve(runtime)
    route = f"{url}/v1/sessions/session/calls/{pending.request.call_id}/receipts"
    async with ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as http:
        async with http.post(
            f"{url}/v1/sessions/session/calls/unknown/receipts",
            json={
                "outcome": "succeeded",
                "result": "answer",
            },
        ) as rejected:
            assert rejected.status in {400, 409}
        assert (await runtime.restore(session_id="session")).active_call.result is None
        async with http.post(
            route,
            json={
                "outcome": "succeeded",
                "result": "answer",
            },
        ) as accepted:
            assert accepted.status == 200
            receipt = await accepted.json()
            assert set(receipt) == {"session_id", "event_id", "created"}
            assert receipt["session_id"] == "session" and receipt["created"]
    await runtime.wait_idle(session_id="session")
    finished = await runtime.restore(session_id="session")
    from duraagent.harness.domain import ToolResultEvent

    assert (
        next(
            event
            for event in finished.history
            if isinstance(event, ToolResultEvent) and event.call_id == pending.request.call_id
        ).result
        == "answer"
    )
    assert finished.quiescent and finished.calls == {}
    assert len(provider.requests) == 2


@spec(
    given="completed and unfinished current Calls",
    when="queried",
    then="serialize both",
)
async def test_resource_preserves_all_current_work_without_selecting_display_results(
    make_runtime, serve, external_tool
):
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="use tool",
                tool_calls=(ModelToolCall(tool_call_id="external", name="external", arguments={}),),
            )
        ]
    )
    runtime, _ = await make_runtime(provider, extensions=(external_tool,))
    await runtime.create_session(session_id="session", metadata={"source": "test"})
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    expected = await runtime.inspect(session_id="session")
    connection = client(await serve(runtime))
    resource = await connection.status(session_id="session")
    assert resource["version"] == expected.version and resource["metadata"] == {"source": "test"}
    assert resource["pending_inputs"] == []
    assert {call["call_id"] for call in resource["calls"]} == set(expected.calls)
    assert {call["status"] for call in resource["calls"]} == {"completed", "executing"}
    for item in resource["calls"]:
        call = expected.call(item["call_id"])
        assert set(item) == {
            "call_id",
            "kind",
            "status",
            "waiting",
            "awaiting_external_result",
            "request",
            "start",
            "result",
            "attempt_failure",
            "retry",
        }
        assert item["status"] == call.status and item["waiting"] == call.waiting
        for field in ("request", "start", "result", "attempt_failure", "retry"):
            event = getattr(call, field)
            assert item[field] == (json.loads(encode_event(event)) if event is not None else None)
    assert len(provider.requests) == 1


@spec(
    given="malformed request data",
    when="sent over HTTP",
    then="rejection leaves history intact",
)
@pytest.mark.parametrize(
    "body",
    [
        "[]",
        "{}",
        '{"content":3}',
        '{"content":"a","extra":0}',
        '{"content":"a","content":"b"}',
        '{"content":"a","input_id":NaN}',
    ],
)
async def test_invalid_wire_requests_do_not_admit_input(make_runtime, serve, body):
    runtime, _ = await make_runtime(MockModelProvider([]))
    url = await serve(runtime)
    connection = client(url)
    await connection.create(session_id="session", model="mock/vendor/model")
    before = await connection.history(session_id="session")
    async with (
        ClientSession() as http,
        http.post(
            url + "/v1/sessions/session/messages",
            data=body,
            headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
        ) as reply,
    ):
        assert reply.status == 400
        assert (await reply.json())["error"]["code"] == "invalid_request"
    assert await connection.history(session_id="session") == before


@spec(
    given="colliding Session IDs across Services",
    when="switching",
    then="routing is explicit",
)
async def test_clients_share_instances_and_select_other_services(make_runtime, make_store, serve):
    left, _ = await make_runtime(MockModelProvider([]), store=make_store("left"))
    right, _ = await make_runtime(MockModelProvider([]), store=make_store("right"))
    other, _ = await make_runtime(MockModelProvider([]), store=make_store("other"))
    left_url = await serve(left)
    right_url = await serve(right)
    other_url = await serve(other)
    for connection, model in (
        (client(left_url), "left"),
        (client(right_url), "right"),
        (client(other_url), "other"),
    ):
        await connection.create(session_id="same", model=model)
    for connection, model in (
        (client(left_url), "left"),
        (client(other_url), "other"),
        (client(right_url), "right"),
        (client(left_url), "left"),
    ):
        assert (await connection.status(session_id="same"))["config"]["model"]["name"] == model


@spec(
    given="two subscribed clients",
    when="either submits work",
    then="both receive every new Event",
)
async def test_live_subscribers_share_new_events_without_replaying_history(make_runtime, serve):
    provider = MockModelProvider([response("old"), response("shared"), response("remaining")])
    runtime, _ = await make_runtime(provider)
    url = await serve(runtime)
    first, second = client(url), client(url)
    await first.create(session_id="session", model="mock/vendor/model")
    await first.send(session_id="session", content="before subscription")
    await runtime.wait_idle(session_id="session")
    before = await first.history(session_id="session")
    async with second.events(session_id="session") as right:
        async with first.events(session_id="session") as left:
            await first.send(session_id="session", content="shared work")
            await runtime.wait_idle(session_id="session")
            expected = (await first.history(session_id="session"))[len(before) :]
            assert [await asyncio.wait_for(anext(left), timeout=5) for _ in expected] == expected
            assert [await asyncio.wait_for(anext(right), timeout=5) for _ in expected] == expected
        await second.send(session_id="session", content="after the other client leaves")
        await runtime.wait_idle(session_id="session")
        remaining = (await second.history(session_id="session"))[len(before) + len(expected) :]
        assert [await asyncio.wait_for(anext(right), timeout=5) for _ in remaining] == remaining
    assert len(provider.requests) == 3


@spec(
    given="an offline client",
    when="reconnecting",
    then="it pulls history before applying pushes",
)
async def test_reconnecting_client_pulls_missed_history_and_applies_only_new_pushes(
    make_runtime, serve
):
    runtime, _ = await make_runtime(MockModelProvider([response("offline"), response("live")]))
    connection = client(await serve(runtime))
    await connection.create(session_id="session", model="mock/vendor/model")
    async with connection.events(session_id="session"):
        local = await connection.history(session_id="session")
    await connection.send(session_id="session", content="while disconnected")
    await runtime.wait_idle(session_id="session")
    async with connection.events(session_id="session") as stream:
        restored = await connection.history(session_id="session")
        assert len(restored) > len(local)
        local = restored.copy()
        await connection.send(session_id="session", content="while connected")
        await runtime.wait_idle(session_id="session")
        expected = await connection.history(session_id="session")
        for _ in expected[len(restored) :]:
            item = await asyncio.wait_for(anext(stream), timeout=5)
            assert item["index"] == len(local)
            local.append(item)
        assert local == expected


@spec(
    given="writes during catch-up",
    when="merging pushes",
    then="local state stays complete",
)
async def test_client_deduplicates_history_and_live_overlap_without_losing_events(
    make_runtime, serve
):
    runtime, _ = await make_runtime(MockModelProvider([response("overlap"), response("live")]))
    connection = client(await serve(runtime))
    await connection.create(session_id="session", model="mock/vendor/model")
    before = await connection.history(session_id="session")
    async with connection.events(session_id="session") as stream:
        await connection.send(session_id="session", content="before history read")
        await runtime.wait_idle(session_id="session")
        local = await connection.history(session_id="session")
        await connection.send(session_id="session", content="after history read")
        await runtime.wait_idle(session_id="session")
        expected = await connection.history(session_id="session")
        for _ in expected[len(before) :]:
            item = await asyncio.wait_for(anext(stream), timeout=5)
            if item["index"] < len(local):
                assert local[item["index"]] == item
                continue
            assert item["index"] == len(local)
            local.append(item)
        assert local == expected
        assert _record_fields(local[-1])["content"] == "live"


@spec(
    given="lease-blocked input",
    when="admitted",
    then="publish receipt without completion",
)
async def test_subscription_publishes_admitted_facts_before_their_processing(make_runtime, serve):
    provider = MockModelProvider([response()])
    runtime, store = await make_runtime(provider)
    url = await serve(runtime)
    connection = client(url)
    await connection.create(session_id="session", model="mock/vendor/model")
    assert await store.acquire_run(session_id="session", owner="held", lease_seconds=60)
    try:
        async with (
            ClientSession() as http,
            http.ws_connect(connection.session_url("session") + "/events") as ws,
        ):
            await ws.send_json({"type": "authenticate", "token": TOKEN})
            assert await ws.receive_json(timeout=5) == {"type": "checkpoint", "cursor": 0}
            pending = await connection.send(session_id="session", content="work", input_id="input")
            assert pending == {"session_id": "session", "event_id": "input", "created": True}
            assert provider.requests == []
            event = await ws.receive_json(timeout=5)
            assert event["type"] == "event" and event["item"]["index"] == 1
            assert event["item"]["event"]["record"]["type"] == "UserInputEvent"
            assert event["item"]["event"]["record"]["fields"]["event_id"] == "input"
            assert await ws.receive_json(timeout=5) == {"type": "checkpoint", "cursor": 1}
            assert provider.requests == []
            with pytest.raises(TimeoutError):
                await ws.receive_json(timeout=0.15)
            await store.release_run(session_id="session", owner="held")
            await connection.resume(session_id="session")
    finally:
        await store.release_run(session_id="session", owner="held")


@spec(
    given="subscription query parameters",
    when="connecting",
    then="reject rather than replay",
)
@pytest.mark.parametrize("query", ["after=-1", "after=0", "after=100", "unexpected=value"])
async def test_live_subscription_rejects_query_parameters(make_runtime, serve, query):
    runtime, _ = await make_runtime(MockModelProvider([]))
    connection = client(await serve(runtime))
    await connection.create(session_id="session", model="mock/vendor/model")
    async with (
        ClientSession() as http,
        http.ws_connect(connection.session_url("session") + f"/events?{query}") as ws,
    ):
        await ws.send_json({"type": "authenticate", "token": TOKEN})
        frame = await ws.receive_json(timeout=5)
        assert frame["type"] == "error" and frame["error"]["code"] == "invalid_request"


@spec(
    given="a blocked model",
    when="admitting input",
    then="reply and disconnect before completion",
)
async def test_admission_returns_before_execution_and_client_disconnect_does_not_cancel_it(
    make_runtime, serve
):
    entered, release = asyncio.Event(), asyncio.Event()
    requests = []

    class Provider(MockModelProvider):
        async def complete(self, model_context, *, session_id, call_id):
            requests.append((model_context, session_id, call_id))
            entered.set()
            await release.wait()
            return ModelResponse(session_id=session_id, call_id=call_id, content="done")

    runtime, _ = await make_runtime(Provider([]))
    connection = client(await serve(runtime))
    await connection.create(session_id="session", model="mock/vendor/model")
    try:
        async with ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as http:
            async with asyncio.timeout(5):
                async with http.post(
                    connection.session_url("session") + "/messages",
                    json={"content": "work", "input_id": "input"},
                ) as response:
                    assert response.status == 200
                    receipt = await response.json()
            assert receipt == {"session_id": "session", "event_id": "input", "created": True}
        await asyncio.wait_for(entered.wait(), timeout=5)
        resource = await connection.status(session_id="session")
        assert len(resource["calls"]) == 1
        assert resource["calls"][0]["status"] == "executing"
        assert resource["calls"][0]["result"] is None
        assert not release.is_set()
        history = await connection.history(session_id="session")
        assert _record_fields(history[1])["event_id"] == receipt["event_id"]
    finally:
        release.set()
    await asyncio.wait_for(runtime.wait_idle(session_id="session"), timeout=5)
    history = await connection.history(session_id="session")
    assert _record_fields(history[-1])["content"] == "done"
    assert len(requests) == 1


@spec(
    given="an internal error",
    when="crossing HTTP",
    then="return a logged fault, not success",
)
async def test_internal_failure_is_logged_and_is_not_a_successful_response(
    make_runtime, serve, caplog, monkeypatch
):
    from unittest.mock import AsyncMock

    runtime, store = await make_runtime(MockModelProvider([]))
    connection = client(await serve(runtime))
    await connection.create(session_id="session", model="mock/vendor/model")
    monkeypatch.setattr(
        store, "read_snapshot", AsyncMock(side_effect=ValueError("private diagnostic"))
    )
    with pytest.raises(ServiceError) as failure:
        await connection.status(session_id="session")
    assert "HTTP 500" in str(failure.value) and "private diagnostic" not in str(failure.value)
    assert "Service operation failed" in caplog.text and "private diagnostic" in caplog.text


@spec(
    given="a request failure",
    when="clients synchronize",
    then="retain it without completion",
)
async def test_request_failure_is_visible_in_history_and_live_events_without_completion(
    make_runtime, serve
):
    provider = MockModelProvider([TimeoutError("Model request timed out")])
    runtime, _ = await make_runtime(provider)
    connection = client(await serve(runtime))
    await connection.create(session_id="session", model="mock/vendor/model")
    before = await connection.history(session_id="session")
    async with connection.events(session_id="session") as stream:
        receipt = await connection.send(session_id="session", content="Work")
        assert receipt["created"]
        with pytest.raises(TimeoutError, match="timed out"):
            await runtime.wait_idle(session_id="session")
        history = await connection.history(session_id="session")
        pushed = [await asyncio.wait_for(anext(stream), timeout=5) for _ in history[len(before) :]]
    assert pushed == history[len(before) :]
    facts = [_record(item) for item in history]
    failures = [fact for fact in facts if fact["type"] == "CallAttemptFailedEvent"]
    assert len(failures) == 1
    failure_fields = failures[0]["fields"]
    assert isinstance(failure_fields, dict)
    reason = failure_fields["reason"]
    assert isinstance(reason, str) and "timed out" in reason
    assert not any(fact["type"] == "ModelResultEvent" for fact in facts)
    assert (await runtime.restore(session_id="session")).active_call.status == "executing"
    assert len(provider.requests) == 1


@spec(
    given="absent or cross-origin credentials",
    when="querying data",
    then="disclose nothing",
)
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong"},
        {"Authorization": f"Bearer {TOKEN}", "Origin": "https://untrusted.invalid"},
    ],
)
async def test_http_requires_explicit_same_origin_authority(make_runtime, serve, headers):
    runtime, _ = await make_runtime(MockModelProvider([]))
    url = await serve(runtime)
    async with ClientSession() as http, http.get(url + "/v1/models", headers=headers) as reply:
        assert reply.status == 401
        assert (await reply.json())["error"]["code"] == "unauthorized"


@spec(
    given="a socket to an unknown target",
    when="credentials are invalid",
    then="only auth fails",
)
async def test_websocket_authenticates_before_disclosing_session_existence(make_runtime, serve):
    runtime, _ = await make_runtime(MockModelProvider([]))
    url = await serve(runtime)
    async with (
        ClientSession() as http,
        http.ws_connect(url + "/v1/sessions/unknown/events") as ws,
    ):
        await ws.send_json({"type": "authenticate", "token": "wrong"})
        frame = await ws.receive_json(timeout=5)
        assert frame["error"]["code"] == "unauthorized"
        assert "unknown" not in json.dumps(frame)


@spec(
    given="optional content_blocks on POST /v1/sessions/{id}/messages",
    when="valid vs invalid payloads arrive",
    then="persist valid blocks in history and reject invalid ones",
)
async def test_send_message_accepts_optional_content_blocks_and_validates_payload(
    make_runtime, serve
):
    provider = MockModelProvider([response("Received")])
    runtime, _ = await make_runtime(provider)
    url = await serve(runtime)
    connection = client(url)
    await connection.create(session_id="attach-s1", model="mock/vendor/model")

    headers = {"Authorization": f"Bearer {TOKEN}"}
    async with ClientSession() as http:
        # Invalid block (image with non-image media_type) -> 400
        async with http.post(
            url + "/v1/sessions/attach-s1/messages",
            headers=headers,
            json={
                "content": "bad",
                "content_blocks": [{"type": "image", "media_type": "text/plain", "data": "AAAA"}],
            },
        ) as bad_reply:
            assert bad_reply.status == 400

        # Valid attachment-only message (empty content + file & image blocks) -> 200
        async with http.post(
            url + "/v1/sessions/attach-s1/messages",
            headers=headers,
            json={
                "content": "",
                "content_blocks": [
                    {
                        "type": "file",
                        "name": "log.txt",
                        "media_type": "text/plain",
                        "text": "hello log",
                    },
                    {
                        "type": "image",
                        "name": "pic.png",
                        "media_type": "image/png",
                        "data": "AAAA",
                    },
                ],
            },
        ) as ok_reply:
            assert ok_reply.status == 200
            receipt = await ok_reply.json()
            assert receipt["created"] is True

    await asyncio.wait_for(runtime.wait_idle(session_id="attach-s1"), timeout=5)
    history = await connection.history(session_id="attach-s1")
    user_events = [
        _record_fields(item) for item in history if _record(item)["type"] == "UserInputEvent"
    ]
    assert len(user_events) == 1
    content_blocks = user_events[0]["content_blocks"]
    assert isinstance(content_blocks, dict)
    encoded_blocks = content_blocks["tuple"]
    assert isinstance(encoded_blocks, list)
    assert len(encoded_blocks) == 2
    first_block, second_block = encoded_blocks
    assert isinstance(first_block, dict) and isinstance(second_block, dict)
    first_fields, second_fields = first_block["fields"], second_block["fields"]
    assert isinstance(first_fields, dict) and isinstance(second_fields, dict)
    assert first_fields["name"] == "log.txt"
    assert second_fields["media_type"] == "image/png"


@spec(
    given="a redirected handshake",
    when="connecting",
    then="no credentials reach another endpoint",
)
async def test_websocket_redirect_cannot_forward_host_authority():
    received = []

    async def destination(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        received.append(await ws.receive_json(timeout=5))
        await ws.close()
        return ws

    other = web.Application()
    other.router.add_get("/capture", destination)
    async with TestServer(other) as target:

        async def redirect(request):
            raise web.HTTPFound(str(target.make_url("/capture")))

        app = web.Application()
        app.router.add_get("/v1/sessions/session/events", redirect)
        async with (
            TestServer(app) as source,
        ):
            with pytest.raises(ServiceError, match="redirect"):
                async with client(str(source.make_url("/"))).events(session_id="session"):
                    pytest.fail("Redirected subscription must not become ready")
        assert received == []


@spec(
    given="a running Service",
    when="a new CLI process inspects",
    then="it uses only the wire",
)
async def test_real_cli_process_uses_service_without_loading_harness(make_runtime, serve):
    runtime, _ = await make_runtime(MockModelProvider([]))
    url = await serve(runtime)
    await client(url).create(session_id="session", model="mock/vendor/model")
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import runpy, sys; sys.modules['duraagent.harness'] = None; "
        "runpy.run_module('duraagent.clients.cli', run_name='__main__')",
        "--url",
        url,
        "session",
        "status",
        "session",
        env={**os.environ, "DURA_AGENT_TOKEN": TOKEN},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        output, error = await asyncio.wait_for(process.communicate(), timeout=15)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    assert process.returncode == 0, error.decode()
    assert json.loads(output)["config"]["model"]["name"] == "mock/vendor/model"


@spec(
    given="initial metadata and HTTP PATCH /metadata updates",
    when="applied",
    then="merge durably with idempotency and expected error codes",
)
async def test_session_metadata_create_and_patch_round_trip_over_http(make_runtime, serve):
    runtime, store = await make_runtime(MockModelProvider([]))
    url = await serve(runtime)
    connection = client(url)

    created = await connection.create(
        session_id="meta/session",
        model="mock/vendor/model",
        metadata={"parent_id": "root", "keep": 1, "drop": "old"},
    )
    assert created["metadata"] == {"parent_id": "root", "keep": 1, "drop": "old"}

    updated = await connection.update_metadata(
        session_id="meta/session",
        metadata={"drop": None, "tag": "v2"},
        event_id="patch-1",
    )
    assert set(updated) == {
        "session_id",
        "model",
        "metadata",
        "execution_state",
        "waiting_call_count",
        "pending_input_count",
        "last_wake_source",
        "needs_attention",
        "can_resume",
        "created_at",
        "updated_at",
    }
    assert updated["session_id"] == "meta/session"
    assert updated["model"] == "mock/vendor/model"
    assert updated["metadata"] == {"parent_id": "root", "keep": 1, "tag": "v2"}
    assert updated["execution_state"] == "idle"
    assert updated["waiting_call_count"] == 0
    assert updated["pending_input_count"] == 0

    history_len = len(await store.read_history(session_id="meta/session"))
    assert history_len == 2

    # Idempotent retry with the same event_id does not append another event
    replayed = await connection.update_metadata(
        session_id="meta/session",
        metadata={"drop": None, "tag": "v2"},
        event_id="patch-1",
    )
    assert replayed == updated
    assert len(await store.read_history(session_id="meta/session")) == history_len

    # Reusing the same event_id with a different metadata payload returns 400 invalid_request
    with pytest.raises(RequestError) as conflicting:
        await connection.update_metadata(
            session_id="meta/session",
            metadata={"drop": None, "tag": "different"},
            event_id="patch-1",
        )
    assert conflicting.value.code == "invalid_request"
    assert len(await store.read_history(session_id="meta/session")) == history_len

    # Listed summary reflects updated metadata
    summaries = await connection.sessions()
    assert summaries == [updated]

    # Unknown session returns 404 session_not_found
    with pytest.raises(RequestError) as missing:
        await connection.update_metadata(session_id="missing", metadata={"a": 1})
    assert missing.value.code == "session_not_found"

    # Invalid HTTP PATCH payloads return 400 invalid_request
    headers = {"Authorization": f"Bearer {TOKEN}"}
    patch_url = f"{url}/v1/sessions/meta%2Fsession/metadata"
    async with ClientSession(headers=headers) as http:
        for body, content_type in (
            ("{not-json", "application/json"),
            (json.dumps({"metadata": ["not-an-object"]}), "application/json"),
            (json.dumps({"metadata": {"a": 1}, "extra": True}), "application/json"),
            (json.dumps({}), "application/json"),
            (json.dumps({"metadata": {"a": 1}}), "text/plain"),
        ):
            async with http.patch(
                patch_url,
                data=body,
                headers={"Content-Type": content_type},
            ) as response:
                assert response.status == 400
                payload = await response.json()
                assert payload["error"]["code"] == "invalid_request"

        # Invalid initial metadata on POST create returns 400 invalid_request
        async with http.post(
            f"{url}/v1/sessions",
            json={"session_id": "bad-meta", "model": "mock/vendor/model", "metadata": [1, 2]},
        ) as response:
            assert response.status == 400
            payload = await response.json()
            assert payload["error"]["code"] == "invalid_request"


@spec(
    given="HTTP session creation and PATCH /metadata requests",
    when="an invalid or mutating mode is sent",
    then="reject it with HTTP 400",
)
async def test_session_mode_immutability_and_validation_over_http(make_runtime, serve):
    runtime, _ = await make_runtime(MockModelProvider([]))
    url = await serve(runtime)
    connection = client(url)

    async with ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as http:
        async with http.post(
            url + "/v1/sessions",
            json={
                "session_id": "bad-mode",
                "model": "mock/vendor/model",
                "metadata": {"mode": "invalid"},
            },
        ) as reply:
            assert reply.status == 400
            assert (await reply.json())["error"]["code"] == "invalid_request"

        await connection.create(
            session_id="fg-http",
            model="mock/vendor/model",
            metadata={"title": "FG"},
        )
        await connection.create(
            session_id="bg-http",
            model="mock/vendor/model",
            metadata={"title": "BG", "mode": "background"},
        )

        # Idempotent same-mode and non-mode updates succeed.
        fg_ok = await connection.update_metadata(
            session_id="fg-http", metadata={"title": "FG Renamed", "mode": "foreground"}
        )
        assert fg_ok["metadata"] == {"title": "FG Renamed", "mode": "foreground"}
        bg_ok = await connection.update_metadata(
            session_id="bg-http", metadata={"title": "BG Renamed", "mode": "background"}
        )
        assert bg_ok["metadata"] == {"title": "BG Renamed", "mode": "background"}

        # Mode transitions and invalid/null mode values return HTTP 400 invalid_request.
        for session_id, bad_patch in (
            ("fg-http", {"mode": "background"}),
            ("bg-http", {"mode": "foreground"}),
            ("bg-http", {"mode": None}),
            ("fg-http", {"mode": "unknown"}),
            ("fg-http", {"mode": 123}),
        ):
            async with http.patch(
                connection.session_url(session_id) + "/metadata",
                json={"metadata": bad_patch},
            ) as reply:
                assert reply.status == 400
                assert (await reply.json())["error"]["code"] == "invalid_request"
