"""Network acceptance uses real loopback sockets, Harness execution and durable storage."""

import asyncio
import json
import os
import sys

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

from duraagent.clients.cli.transport import HttpConnection, ServiceError
from duraagent.harness.extensions.api import CallContributions, Extension
from duraagent.harness.runtime import Continue, ModelResponse, Reject, Wait
from duraagent.harness.testing import MockModelProvider
from duraagent.services.protocol import RequestError

TOKEN = "test-only-service-token-not-a-credential"


def client(url, runtime="main"):
    return HttpConnection(url, runtime=runtime, token=TOKEN)


def response(text="done"):
    return ModelResponse(session_id="template", call_id="template", content=text)


@pytest.mark.spec("SVC-001", "RUN-008", "RUN-001")
@pytest.mark.diagram("services-protocol:rest")
@pytest.mark.parametrize(
    ("runtime_id", "session_id"),
    [
        ("main", "session"),
        ("main", "space / encoded"),
        ("..", "."),
        (".", ".."),
        ("runtime/path", "a?b#c%"),
    ],
)
async def test_rest_resources_preserve_harness_creation_admission_and_final_results(
    make_runtime, serve, runtime_id, session_id
):
    """Given a Service, when resources change, then Harness guarantees survive the wire."""
    provider = MockModelProvider([response()])
    runtime, _ = await make_runtime(provider)
    connection = client(await serve({runtime_id: runtime}), runtime_id)
    created = await connection.create(session_id=session_id, model="provider-independent-model")
    assert created["state"] == "idle"
    with pytest.raises(RequestError) as rejected:
        await connection.create(session_id=session_id, model="replacement")
    assert rejected.value.code == "session_exists"
    result = await connection.send(session_id=session_id, content="work", input_id="input")
    assert result["latest_model_result"]["content"] == "done"
    history = await connection.history(session_id=session_id)
    assert all(set(item) == {"index", "recorded_at", "event"} for item in history)
    assert [item["event"]["record"]["type"] for item in history] == [
        "SessionCreatedEvent",
        "UserInputEvent",
        "ModelCallRequestEvent",
        "ModelResultEvent",
    ]
    assert all(item["event"]["version"] == 1 for item in history)
    assert history[1]["event"]["record"]["fields"]["event_id"] == "input"
    retry = await connection.send(session_id=session_id, content="ignored", input_id="input")
    assert retry["admission"] == {"created": False, "event_id": "input"}
    assert await connection.history(session_id=session_id) == history
    assert await connection.resume(session_id=session_id) == await connection.status(
        session_id=session_id
    )
    assert len(provider.requests) == 1


@pytest.mark.spec("SVC-001", "POL-001")
@pytest.mark.diagram("services-protocol:rest")
@pytest.mark.parametrize("approved", [True, False])
async def test_network_answers_are_interpreted_by_harness_policy(make_runtime, serve, approved):
    """Given a QuestionEvent, when answered over REST, then Harness Policy decides execution."""

    class Approval:
        id = "approval"
        version = "1"
        phases = ("before",)

        @property
        def binding(self):
            return {}

        async def intercept(self, context):
            answer = next((event for event in context.events if event.name == "approved"), None)
            if answer is not None:
                return Continue() if answer.value else Reject(reason="Denied")
            question = context.question(
                "permission", None, answer_kind="approved", answer_version=1
            )
            return Wait(events=(question,), dependencies=(question.event_id,))

    extension = Extension(
        id="approval", version="1", model_call=CallContributions(interceptors=(Approval(),))
    )
    provider = MockModelProvider([response()])
    runtime, _ = await make_runtime(provider, extensions=(extension,))
    connection = client(await serve({"main": runtime}))
    await connection.create(session_id="session", model="test")
    waiting = await connection.send(session_id="session", content="work")
    assert waiting["state"] == "waiting" and provider.requests == []
    question_id = waiting["questions"][0]["question_id"]
    finished = await connection.answer(
        session_id="session", question_id=question_id, value=approved
    )
    assert finished["state"] == ("idle" if approved else "failed")
    assert len(provider.requests) == int(approved)
    with pytest.raises(RequestError) as rejected:
        await connection.answer(session_id="session", question_id=question_id, value=approved)
    assert rejected.value.code == "question_not_open"


@pytest.mark.spec("SVC-001", "RUN-004")
@pytest.mark.diagram("services-protocol:rest")
async def test_network_confirmation_preserves_harness_outcome_rules(make_runtime, serve):
    """Given uncertain output, when confirmed over REST, then validate without reexecution."""
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template", call_id="template", content="partial", stop_reason="length"
            )
        ]
    )
    runtime, _ = await make_runtime(provider)
    connection = client(await serve({"main": runtime}))
    await connection.create(session_id="session", model="test")
    pending = await connection.send(session_id="session", content="work")
    assert pending["state"] == "unresolved"
    call_id = pending["active_calls"][0]["call_id"]
    with pytest.raises(RequestError) as rejected:
        await connection.confirm(
            session_id="session", call_id=call_id, outcome="succeeded", result=1
        )
    assert rejected.value.code == "confirmation_rejected"
    final = await connection.confirm(
        session_id="session", call_id=call_id, outcome="succeeded", result="known"
    )
    assert final["latest_model_result"]["content"] == "known" and len(provider.requests) == 1


@pytest.mark.spec("SVC-001")
@pytest.mark.diagram("services-protocol:rest")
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
    """Given malformed request data, when sent over HTTP, then rejection leaves history intact."""
    runtime, _ = await make_runtime(MockModelProvider([]))
    url = await serve({"main": runtime})
    connection = client(url)
    await connection.create(session_id="session", model="test")
    before = await connection.history(session_id="session")
    async with (
        ClientSession() as http,
        http.post(
            url + "/v1/runtimes/main/sessions/session/messages",
            data=body,
            headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
        ) as reply,
    ):
        assert reply.status == 400
        assert (await reply.json())["error"]["code"] == "invalid_request"
    assert await connection.history(session_id="session") == before


@pytest.mark.spec("SVC-002", "ARC-003")
@pytest.mark.diagram("services-protocol:routing")
async def test_clients_share_instances_and_select_other_runtimes_and_services(
    make_runtime, make_store, serve
):
    """Given colliding Session IDs, when clients switch targets, then routing is explicit."""
    left, _ = await make_runtime(MockModelProvider([]), store=make_store("left"))
    right, _ = await make_runtime(MockModelProvider([]), store=make_store("right"))
    other, _ = await make_runtime(MockModelProvider([]), store=make_store("other"))
    url = await serve({"left": left, "right": right})
    other_url = await serve({"left": other})
    for connection, model in (
        (client(url, "left"), "left"),
        (client(url, "right"), "right"),
        (client(other_url, "left"), "other"),
    ):
        await connection.create(session_id="same", model=model)
    for connection, model in (
        (client(url, "left"), "left"),
        (client(other_url, "left"), "other"),
        (client(url, "right"), "right"),
        (client(url, "left"), "left"),
    ):
        assert (await connection.status(session_id="same"))["choices"]["model"]["name"] == model
    with pytest.raises(RequestError) as rejected:
        await client(url, "missing").status(session_id="same")
    assert rejected.value.code == "runtime_not_found"


@pytest.mark.spec("SVC-002", "SVC-003")
@pytest.mark.diagram("services-protocol:stream")
async def test_live_subscribers_share_new_events_without_replaying_history(make_runtime, serve):
    """Given two subscribed clients, when either submits work, then both receive every new Event."""
    provider = MockModelProvider([response("old"), response("shared"), response("remaining")])
    runtime, _ = await make_runtime(provider)
    url = await serve({"main": runtime})
    first, second = client(url), client(url)
    await first.create(session_id="session", model="test")
    await first.send(session_id="session", content="before subscription")
    before = await first.history(session_id="session")
    async with second.events(session_id="session") as right:
        async with first.events(session_id="session") as left:
            await first.send(session_id="session", content="shared work")
            expected = (await first.history(session_id="session"))[len(before) :]
            assert [await asyncio.wait_for(anext(left), timeout=5) for _ in expected] == expected
            assert [await asyncio.wait_for(anext(right), timeout=5) for _ in expected] == expected
        await second.send(session_id="session", content="after the other client leaves")
        remaining = (await second.history(session_id="session"))[len(before) + len(expected) :]
        assert [await asyncio.wait_for(anext(right), timeout=5) for _ in remaining] == remaining
    assert len(provider.requests) == 3


@pytest.mark.spec("SVC-003")
@pytest.mark.diagram("services-protocol:stream")
async def test_reconnecting_client_pulls_missed_history_and_applies_only_new_pushes(
    make_runtime, serve
):
    """Given an offline client, when reconnecting, then it pulls history before applying pushes."""
    runtime, _ = await make_runtime(MockModelProvider([response("offline"), response("live")]))
    connection = client(await serve({"main": runtime}))
    await connection.create(session_id="session", model="test")
    async with connection.events(session_id="session"):
        local = await connection.history(session_id="session")
    await connection.send(session_id="session", content="while disconnected")
    async with connection.events(session_id="session") as stream:
        restored = await connection.history(session_id="session")
        assert len(restored) > len(local)
        local = restored.copy()
        await connection.send(session_id="session", content="while connected")
        expected = await connection.history(session_id="session")
        for _ in expected[len(restored) :]:
            item = await asyncio.wait_for(anext(stream), timeout=5)
            assert item["index"] == len(local)
            local.append(item)
        assert local == expected


@pytest.mark.spec("SVC-003")
@pytest.mark.diagram("services-protocol:stream")
async def test_client_deduplicates_history_and_live_overlap_without_losing_events(
    make_runtime, serve
):
    """Given writes during catch-up, when merging pushes, then local state stays complete."""
    runtime, _ = await make_runtime(MockModelProvider([response("overlap"), response("live")]))
    connection = client(await serve({"main": runtime}))
    await connection.create(session_id="session", model="test")
    before = await connection.history(session_id="session")
    async with connection.events(session_id="session") as stream:
        await connection.send(session_id="session", content="before history read")
        local = await connection.history(session_id="session")
        await connection.send(session_id="session", content="after history read")
        expected = await connection.history(session_id="session")
        for _ in expected[len(before) :]:
            item = await asyncio.wait_for(anext(stream), timeout=5)
            if item["index"] < len(local):
                assert local[item["index"]] == item
                continue
            assert item["index"] == len(local)
            local.append(item)
        assert local == expected
        assert local[-1]["event"]["record"]["fields"]["content"] == "live"


@pytest.mark.spec("SVC-003", "RUN-009")
@pytest.mark.diagram("services-protocol:stream")
async def test_subscription_never_publishes_pending_input_as_accepted_history(make_runtime, serve):
    """Given a lease-blocked input, when observing progress, then stream only committed Events."""
    provider = MockModelProvider([response()])
    runtime, store = await make_runtime(provider)
    url = await serve({"main": runtime})
    connection = client(url)
    await connection.create(session_id="session", model="test")
    assert await store.acquire_run(session_id="session", owner="held", lease_seconds=60)
    try:
        async with (
            ClientSession() as http,
            http.ws_connect(connection.session_url("session") + "/events") as ws,
        ):
            await ws.send_json({"type": "authenticate", "token": TOKEN})
            assert await ws.receive_json(timeout=5) == {"type": "checkpoint", "cursor": 0}
            pending = await connection.send(session_id="session", content="work", input_id="input")
            assert pending["state"] == "pending" and provider.requests == []
            with pytest.raises(TimeoutError):
                await ws.receive_json(timeout=0.15)
            await store.release_run(session_id="session", owner="held")
            await connection.resume(session_id="session")
            event = await ws.receive_json(timeout=5)
            assert event["type"] == "event" and event["item"]["index"] == 1
            assert event["item"]["event"]["record"]["type"] == "UserInputEvent"
            assert event["item"]["event"]["record"]["fields"]["event_id"] == "input"
    finally:
        await store.release_run(session_id="session", owner="held")


@pytest.mark.spec("SVC-003")
@pytest.mark.diagram("services-protocol:stream")
@pytest.mark.parametrize("query", ["after=-1", "after=0", "after=100", "unexpected=value"])
async def test_live_subscription_rejects_query_parameters(make_runtime, serve, query):
    """Given subscription query parameters, when connecting, then reject rather than replay."""
    runtime, _ = await make_runtime(MockModelProvider([]))
    connection = client(await serve({"main": runtime}))
    await connection.create(session_id="session", model="test")
    async with (
        ClientSession() as http,
        http.ws_connect(connection.session_url("session") + f"/events?{query}") as ws,
    ):
        await ws.send_json({"type": "authenticate", "token": TOKEN})
        frame = await ws.receive_json(timeout=5)
        assert frame["type"] == "error" and frame["error"]["code"] == "invalid_request"


@pytest.mark.spec("SVC-004", "SVC-002")
@pytest.mark.diagram("services-protocol:failure", "services-protocol:routing")
async def test_disconnect_does_not_cancel_shared_harness_execution(make_runtime, serve):
    """Given a running Call, when its HTTP client disconnects, then shared execution continues."""
    entered, release = asyncio.Event(), asyncio.Event()
    requests = []

    class Provider:
        async def complete(self, context):
            requests.append(context)
            entered.set()
            await release.wait()
            return ModelResponse(
                session_id=context.session_id, call_id=context.request.call_id, content="done"
            )

    runtime, _ = await make_runtime(Provider())
    connection = client(await serve({"main": runtime}))
    await connection.create(session_id="session", model="test")
    sending = asyncio.create_task(
        connection.send(session_id="session", content="work", input_id="input")
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert (await connection.status(session_id="session"))["state"] == "pending"
        sending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await sending
    finally:
        release.set()

    async def completed():
        while True:
            view = await connection.status(session_id="session")
            if view["state"] == "idle":
                return view
            await asyncio.sleep(0.01)

    result = await asyncio.wait_for(completed(), timeout=5)
    assert result["latest_model_result"]["content"] == "done"
    assert len(requests) == 1


@pytest.mark.spec("SVC-004")
@pytest.mark.diagram("services-protocol:failure")
async def test_internal_failure_is_logged_and_is_not_a_successful_response(
    make_runtime, serve, caplog
):
    """Given an internal error, when crossing HTTP, then return a logged fault, not success."""
    runtime, _ = await make_runtime(MockModelProvider([ValueError("private diagnostic")]))
    connection = client(await serve({"main": runtime}))
    await connection.create(session_id="session", model="test")
    with pytest.raises(ServiceError) as failure:
        await connection.send(session_id="session", content="work")
    assert "HTTP 500" in str(failure.value) and "private diagnostic" not in str(failure.value)
    assert "Service operation failed" in caplog.text and "private diagnostic" in caplog.text


@pytest.mark.spec("SVC-005")
@pytest.mark.diagram("services-protocol:authentication")
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong"},
        {"Authorization": f"Bearer {TOKEN}", "Origin": "https://untrusted.invalid"},
    ],
)
async def test_http_requires_explicit_same_origin_authority(make_runtime, serve, headers):
    """Given absent or cross-origin credentials, when querying data, then disclose nothing."""
    runtime, _ = await make_runtime(MockModelProvider([]))
    url = await serve({"main": runtime})
    async with ClientSession() as http, http.get(url + "/v1/runtimes", headers=headers) as reply:
        assert reply.status == 401
        assert (await reply.json())["error"]["code"] == "unauthorized"


@pytest.mark.spec("SVC-005")
@pytest.mark.diagram("services-protocol:authentication")
async def test_websocket_authenticates_before_disclosing_runtime_or_session_existence(
    make_runtime, serve
):
    """Given a socket to an unknown target, when credentials are invalid, then only auth fails."""
    runtime, _ = await make_runtime(MockModelProvider([]))
    url = await serve({"main": runtime})
    async with (
        ClientSession() as http,
        http.ws_connect(url + "/v1/runtimes/unknown/sessions/unknown/events") as ws,
    ):
        await ws.send_json({"type": "authenticate", "token": "wrong"})
        frame = await ws.receive_json(timeout=5)
        assert frame["error"]["code"] == "unauthorized"
        assert "unknown" not in json.dumps(frame)


@pytest.mark.spec("SVC-005")
@pytest.mark.diagram("services-protocol:authentication")
async def test_websocket_redirect_cannot_forward_host_authority():
    """Given a redirected handshake, when connecting, then no credentials reach another endpoint."""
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
        app.router.add_get("/v1/runtimes/main/sessions/session/events", redirect)
        async with (
            TestServer(app) as source,
        ):
            with pytest.raises(ServiceError, match="redirect"):
                async with client(str(source.make_url("/"))).events(session_id="session"):
                    pytest.fail("Redirected subscription must not become ready")
        assert received == []


@pytest.mark.spec("SVC-001", "ARC-003")
@pytest.mark.diagram("services-protocol:rest")
async def test_real_cli_process_uses_service_without_loading_harness(make_runtime, serve):
    """Given a running Service, when a new CLI process inspects, then it uses only the wire."""
    runtime, _ = await make_runtime(MockModelProvider([]))
    url = await serve({"main": runtime})
    await client(url).create(session_id="session", model="test")
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import runpy, sys; sys.modules['duraagent.harness'] = None; "
        "runpy.run_module('duraagent.clients.cli', run_name='__main__')",
        "--url",
        url,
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
    assert json.loads(output)["choices"]["model"]["name"] == "test"
