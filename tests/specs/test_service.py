"""Network acceptance uses real loopback sockets, SDK execution and durable storage."""

import asyncio
import json
import os
import sys
from contextlib import aclosing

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
@pytest.mark.diagram("service-protocol:rest")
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
async def test_rest_resources_preserve_sdk_creation_admission_and_final_results(
    make_runtime, serve, runtime_id, session_id
):
    """Given a socket Service, when resources are mutated, then SDK guarantees survive the wire."""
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
    retry = await connection.send(session_id=session_id, content="ignored", input_id="input")
    assert retry["admission"] == {"created": False, "fact_id": "input"}
    assert await connection.history(session_id=session_id) == history
    assert await connection.resume(session_id=session_id) == await connection.status(
        session_id=session_id
    )
    assert len(provider.requests) == 1


@pytest.mark.spec("SVC-001", "POL-001")
@pytest.mark.diagram("service-protocol:rest")
@pytest.mark.parametrize("approved", [True, False])
async def test_network_answers_are_interpreted_by_sdk_policy(make_runtime, serve, approved):
    """Given a Question, when answered over REST, then SDK Policy decides execution."""

    class Approval:
        id = "approval"
        version = "1"
        phases = ("before",)

        @property
        def binding(self):
            return {}

        async def intercept(self, context):
            answer = next((fact for fact in context.facts if fact.name == "approved"), None)
            if answer is not None:
                return Continue() if answer.value else Reject(reason="Denied")
            question = context.question(
                "permission", None, answer_kind="approved", answer_version=1
            )
            return Wait(facts=(question,), dependencies=(question.fact_id,))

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
@pytest.mark.diagram("service-protocol:rest")
async def test_network_confirmation_preserves_sdk_outcome_rules(make_runtime, serve):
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
@pytest.mark.diagram("service-protocol:rest")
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
@pytest.mark.diagram("service-protocol:routing")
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


@pytest.mark.spec("SVC-003")
@pytest.mark.diagram("service-protocol:stream")
async def test_websocket_reconnect_replays_ordered_committed_history(make_runtime, serve):
    """Given a processed cursor, when reconnecting after new work, then replay only later Facts."""
    runtime, _ = await make_runtime(MockModelProvider([response()]))
    connection = client(await serve({"main": runtime}))
    await connection.create(session_id="session", model="test")
    async with aclosing(connection.events(session_id="session")) as stream:
        first = await asyncio.wait_for(anext(stream), timeout=5)
        assert first["index"] == 0
    await connection.send(session_id="session", content="work", input_id="input")
    expected = (await connection.history(session_id="session"))[1:]
    async with aclosing(connection.events(session_id="session", after=first["index"])) as stream:
        actual = [await asyncio.wait_for(anext(stream), timeout=5) for _ in expected]
    assert actual == expected


@pytest.mark.spec("SVC-003", "RUN-009")
@pytest.mark.diagram("service-protocol:stream")
async def test_subscription_never_publishes_pending_input_as_accepted_history(make_runtime, serve):
    """Given a lease-blocked input, when observing progress, then stream only committed Facts."""
    provider = MockModelProvider([response()])
    runtime, store = await make_runtime(provider)
    url = await serve({"main": runtime})
    connection = client(url)
    await connection.create(session_id="session", model="test")
    assert await store.acquire_run(session_id="session", owner="held", lease_seconds=60)
    try:
        async with (
            ClientSession() as http,
            http.ws_connect(connection.session_url("session") + "/events?after=0") as ws,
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
            assert event["type"] == "fact" and event["item"]["index"] == 1
    finally:
        await store.release_run(session_id="session", owner="held")


@pytest.mark.spec("SVC-003")
@pytest.mark.diagram("service-protocol:stream")
@pytest.mark.parametrize("after", [-2, 1, 100])
async def test_invalid_websocket_cursor_is_an_explicit_rejection(make_runtime, serve, after):
    """Given an invalid history position, when subscribing, then reject rather than skip Facts."""
    runtime, _ = await make_runtime(MockModelProvider([]))
    connection = client(await serve({"main": runtime}))
    await connection.create(session_id="session", model="test")
    async with (
        ClientSession() as http,
        http.ws_connect(connection.session_url("session") + f"/events?after={after}") as ws,
    ):
        await ws.send_json({"type": "authenticate", "token": TOKEN})
        frame = await ws.receive_json(timeout=5)
        assert frame["type"] == "error" and frame["error"]["code"] == "invalid_request"


@pytest.mark.spec("SVC-004", "SVC-002")
@pytest.mark.diagram("service-protocol:failure", "service-protocol:routing")
async def test_disconnect_does_not_cancel_shared_sdk_execution(make_runtime, serve):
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
@pytest.mark.diagram("service-protocol:failure")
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
@pytest.mark.diagram("service-protocol:authentication")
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
@pytest.mark.diagram("service-protocol:authentication")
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
@pytest.mark.diagram("service-protocol:authentication")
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
            aclosing(client(str(source.make_url("/"))).events(session_id="session")) as stream,
        ):
            with pytest.raises(ServiceError, match="redirect"):
                await asyncio.wait_for(anext(stream), timeout=5)
        assert received == []


@pytest.mark.spec("SVC-001", "ARC-003")
@pytest.mark.diagram("service-protocol:rest")
async def test_real_cli_process_uses_service_without_loading_sdk(make_runtime, serve):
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
