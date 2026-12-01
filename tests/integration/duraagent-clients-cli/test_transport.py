import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from jsonschema import Draft202012Validator, ValidationError

from duraagent.clients.cli._wire import (
    MODELS_SCHEMA,
    SESSIONS_SCHEMA,
)
from duraagent.clients.cli.transport import HttpConnection, ServiceError
from duraagent.services.protocol import RequestError


@pytest.mark.parametrize("transport", ["http", "websocket"])
@pytest.mark.parametrize(
    ("code", "status"),
    [
        ("unauthorized", 401),
        ("runtime_not_found", 404),
        ("invalid_request", 400),
        ("session_not_found", 404),
        ("session_exists", 409),
        ("binding_mismatch", 409),
        ("execution_conflict", 409),
    ],
)
async def test_service_errors_survive_each_client_transport(transport, code, status):
    async def reject(request):
        error = {"code": code, "message": "Rejected"}
        if transport == "http":
            return web.json_response({"error": error}, status=status)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive_json()
        await ws.send_json({"type": "error", "error": error})
        await ws.close(code=1008)
        return ws

    app = web.Application()
    app.router.add_get("/v1/runtimes/main/sessions/session", reject)
    app.router.add_get("/v1/runtimes/main/sessions/session/events", reject)
    async with TestServer(app) as server:
        connection = HttpConnection(str(server.make_url("/")), runtime="main", token="test")
        with pytest.raises(RequestError) as caught:
            if transport == "http":
                await connection.status(session_id="session")
            else:
                async with connection.events(session_id="session"):
                    pytest.fail("A rejected subscription must not become ready")
        assert caught.value.code == code and caught.value.message == "Rejected"


@pytest.mark.parametrize(
    "initial",
    [
        {"type": "checkpoint", "cursor": True},
        {"type": "checkpoint", "cursor": -2},
        {"type": "checkpoint", "cursor": "0"},
        {"type": "checkpoint"},
        {"type": "event", "item": {}},
        [],
    ],
)
async def test_live_subscription_requires_a_valid_initial_checkpoint(initial):
    async def events(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive_json(timeout=5)
        await ws.send_json(initial)
        await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/v1/runtimes/main/sessions/session/events", events)
    async with TestServer(app) as server:
        connection = HttpConnection(str(server.make_url("/")), runtime="main", token="test-token")
        with pytest.raises(ServiceError):
            async with connection.events(session_id="session"):
                pytest.fail("Invalid checkpoint must not establish subscription readiness")


@pytest.mark.parametrize(
    ("kind", "position", "message"),
    [
        ("event", 7, "not contiguous"),
        ("event", 5, "not contiguous"),
        ("checkpoint", 6, "checkpoint skips history"),
        ("checkpoint", True, "checkpoint skips history"),
        ("unknown", 5, "Unknown WebSocket envelope"),
    ],
)
async def test_live_client_rejects_gaps_duplicates_and_invalid_checkpoints(kind, position, message):
    async def events(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive_json(timeout=5)
        await ws.send_json({"type": "checkpoint", "cursor": 5})
        frame = {"type": kind, "cursor": position}
        if kind == "event":
            frame = {
                "type": "event",
                "item": {
                    "index": position,
                    "recorded_at": "2026-01-01T00:00:00+00:00",
                    "event": {"version": 1, "record": {"type": "UserInputEvent", "fields": {}}},
                },
            }
        await ws.send_json(frame)
        await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/v1/runtimes/main/sessions/session/events", events)
    async with TestServer(app) as server:
        connection = HttpConnection(str(server.make_url("/")), runtime="main", token="test-token")
        async with connection.events(session_id="session") as stream:
            with pytest.raises(ServiceError, match=message):
                await anext(stream)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        ["github-copilot/openai/model"],
        [{"name": "github-copilot/openai/model"}],
        [{"name": "x", "provider_id": "", "provider_type": "p", "vendor": "v", "model_id": "m"}],
    ],
)
async def test_model_catalog_requires_complete_identity_resources(payload):
    with pytest.raises(ValidationError):
        Draft202012Validator(MODELS_SCHEMA).validate(payload)

    async def models(request):
        return web.json_response(payload)

    app = web.Application()
    app.router.add_get("/v1/runtimes/main/models", models)
    async with TestServer(app) as server:
        connection = HttpConnection(str(server.make_url("/")), runtime="main", token="test-token")
        with pytest.raises(ValidationError):
            await connection.models()


_VALID_SUMMARY = {
    "session_id": "session",
    "model": "mock/vendor/model",
    "metadata": {},
    "execution_state": "idle",
    "waiting_call_count": 0,
    "pending_input_count": 0,
    "last_wake_source": None,
    "needs_attention": False,
    "created_at": "2026-01-01T00:00:00+00:00",
    "updated_at": "2026-01-01T00:00:00+00:00",
}


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"sessions": []},
        ["session"],
        [{}],
        [{"session_id": "session"}],
        [{**_VALID_SUMMARY, "session_id": None}],
        [{**_VALID_SUMMARY, "session_id": 1}],
        [{**_VALID_SUMMARY, "session_id": ""}],
        [{**_VALID_SUMMARY, "session_id": " \n\t"}],
        [{**_VALID_SUMMARY, "execution_state": "failed"}],
        [{**_VALID_SUMMARY, "waiting_call_count": -1}],
        [{**_VALID_SUMMARY, "pending_input_count": -1}],
        [{**_VALID_SUMMARY, "state": "idle"}],
        [_VALID_SUMMARY, _VALID_SUMMARY],
    ],
)
async def test_session_directory_requires_unique_summary_resources(payload):
    with pytest.raises(ValidationError):
        Draft202012Validator(SESSIONS_SCHEMA).validate(payload)

    async def sessions(request):
        return web.json_response(payload)

    app = web.Application()
    app.router.add_get("/v1/runtimes/main/sessions", sessions)
    async with TestServer(app) as server:
        connection = HttpConnection(str(server.make_url("/")), runtime="main", token="test-token")
        with pytest.raises(ValidationError):
            await connection.sessions()


async def test_session_directory_rejects_duplicate_session_ids_with_distinct_fields():
    payload = [_VALID_SUMMARY, {**_VALID_SUMMARY, "waiting_call_count": 1}]

    async def sessions(request):
        return web.json_response(payload)

    app = web.Application()
    app.router.add_get("/v1/runtimes/main/sessions", sessions)
    async with TestServer(app) as server:
        connection = HttpConnection(str(server.make_url("/")), runtime="main", token="test-token")
        with pytest.raises(ValidationError, match="duplicate session_id"):
            await connection.sessions()


async def test_update_metadata_round_trips_patch_and_validates_summary():
    received = []

    async def patch_metadata(request):
        received.append((request.method, request.raw_path, await request.json()))
        return web.json_response({**_VALID_SUMMARY, "metadata": {"tag": "v2"}})

    app = web.Application()
    app.router.add_patch("/v1/runtimes/main/sessions/session/metadata", patch_metadata)
    async with TestServer(app) as server:
        connection = HttpConnection(str(server.make_url("/")), runtime="main", token="test-token")
        result = await connection.update_metadata(
            session_id="session",
            metadata={"tag": "v2", "old": None},
            event_id="evt-1",
        )
        assert result["metadata"] == {"tag": "v2"}
        assert received == [
            (
                "PATCH",
                "/v1/runtimes/main/sessions/session/metadata",
                {"metadata": {"tag": "v2", "old": None}, "event_id": "evt-1"},
            )
        ]


async def test_submit_external_event_round_trips_and_validates_receipt():
    received = []

    async def post_external(request):
        received.append((request.method, request.raw_path, await request.json()))
        return web.json_response({"session_id": "session", "event_id": "ext-1", "created": True})

    app = web.Application()
    app.router.add_post("/v1/runtimes/main/sessions/session/events/external", post_external)
    async with TestServer(app) as server:
        connection = HttpConnection(str(server.make_url("/")), runtime="main", token="test-token")
        result = await connection.submit_external_event(
            session_id="session",
            source="email",
            name="received",
            value={"subject": "hi"},
            event_id="ext-1",
            causation_id="cause-1",
            correlation_id="corr-1",
        )
        assert result == {"session_id": "session", "event_id": "ext-1", "created": True}
        assert received == [
            (
                "POST",
                "/v1/runtimes/main/sessions/session/events/external",
                {
                    "source": "email",
                    "name": "received",
                    "value": {"subject": "hi"},
                    "event_id": "ext-1",
                    "causation_id": "cause-1",
                    "correlation_id": "corr-1",
                },
            )
        ]


async def test_live_subscription_handles_ephemeral_frames_without_advancing_cursor():
    async def events(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive_json(timeout=5)
        await ws.send_json({"type": "checkpoint", "cursor": 0})
        await ws.send_json(
            {
                "type": "ephemeral",
                "item": {
                    "session_id": "session",
                    "call_id": "c1",
                    "kind": "model_delta",
                    "text": "hi",
                    "data": None,
                    "timestamp": "2026-01-01T00:00:00+00:00",
                },
            }
        )
        await ws.send_json(
            {
                "type": "event",
                "item": {
                    "index": 1,
                    "recorded_at": "2026-01-01T00:00:01+00:00",
                    "event": {"type": "ModelResultEvent", "call_id": "c1", "content": "hi"},
                },
            }
        )
        await ws.send_json({"type": "checkpoint", "cursor": 1})
        await ws.close(code=1000)
        return ws

    app = web.Application()
    app.router.add_get("/v1/runtimes/main/sessions/session/events", events)
    async with TestServer(app) as server:
        connection = HttpConnection(str(server.make_url("/")), runtime="main", token="test-token")
        received_ephemerals = []
        async with connection.events(
            session_id="session", on_ephemeral=received_ephemerals.append
        ) as stream:
            durable = [item async for item in stream]
        assert len(received_ephemerals) == 1
        assert received_ephemerals[0]["text"] == "hi"
        assert [item["index"] for item in durable] == [1]

        # Backwards-compatible caller omitting on_ephemeral ignores ephemeral frames cleanly
        async with connection.events(session_id="session") as stream:
            durable_plain = [item async for item in stream]
        assert [item["index"] for item in durable_plain] == [1]


@pytest.mark.parametrize("code", ["unauthorized", "runtime_not_found", "invalid_request"])
async def test_runtime_events_propagates_request_errors(code):
    async def reject(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive_json()
        await ws.send_json({"type": "error", "error": {"code": code, "message": "Rejected"}})
        await ws.close(code=1008)
        return ws

    app = web.Application()
    app.router.add_get("/v1/runtimes/main/events", reject)
    async with TestServer(app) as server:
        connection = HttpConnection(str(server.make_url("/")), runtime="main", token="test-token")
        with pytest.raises(RequestError) as caught:
            async with connection.runtime_events():
                pytest.fail("Rejected runtime subscription must not yield")
        assert caught.value.code == code and caught.value.message == "Rejected"


@pytest.mark.parametrize(
    "initial",
    [
        {"type": "checkpoint", "cursor": 0},
        {"type": "ready", "extra": True},
        {"type": "observation", "item": {}},
        [],
    ],
)
async def test_runtime_events_requires_exact_initial_ready_frame(initial):
    async def runtime_events(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive_json(timeout=5)
        await ws.send_json(initial)
        await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/v1/runtimes/main/events", runtime_events)
    async with TestServer(app) as server:
        connection = HttpConnection(str(server.make_url("/")), runtime="main", token="test-token")
        with pytest.raises(ServiceError):
            async with connection.runtime_events():
                pytest.fail("Invalid ready frame must not yield")


async def test_runtime_events_validates_and_streams_observations():
    observation = {
        "kind": "session_created",
        "session_id": "session",
        "summary": _VALID_SUMMARY,
        "timestamp": "2026-01-01T00:00:00+00:00",
    }

    async def runtime_events(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        auth = await ws.receive_json(timeout=5)
        assert auth == {"type": "authenticate", "token": "test-token"}
        await ws.send_json({"type": "ready"})
        await ws.send_json({"type": "observation", "item": observation})
        await ws.close(code=1000)
        return ws

    app = web.Application()
    app.router.add_get("/v1/runtimes/main/events", runtime_events)
    async with TestServer(app) as server:
        connection = HttpConnection(str(server.make_url("/")), runtime="main", token="test-token")
        async with connection.runtime_events() as stream:
            items = [item async for item in stream]
        assert items == [observation]


@pytest.mark.parametrize(
    ("frame", "match"),
    [
        ({"type": "unknown"}, "Unknown WebSocket envelope"),
        ({"type": "observation", "item": {}, "extra": 1}, "Malformed WebSocket observation"),
        (
            {
                "type": "observation",
                "item": {
                    "kind": "session_created",
                    "session_id": "other",
                    "summary": _VALID_SUMMARY,
                    "timestamp": "2026-01-01T00:00:00+00:00",
                },
            },
            "does not match summary",
        ),
    ],
)
async def test_runtime_events_rejects_malformed_or_mismatched_frames(frame, match):
    async def runtime_events(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive_json(timeout=5)
        await ws.send_json({"type": "ready"})
        await ws.send_json(frame)
        await ws.close(code=1000)
        return ws

    app = web.Application()
    app.router.add_get("/v1/runtimes/main/events", runtime_events)
    async with TestServer(app) as server:
        connection = HttpConnection(str(server.make_url("/")), runtime="main", token="test-token")
        async with connection.runtime_events() as stream:
            with pytest.raises(ServiceError, match=match):
                await anext(stream)


async def test_runtimes_lists_available_runtime_names_and_validates_schema():
    async def runtimes(request):
        return web.json_response({"runtimes": ["alpha", "main"]})

    app = web.Application()
    app.router.add_get("/v1/runtimes", runtimes)
    async with TestServer(app) as server:
        connection = HttpConnection(str(server.make_url("/")), runtime="main", token="test-token")
        assert await connection.runtimes() == ["alpha", "main"]


@pytest.mark.parametrize("payload", [{}, {"runtimes": "main"}, {"runtimes": ["a", "a"]}])
async def test_runtimes_rejects_invalid_payloads(payload):
    async def runtimes(request):
        return web.json_response(payload)

    app = web.Application()
    app.router.add_get("/v1/runtimes", runtimes)
    async with TestServer(app) as server:
        connection = HttpConnection(str(server.make_url("/")), runtime="main", token="test-token")
        with pytest.raises(ValidationError):
            await connection.runtimes()
