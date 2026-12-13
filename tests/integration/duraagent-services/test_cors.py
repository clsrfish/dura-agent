"""Explicit opt-in CORS allowlist behavior for HTTP, preflight, and WebSocket routes."""

import pytest
from aiohttp import ClientSession, WSServerHandshakeError

from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from tests._support.spec import spec

TOKEN = "test-only-service-token-not-a-credential"
ALLOWED_ORIGIN = "http://127.0.0.1:5173"
OTHER_ORIGIN = "https://untrusted.invalid"


def _auth(origin: str | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {TOKEN}"}
    if origin is not None:
        headers["Origin"] = origin
    return headers


@spec(
    given="no CORS allowlist",
    when="foreign origins hit HTTP or WS routes",
    then="401 is returned",
)
async def test_default_deny_preserves_existing_origin_behavior(make_runtime, serve):
    runtime, _ = await make_runtime(MockModelProvider([]))
    url = await serve(runtime)

    async with ClientSession() as http:
        async with http.get(url + "/v1/models", headers=_auth()) as reply:
            assert reply.status == 200
            assert "Access-Control-Allow-Origin" not in reply.headers

        async with http.get(url + "/v1/models", headers=_auth(url)) as reply:
            assert reply.status == 200
            assert "Access-Control-Allow-Origin" not in reply.headers

        async with http.get(url + "/v1/models", headers=_auth(ALLOWED_ORIGIN)) as reply:
            assert reply.status == 401
            assert (await reply.json())["error"]["code"] == "unauthorized"
            assert "Access-Control-Allow-Origin" not in reply.headers

        async with http.options(url + "/v1/models", headers={"Origin": ALLOWED_ORIGIN}) as reply:
            assert reply.status == 401
            assert (await reply.json())["error"]["code"] == "unauthorized"
            assert "Access-Control-Allow-Origin" not in reply.headers

        with pytest.raises(WSServerHandshakeError) as exc_info:
            async with http.ws_connect(
                url + "/v1/events",
                headers={"Origin": ALLOWED_ORIGIN},
            ):
                pass
        assert exc_info.value.status == 401


@spec(
    given="allowlisted origins",
    when="OPTIONS omits auth",
    then="204 returns CORS headers",
)
async def test_preflight_options_allows_allowlisted_origin_without_bearer(make_runtime, serve):
    runtime, _ = await make_runtime(MockModelProvider([]))
    url = await serve(
        runtime,
        allowed_origins=("HTTP://LocalHost:5173", "https://app.example.com:443"),
    )

    async with ClientSession() as http:
        async with http.options(
            url + "/v1/sessions",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization, Content-Type",
            },
        ) as reply:
            assert reply.status == 204
            assert reply.headers["Access-Control-Allow-Origin"] == "http://localhost:5173"
            assert (
                reply.headers["Access-Control-Allow-Methods"] == "GET, POST, PATCH, DELETE, OPTIONS"
            )
            assert reply.headers["Access-Control-Allow-Headers"] == "Authorization, Content-Type"
            assert reply.headers["Access-Control-Max-Age"] == "600"
            assert reply.headers["Vary"] == "Origin"
            assert "Access-Control-Allow-Credentials" not in reply.headers

        async with http.options(
            url + "/v1/models",
            headers={"Origin": "https://app.example.com"},
        ) as reply:
            assert reply.status == 204
            assert reply.headers["Access-Control-Allow-Origin"] == "https://app.example.com"
            assert reply.headers["Vary"] == "Origin"

        async with http.options(
            url + "/v1/models",
            headers={"Origin": OTHER_ORIGIN},
        ) as reply:
            assert reply.status == 401
            assert (await reply.json())["error"]["code"] == "unauthorized"
            assert "Access-Control-Allow-Origin" not in reply.headers


@spec(
    given="an allowlisted origin",
    when="HTTP requests succeed or fail",
    then="CORS applies",
)
async def test_allowlisted_http_methods_and_errors_include_cors_headers(
    make_runtime, serve, monkeypatch
):
    runtime, _ = await make_runtime(MockModelProvider([]))
    url = await serve(runtime, allowed_origins=(ALLOWED_ORIGIN,))

    async with ClientSession() as http:
        async with http.get(url + "/v1/models", headers=_auth(ALLOWED_ORIGIN)) as reply:
            assert reply.status == 200
            assert reply.headers["Access-Control-Allow-Origin"] == ALLOWED_ORIGIN
            assert reply.headers["Vary"] == "Origin"
            assert "Access-Control-Allow-Credentials" not in reply.headers

        async with http.post(
            url + "/v1/sessions",
            headers=_auth(ALLOWED_ORIGIN),
            json={"session_id": "cors-session", "model": MOCK_MODEL.name},
        ) as reply:
            assert reply.status == 201
            assert reply.headers["Access-Control-Allow-Origin"] == ALLOWED_ORIGIN
            assert reply.headers["Vary"] == "Origin"
            assert "Access-Control-Allow-Credentials" not in reply.headers

        async with http.patch(
            url + "/v1/sessions/cors-session/metadata",
            headers=_auth(ALLOWED_ORIGIN),
            json={"metadata": {"title": "CORS test"}},
        ) as reply:
            assert reply.status == 200
            assert reply.headers["Access-Control-Allow-Origin"] == ALLOWED_ORIGIN
            assert reply.headers["Vary"] == "Origin"
            assert "Access-Control-Allow-Credentials" not in reply.headers

        # 401 missing Bearer token still carries CORS headers for allowlisted origin
        async with http.get(url + "/v1/models", headers={"Origin": ALLOWED_ORIGIN}) as reply:
            assert reply.status == 401
            assert (await reply.json())["error"]["code"] == "unauthorized"
            assert reply.headers["Access-Control-Allow-Origin"] == ALLOWED_ORIGIN
            assert reply.headers["Vary"] == "Origin"
            assert "Access-Control-Allow-Credentials" not in reply.headers

        # 400 invalid request body
        async with http.post(
            url + "/v1/sessions",
            headers=_auth(ALLOWED_ORIGIN),
            json={"unexpected": True},
        ) as reply:
            assert reply.status == 400
            assert (await reply.json())["error"]["code"] == "invalid_request"
            assert reply.headers["Access-Control-Allow-Origin"] == ALLOWED_ORIGIN
            assert reply.headers["Vary"] == "Origin"

        # 404 unknown session and unknown route
        async with http.get(
            url + "/v1/sessions/missing",
            headers=_auth(ALLOWED_ORIGIN),
        ) as reply:
            assert reply.status == 404
            assert (await reply.json())["error"]["code"] == "session_not_found"
            assert reply.headers["Access-Control-Allow-Origin"] == ALLOWED_ORIGIN
            assert reply.headers["Vary"] == "Origin"

        async with http.get(url + "/v1/unknown-path", headers=_auth(ALLOWED_ORIGIN)) as reply:
            assert reply.status == 404
            assert reply.headers["Access-Control-Allow-Origin"] == ALLOWED_ORIGIN
            assert reply.headers["Vary"] == "Origin"

        # 409 duplicate session
        async with http.post(
            url + "/v1/sessions",
            headers=_auth(ALLOWED_ORIGIN),
            json={"session_id": "cors-session", "model": MOCK_MODEL.name},
        ) as reply:
            assert reply.status == 409
            assert (await reply.json())["error"]["code"] == "session_exists"
            assert reply.headers["Access-Control-Allow-Origin"] == ALLOWED_ORIGIN
            assert reply.headers["Vary"] == "Origin"

        # 500 internal error
        async def boom(*args, **kwargs):
            raise RuntimeError("simulated failure")

        monkeypatch.setattr(runtime, "list_session_summaries", boom)
        async with http.get(
            url + "/v1/sessions",
            headers=_auth(ALLOWED_ORIGIN),
        ) as reply:
            assert reply.status == 500
            assert (await reply.json())["error"]["code"] == "internal_error"
            assert reply.headers["Access-Control-Allow-Origin"] == ALLOWED_ORIGIN
            assert reply.headers["Vary"] == "Origin"

        # Non-allowlisted origin receives 401 without CORS headers
        async with http.get(url + "/v1/models", headers=_auth(OTHER_ORIGIN)) as reply:
            assert reply.status == 401
            assert (await reply.json())["error"]["code"] == "unauthorized"
            assert "Access-Control-Allow-Origin" not in reply.headers


@spec(
    given="an allowlisted origin",
    when="upgrading WS",
    then="allowed passes and unlisted 401s",
)
async def test_allowlisted_websocket_upgrades_and_rejects_unlisted_origins(make_runtime, serve):
    runtime, _ = await make_runtime(MockModelProvider([]))
    url = await serve(runtime, allowed_origins=(ALLOWED_ORIGIN,))

    async with ClientSession() as http:
        async with http.post(
            url + "/v1/sessions",
            headers=_auth(ALLOWED_ORIGIN),
            json={"session_id": "ws-session", "model": MOCK_MODEL.name},
        ) as reply:
            assert reply.status == 201

        async with http.ws_connect(
            url + "/v1/sessions/ws-session/events",
            headers={"Origin": ALLOWED_ORIGIN},
        ) as ws:
            await ws.send_json({"type": "authenticate", "token": TOKEN})
            first = await ws.receive_json()
            assert first["type"] == "checkpoint"

        async with http.ws_connect(
            url + "/v1/events",
            headers={"Origin": ALLOWED_ORIGIN},
        ) as ws:
            await ws.send_json({"type": "authenticate", "token": TOKEN})
            first = await ws.receive_json()
            assert first == {"type": "ready"}

        for path in (
            "/v1/sessions/ws-session/events",
            "/v1/events",
        ):
            with pytest.raises(WSServerHandshakeError) as exc_info:
                async with http.ws_connect(url + path, headers={"Origin": OTHER_ORIGIN}):
                    pass
            assert exc_info.value.status == 401
