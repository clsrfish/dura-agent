"""Client-owned transport regressions; no Service or Harness implementation imports."""

import asyncio
import time

import pytest
from aiohttp import ClientSession, WSMsgType, WSServerHandshakeError, web
from aiohttp.test_utils import TestServer
from yarl import URL

from duraagent.clients.web import create_app
from duraagent.clients.web.host import MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES

TOKEN = "test-only-service-token-not-a-credential"

HEADERS = {"Authorization": f"Bearer {TOKEN}"}


async def test_proxy_forwards_only_exact_read_operations_and_encodes_identities():
    received = []

    async def upstream(request):
        received.append((request.method, request.raw_path, dict(request.headers)))
        return web.json_response({"runtimes": []})

    service = web.Application()
    service.router.add_route("*", "/{tail:.*}", upstream)
    async with (
        TestServer(service) as target,
        TestServer(create_app(str(target.make_url("/")))) as host,
        ClientSession() as http,
    ):
        for operation, query, expected in [
            ("runtimes", {}, "/v1/runtimes"),
            ("models", {"runtime": ".."}, "/v1/runtimes/%2E%2E/models"),
            (
                "sessions",
                {"runtime": "a/b?#%会话"},
                "/v1/runtimes/a%2Fb%3F%23%25%E4%BC%9A%E8%AF%9D/sessions",
            ),
            ("session", {"runtime": ".", "session": ".."}, "/v1/runtimes/%2E/sessions/%2E%2E"),
            (
                "history",
                {"runtime": "main", "session": "a%2Fb"},
                "/v1/runtimes/main/sessions/a%252Fb/history",
            ),
        ]:
            async with http.get(
                host.make_url(f"/api/{operation}"), params=query, headers=HEADERS
            ) as response:
                assert response.status == 200
            method, path, headers = received[-1]
            assert (method, path) == ("GET", expected)
            assert headers["Authorization"] == HEADERS["Authorization"]
            assert "Cookie" not in headers and "Origin" not in headers

        before = len(received)
        for method, path in [
            ("POST", "/api/sessions?runtime=main"),
            ("PUT", "/api/session?runtime=main&session=a"),
            ("DELETE", "/api/session?runtime=main&session=a"),
            ("HEAD", "/api/runtimes"),
            ("OPTIONS", "/api/runtimes"),
            ("GET", "/api/events"),
            ("GET", "/api/models"),
            ("GET", "/api/runtimes?url=http://elsewhere"),
            ("GET", "/api/sessions?runtime=a&runtime=b"),
            ("GET", "/api/session?runtime=a"),
            ("GET", "/api/history?runtime=a&session=x&token=secret"),
            ("GET", "/v1/runtimes"),
            ("GET", "/assets/host.py"),
            ("GET", "/assets/../host.py"),
        ]:
            async with http.request(method, host.make_url(path), headers=HEADERS) as response:
                assert response.status in {400, 404, 405}
        assert len(received) == before

        async with http.get(
            host.make_url("/api/runtimes"), headers=HEADERS, data="body"
        ) as response:
            assert response.status == 400
        assert len(received) == before


async def test_exact_write_mappings_validate_bodies_before_forwarding():
    received = []

    async def upstream(request):
        received.append((request.method, request.raw_path, await request.json()))
        return web.json_response({"accepted": True}, status=201)

    service = web.Application()
    service.router.add_route("*", "/{tail:.*}", upstream)
    async with (
        TestServer(service) as target,
        TestServer(create_app(str(target.make_url("/")))) as host,
        ClientSession() as http,
    ):
        for operation, query, payload, expected in [
            (
                "create",
                {"runtime": ".."},
                {"session_id": "a/b%研究", "model": "exact-advertised-name", "system_prompt": ""},
                "/v1/runtimes/%2E%2E/sessions",
            ),
            (
                "send",
                {"runtime": "a/研究", "session": ".."},
                {"content": "hello", "input_id": "stable-id"},
                "/v1/runtimes/a%2F%E7%A0%94%E7%A9%B6/sessions/%2E%2E/messages",
            ),
            (
                "resume",
                {"runtime": "main", "session": "a%2Fb"},
                {"input_id": "same-on-retry"},
                "/v1/runtimes/main/sessions/a%252Fb/continuations",
            ),
            (
                "answer",
                {"runtime": "..", "session": "a/b", "call": "c/%研究?#"},
                {"outcome": "succeeded", "result": {"answer": {"value": [True, None, "true"]}}},
                "/v1/runtimes/%2E%2E/sessions/a%2Fb/calls/c%2F%25%E7%A0%94%E7%A9%B6%3F%23/receipts",
            ),
            (
                "answer",
                {"runtime": "main", "session": "saved", "call": ".."},
                {"outcome": "failed", "result": "not answered"},
                "/v1/runtimes/main/sessions/saved/calls/%2E%2E/receipts",
            ),
        ]:
            async with http.post(
                host.make_url(f"/api/{operation}"), params=query, json=payload, headers=HEADERS
            ) as response:
                assert response.status == 201
            assert received[-1] == ("POST", expected, payload)

        before = len(received)
        for operation, body in [
            ("create", "{}"),
            ("create", '{"session_id":"x","model":"m","url":"http://elsewhere"}'),
            ("send", '{"content":"a","content":"b"}'),
            ("send", '{"content":null}'),
            ("send", '{"content":true}'),
            ("send", '{"content":"a","input_id":1}'),
            ("send", '{"content":"a","input_id":NaN}'),
            ("resume", '{"event":{}}'),
            ("resume", "[]"),
            ("resume", "{"),
            ("answer", '{"outcome":"unknown","result":{}}'),
            ("answer", '{"outcome":[],"result":{}}'),
            ("answer", '{"outcome":"succeeded","result":{},"input_id":"invented"}'),
            ("answer", '{"outcome":"succeeded"}'),
            ("answer", '{"outcome":"succeeded","result":{"answer":true,"answer":false}}'),
            ("answer", '{"outcome":"succeeded","result":{"answer":NaN}}'),
            ("answer", '{"outcome":"succeeded","result":{"answer":1e999}}'),
        ]:
            query = {"runtime": "main"}
            if operation != "create":
                query["session"] = "saved"
            if operation == "answer":
                query["call"] = "inquiry"
            async with http.post(
                host.make_url(f"/api/{operation}"),
                params=query,
                data=body,
                headers={**HEADERS, "Content-Type": "application/json"},
            ) as response:
                assert response.status == 400
        async with http.post(
            host.make_url("/api/send?runtime=main&session=saved"),
            data='{"content":"x"}',
            headers=HEADERS,
        ) as response:
            assert response.status == 415
        async with http.post(
            host.make_url("/api/send?runtime=main&session=saved"),
            data='{"content":"' + "x" * MAX_REQUEST_BYTES + '"}',
            headers={**HEADERS, "Content-Type": "application/json"},
        ) as response:
            assert response.status == 413
        answer_url = host.make_url("/api/answer?runtime=main&session=saved&call=inquiry")
        for data, headers, expected in [
            ('{"outcome":"succeeded","result":null}', HEADERS, 415),
            (
                '{"outcome":"succeeded","result":"' + "x" * MAX_REQUEST_BYTES + '"}',
                {**HEADERS, "Content-Type": "application/json"},
                413,
            ),
        ]:
            async with http.post(answer_url, data=data, headers=headers) as response:
                assert response.status == expected
        for method, path in [
            ("GET", "/api/create?runtime=main"),
            ("GET", "/api/send?runtime=main&session=saved"),
            ("POST", "/api/models?runtime=main"),
            ("POST", "/api/sessions?runtime=main"),
            ("POST", "/api/resume?runtime=main&session=a&session=b"),
            ("POST", "/api/create?runtime=main&session=a"),
            ("POST", "/api/send/extra?runtime=main&session=a"),
            ("POST", "/api/events?runtime=main&session=a"),
            ("POST", "/api/submit_tool_result?runtime=main&session=a"),
            ("GET", "/api/answer?runtime=main&session=a&call=b"),
            ("PUT", "/api/answer?runtime=main&session=a&call=b"),
            ("POST", "/api/answer?runtime=main&session=a"),
            ("POST", "/api/answer?runtime=main&session=a&call=b&call=c"),
            ("POST", "/api/answer?runtime=main&session=a&call=b&input_id=c"),
        ]:
            async with http.request(
                method, host.make_url(path), headers=HEADERS, json={}
            ) as response:
                assert response.status in {400, 404, 405}
        assert len(received) == before


async def test_creation_proxy_preserves_exact_json_request_bytes_on_retries():
    received = []
    body = (
        b'{\n "session_id": "numeric", "model": "chosen", '
        b'"extension_config": {"numeric": {"value": 1.0, '
        b'"values": [1e0, -0.0, 1.2300e+00], "text": "\\u0031.0"}}\n}'
    )

    async def upstream(request):
        assert request.content_type == "application/json"
        received.append(await request.read())
        return web.json_response({"accepted": True}, status=201)

    service = web.Application()
    service.router.add_post("/v1/runtimes/main/sessions", upstream)
    async with (
        TestServer(service) as target,
        TestServer(create_app(str(target.make_url("/")))) as host,
        ClientSession() as http,
    ):
        for _ in range(2):
            async with http.post(
                host.make_url("/api/create?runtime=main"),
                data=body,
                headers={**HEADERS, "Content-Type": "application/json"},
            ) as response:
                assert response.status == 201
    assert received == [body, body]


@pytest.mark.parametrize("operation", ["send", "answer"])
async def test_writes_preserve_request_authority_and_reject_cross_origin_and_redirects(operation):
    received, leaked = [], []

    async def sink(request):
        leaked.append(request.headers)
        return web.json_response({})

    destination = web.Application()
    destination.router.add_route("*", "/", sink)
    async with TestServer(destination) as external:

        async def upstream(request):
            received.append(dict(request.headers))
            payload = await request.json()
            if payload.get("content", payload.get("result")) == "redirect":
                raise web.HTTPTemporaryRedirect(str(external.make_url("/")))
            response = web.json_response({})
            response.set_cookie("upstream", "private")
            return response

        service = web.Application()
        service.router.add_post("/{tail:.*}", upstream)
        async with (
            TestServer(service) as target,
            TestServer(create_app(str(target.make_url("/")))) as host,
            ClientSession() as http,
        ):
            url = host.make_url(
                f"/api/{operation}?runtime=main&session=saved"
                + ("&call=inquiry" if operation == "answer" else "")
            )

            def body(value):
                return (
                    {"outcome": "succeeded", "result": value}
                    if operation == "answer"
                    else {"content": value}
                )

            for content, expected in [("first", 200), ("second", 200), ("redirect", 502)]:
                async with http.post(
                    url,
                    json=body(content),
                    headers={**HEADERS, "Cookie": "browser=private"},
                ) as response:
                    assert response.status == expected
                    assert not response.cookies
            assert leaked == []
            assert all(item["Authorization"] == HEADERS["Authorization"] for item in received)
            assert all("Cookie" not in item and "Origin" not in item for item in received)
            for headers in [
                {},
                {**HEADERS, "Origin": "http://untrusted.example"},
                {**HEADERS, "Sec-Fetch-Site": "cross-site"},
                {**HEADERS, "Host": "untrusted.example"},
            ]:
                async with http.post(url, json=body("blocked"), headers=headers) as response:
                    assert response.status in {401, 403}
            assert len(received) == 3


async def test_proxy_never_reuses_browser_authentication_cookies_or_follows_redirects():
    received = []
    redirected = []

    async def destination(request):
        redirected.append(dict(request.headers))
        return web.json_response({})

    sink = web.Application()
    sink.router.add_get("/", destination)
    async with TestServer(sink) as sink_server:

        async def upstream(request):
            received.append(dict(request.headers))
            if request.headers["Authorization"] == "Bearer redirect":
                raise web.HTTPFound(str(sink_server.make_url("/")))
            response = web.json_response({"runtimes": []})
            response.set_cookie("upstream", "private")
            return response

        service = web.Application()
        service.router.add_get("/v1/runtimes", upstream)
        async with (
            TestServer(service) as target,
            TestServer(create_app(str(target.make_url("/")))) as host,
            ClientSession() as http,
        ):

            async def get(token):
                async with http.get(
                    host.make_url("/api/runtimes"),
                    headers={"Authorization": f"Bearer {token}", "Cookie": "browser=private"},
                ) as response:
                    assert not response.cookies
                    return response.status

            assert await asyncio.gather(get("first"), get("second")) == [200, 200]
            assert {item["Authorization"] for item in received} == {"Bearer first", "Bearer second"}
            assert all("Cookie" not in item for item in received)
            assert await get("redirect") == 502
            assert redirected == []
            count = len(received)
            for headers in [
                {},
                {**HEADERS, "Origin": "http://untrusted.example"},
                {**HEADERS, "Sec-Fetch-Site": "cross-site"},
                {**HEADERS, "Host": "untrusted.example"},
            ]:
                async with http.get(host.make_url("/api/runtimes"), headers=headers) as response:
                    assert response.status in {401, 403}
            assert len(received) == count


@pytest.mark.parametrize("kind", ["unauthorized", "failure", "html", "oversize", "unavailable"])
async def test_proxy_reports_upstream_errors_without_success_fallback(kind):
    async def upstream(request):
        if kind == "html":
            return web.Response(text="<html>not JSON</html>", content_type="text/html")
        if kind == "oversize":
            return web.Response(
                body=b" " * (MAX_RESPONSE_BYTES + 1), content_type="application/json"
            )
        status = 401 if kind == "unauthorized" else 500
        return web.json_response(
            {"error": {"code": kind, "message": "Service rejected"}}, status=status
        )

    service = web.Application()
    service.router.add_get("/v1/runtimes", upstream)
    async with TestServer(service) as target:
        address = str(target.make_url("/"))
        if kind == "unavailable":
            await target.close()
        async with (
            TestServer(create_app(address)) as host,
            ClientSession() as http,
            http.get(host.make_url("/api/runtimes"), headers=HEADERS) as response,
        ):
            expected = 401 if kind == "unauthorized" else 500 if kind == "failure" else 502
            assert response.status == expected
            assert "error" in await response.json()
            assert response.headers["Cache-Control"] == "no-store"
            assert "Access-Control-Allow-Origin" not in response.headers


async def test_static_assets_have_no_credentials_and_cannot_escape_packaged_directory():
    async with TestServer(create_app()) as host, ClientSession() as http:
        for path in ["/", "/assets/app.js", "/assets/style.css"]:
            async with http.get(host.make_url(path)) as response:
                assert response.status == 200
                assert TOKEN not in await response.text()
                assert response.headers["Cache-Control"] == "no-store"
                assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
        for path in ["/assets/%2e%2e%2fhost.py", "/?token=secret"]:
            url = URL(str(host.make_url("/")).rstrip("/") + path, encoded=True)
            async with http.get(url) as response:
                assert response.status == 404


@pytest.mark.parametrize("method", ["GET", "POST"])
async def test_response_at_limit_is_not_truncated_and_timeout_is_explicit(method):
    release = asyncio.Event()

    async def upstream(request):
        if request.headers["Authorization"] == "Bearer slow":
            await release.wait()
        return web.Response(
            body=b'["' + b"a" * (MAX_RESPONSE_BYTES - 4) + b'"]',
            content_type="application/json",
        )

    service = web.Application()
    service.router.add_route("*", "/{tail:.*}", upstream)
    async with (
        TestServer(service) as target,
        TestServer(create_app(str(target.make_url("/")))) as host,
        ClientSession() as http,
    ):
        path = "/api/runtimes" if method == "GET" else "/api/resume?runtime=main&session=saved"
        body = None if method == "GET" else {"input_id": "stable-resume"}
        async with http.request(
            method, host.make_url(path), headers=HEADERS, json=body
        ) as response:
            assert response.status == 200
            assert len(await response.read()) == MAX_RESPONSE_BYTES
        started = time.monotonic()
        try:
            async with http.request(
                method, host.make_url(path), headers={"Authorization": "Bearer slow"}, json=body
            ) as response:
                assert response.status == 502
                assert (await response.json())["error"]["code"] == "unavailable"
                # aiohttp rounds long deadlines up to the next whole second.
                assert 15 <= time.monotonic() - started < 20
        finally:
            release.set()


async def test_stream_encodes_identity_keeps_auth_in_first_frame_and_releases_upstream():
    received, closed = [], asyncio.Event()

    async def upstream(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        received.append((request.raw_path, dict(request.headers), await ws.receive_json()))
        await ws.send_json({"type": "checkpoint", "cursor": -1})
        try:
            async for message in ws:
                pytest.fail(f"Unexpected forwarded browser message: {message}")
        finally:
            closed.set()
        return ws

    service = web.Application()
    service.router.add_get("/{tail:.*}", upstream)
    async with (
        TestServer(service) as target,
        TestServer(create_app(str(target.make_url("/")))) as host,
        ClientSession() as http,
    ):
        async with http.ws_connect(
            host.make_url("/api/events"),
            params={"runtime": "a/研究%", "session": ".."},
            headers={"Cookie": "browser=private"},
        ) as ws:
            await ws.send_json({"type": "authenticate", "token": TOKEN})
            assert await ws.receive_json() == {"type": "checkpoint", "cursor": -1}
            path, headers, frame = received[0]
            assert path == "/v1/runtimes/a%2F%E7%A0%94%E7%A9%B6%25/sessions/%2E%2E/events"
            assert (
                not {"Authorization", "Cookie", "Origin", "Sec-WebSocket-Protocol"} & headers.keys()
            )
            assert frame == {"type": "authenticate", "token": TOKEN}
        await asyncio.wait_for(closed.wait(), 2)


@pytest.mark.parametrize("kind", ["missing", "extra", "duplicate", "binary", "oversize", "timeout"])
async def test_stream_requires_exact_bounded_authentication(kind, monkeypatch):
    from duraagent.clients.web import host as implementation

    monkeypatch.setattr(implementation, "STREAM_DEADLINE", 0.1)
    called = []

    async def upstream(request):
        called.append(request)
        return web.Response()

    service = web.Application()
    service.router.add_get("/{tail:.*}", upstream)
    async with (
        TestServer(service) as target,
        TestServer(create_app(str(target.make_url("/")))) as host,
        ClientSession() as http,
        http.ws_connect(host.make_url("/api/events?runtime=main&session=saved")) as ws,
    ):
        if kind == "binary":
            await ws.send_bytes(b"{}")
        elif kind == "oversize":
            await ws.send_str("x" * 65537)
        elif kind != "timeout":
            await ws.send_str(
                {
                    "missing": "{}",
                    "extra": '{"type":"authenticate","token":"x","url":"http://elsewhere"}',
                    "duplicate": '{"type":"authenticate","token":"x","token":"y"}',
                }[kind]
            )
        message = await ws.receive(timeout=2)
        if message.type == WSMsgType.TEXT:
            assert message.json()["error"]["code"] == "unauthorized"
        else:
            assert kind == "oversize" and message.type == WSMsgType.CLOSE
        assert called == []


async def test_stream_rejects_method_query_origin_host_and_subprotocol_before_upstream():
    async with TestServer(create_app()) as host, ClientSession() as http:
        async with http.get(host.make_url("/api/events?runtime=a&session=b")) as response:
            assert response.status == 400
            assert (await response.json())["error"]["code"] == "invalid_request"
        for path, headers in [
            ("/api/events?runtime=a&session=b&token=x", {}),
            ("/api/events?runtime=a&runtime=b&session=c", {}),
            ("/api/events?runtime=a", {}),
            ("/api/events?runtime=a&session=b", {"Origin": "http://untrusted.example"}),
            ("/api/events?runtime=a&session=b", {"Host": "untrusted.example"}),
            ("/api/events?runtime=a&session=b", {"Sec-Fetch-Site": "cross-site"}),
            ("/api/events?runtime=a&session=b", {"Sec-WebSocket-Protocol": "token"}),
        ]:
            with pytest.raises(WSServerHandshakeError) as error:
                await http.ws_connect(host.make_url(path), headers=headers)
            assert error.value.status in {400, 403}
        for method in ["POST", "PUT", "DELETE", "HEAD", "OPTIONS"]:
            async with http.request(
                method, host.make_url("/api/events?runtime=a&session=b")
            ) as response:
                assert response.status == 405


@pytest.mark.parametrize("kind", ["redirect", "binary", "oversize", "extra-message", "closed"])
async def test_stream_redirect_frames_extra_messages_and_closure_are_explicit(kind):
    leaked, received = [], []
    closed = asyncio.Event()

    async def sink(request):
        leaked.append(request)
        return web.Response()

    destination = web.Application()
    destination.router.add_get("/", sink)
    async with TestServer(destination) as external:

        async def upstream(request):
            if kind == "redirect":
                raise web.HTTPFound(str(external.make_url("/")))
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            try:
                await ws.receive_json()
                if kind == "binary":
                    await ws.send_bytes(b"not-json")
                elif kind == "oversize":
                    await ws.send_str("x" * (1024 * 1024 + 1))
                elif kind == "closed":
                    await ws.close()
                else:
                    await ws.send_json({"type": "checkpoint", "cursor": -1})
                async for message in ws:
                    received.append(message)
            finally:
                closed.set()
            return ws

        service = web.Application()
        service.router.add_get("/{tail:.*}", upstream)
        async with (
            TestServer(service) as target,
            TestServer(create_app(str(target.make_url("/")))) as host,
            ClientSession() as http,
            http.ws_connect(host.make_url("/api/events?runtime=a&session=b")) as ws,
        ):
            await ws.send_json({"type": "authenticate", "token": TOKEN})
            if kind == "extra-message":
                assert (await ws.receive_json())["type"] == "checkpoint"
                await ws.send_json({"type": "event", "event": {"content": "never forwarded"}})
            message = await ws.receive_json(timeout=3)
            assert message["type"] == "error"
            assert message["error"]["code"] == (
                "invalid_request"
                if kind == "extra-message"
                else "unavailable"
                if kind == "closed"
                else "invalid_response"
            )
            assert leaked == received == []
            if kind != "redirect":
                await asyncio.wait_for(closed.wait(), 3)


async def test_stream_capacity_does_not_starve_http_and_shutdown_closes_sockets(monkeypatch):
    from duraagent.clients.web import host as implementation

    monkeypatch.setattr(implementation, "MAX_STREAMS", 2)
    closed = []

    async def upstream(request):
        if not request.path.endswith("/events"):
            return web.json_response({"runtimes": []})
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive_json()
        await ws.send_json({"type": "checkpoint", "cursor": -1})
        try:
            async for _ in ws:
                pass
        finally:
            closed.append(True)
        return ws

    service = web.Application()
    service.router.add_get("/{tail:.*}", upstream)
    async with (
        TestServer(service) as target,
        TestServer(create_app(str(target.make_url("/")))) as host,
        ClientSession() as http,
    ):
        sockets = []
        for _ in range(2):
            ws = await http.ws_connect(host.make_url("/api/events?runtime=a&session=b"))
            sockets.append(ws)
            await ws.send_json({"type": "authenticate", "token": TOKEN})
            assert (await ws.receive_json())["type"] == "checkpoint"
        with pytest.raises(WSServerHandshakeError) as error:
            await http.ws_connect(host.make_url("/api/events?runtime=a&session=b"))
        assert error.value.status == 503
        async with http.get(host.make_url("/api/runtimes"), headers=HEADERS) as response:
            assert response.status == 200
        await asyncio.wait_for(host.close(), 5)
        assert len(closed) == 2
        for ws in sockets:
            assert (await ws.receive(timeout=2)).type == WSMsgType.CLOSE


async def test_stream_survives_http_deadline_and_auth_is_not_shared():
    credentials = []
    release = asyncio.Event()

    async def upstream(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        credentials.append(await ws.receive_json())
        await ws.send_json({"type": "checkpoint", "cursor": -1})
        await release.wait()
        await ws.send_json({"type": "event", "item": {"test": "after HTTP deadline"}})
        async for _ in ws:
            pass
        return ws

    service = web.Application()
    service.router.add_get("/{tail:.*}", upstream)
    async with (
        TestServer(service) as target,
        TestServer(create_app(str(target.make_url("/")))) as host,
        ClientSession() as http,
        http.ws_connect(host.make_url("/api/events?runtime=a&session=b")) as first,
        http.ws_connect(host.make_url("/api/events?runtime=a&session=b")) as second,
    ):
        for ws, token in [(first, "first-test-token"), (second, "second-test-token")]:
            await ws.send_json({"type": "authenticate", "token": token})
            assert (await ws.receive_json())["type"] == "checkpoint"
        try:
            await asyncio.sleep(16.1)
        finally:
            release.set()
        for ws in [first, second]:
            assert (await ws.receive_json(timeout=2))["item"]["test"] == "after HTTP deadline"
        assert credentials == [
            {"type": "authenticate", "token": "first-test-token"},
            {"type": "authenticate", "token": "second-test-token"},
        ]


async def test_browser_close_cancels_pending_upstream_handshake(monkeypatch):
    from duraagent.clients.web import host as implementation

    monkeypatch.setattr(implementation, "MAX_STREAMS", 1)
    entered, closed = asyncio.Event(), asyncio.Event()

    async def upstream(request):
        entered.set()
        try:
            await asyncio.Future()
        finally:
            closed.set()

    service = web.Application()
    service.router.add_get("/{tail:.*}", upstream)
    async with (
        TestServer(service, handler_cancellation=True) as target,
        TestServer(create_app(str(target.make_url("/")))) as host,
        ClientSession() as http,
    ):
        ws = await http.ws_connect(host.make_url("/api/events?runtime=a&session=b"))
        await ws.send_json({"type": "authenticate", "token": TOKEN})
        await asyncio.wait_for(entered.wait(), 2)
        await ws.close()
        await asyncio.wait_for(closed.wait(), 2)
        # Capacity is returned, not retained by an orphaned handshake.
        async with http.ws_connect(host.make_url("/api/events?runtime=a&session=b")):
            pass


async def test_runtime_events_proxy_encodes_identity_forwards_frames_and_rejects_bad_queries():
    received, closed = [], asyncio.Event()
    observation = {
        "type": "observation",
        "item": {
            "kind": "session_created",
            "session_id": "s1",
            "summary": {
                "session_id": "s1",
                "model": "mock/vendor/model",
                "metadata": {},
                "execution_state": "idle",
                "waiting_call_count": 0,
                "pending_input_count": 0,
                "last_wake_source": None,
                "needs_attention": False,
                "created_at": "2026-01-01T00:00:00+00:00",
                "updated_at": "2026-01-01T00:00:00+00:00",
            },
            "timestamp": "2026-01-01T00:00:00+00:00",
        },
    }

    async def upstream(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        received.append((request.raw_path, dict(request.headers), await ws.receive_json()))
        await ws.send_json({"type": "ready"})
        await ws.send_json(observation)
        try:
            async for message in ws:
                pytest.fail(f"Unexpected forwarded browser message: {message}")
        finally:
            closed.set()
        return ws

    service = web.Application()
    service.router.add_get("/{tail:.*}", upstream)
    async with (
        TestServer(service) as target,
        TestServer(create_app(str(target.make_url("/")))) as host,
        ClientSession() as http,
    ):
        async with http.ws_connect(
            host.make_url("/api/runtime-events"),
            params={"runtime": "a/研究%"},
            headers={"Cookie": "browser=private"},
        ) as ws:
            await ws.send_json({"type": "authenticate", "token": TOKEN})
            assert await ws.receive_json(timeout=2) == {"type": "ready"}
            assert await ws.receive_json(timeout=2) == observation
            path, headers, frame = received[0]
            assert path == "/v1/runtimes/a%2F%E7%A0%94%E7%A9%B6%25/events"
            assert (
                not {"Authorization", "Cookie", "Origin", "Sec-WebSocket-Protocol"} & headers.keys()
            )
            assert frame == {"type": "authenticate", "token": TOKEN}
        await asyncio.wait_for(closed.wait(), 2)

        for path in [
            "/api/runtime-events",
            "/api/runtime-events?runtime=main&session=s1",
            "/api/runtime-events?runtime=a&runtime=b",
        ]:
            with pytest.raises(WSServerHandshakeError) as error:
                await http.ws_connect(host.make_url(path))
            assert error.value.status == 400
        async with http.post(host.make_url("/api/runtime-events?runtime=main")) as response:
            assert response.status == 405


async def test_external_event_proxy_validates_and_forwards_to_service():
    received = []

    async def upstream(request):
        received.append((request.raw_path, await request.json()))
        return web.json_response({"session_id": "s1", "event_id": "ext-1", "created": True})

    service = web.Application()
    service.router.add_post("/v1/runtimes/main/sessions/s1/events/external", upstream)
    async with (
        TestServer(service) as target,
        TestServer(create_app(str(target.make_url("/")))) as host,
        ClientSession() as http,
    ):
        url = host.make_url("/api/external-event?runtime=main&session=s1")
        payload = {
            "source": "webhook",
            "name": "pr.opened",
            "value": {"pr": 43},
            "event_id": "ext-1",
        }
        async with http.post(url, json=payload, headers=HEADERS) as response:
            assert response.status == 200
            assert await response.json() == {
                "session_id": "s1",
                "event_id": "ext-1",
                "created": True,
            }
        assert received == [("/v1/runtimes/main/sessions/s1/events/external", payload)]

        for bad_body in (
            {"source": "webhook", "name": "missing_value"},
            {"source": 123, "name": "bad_source", "value": None},
            {"source": "webhook", "name": "extra", "value": 1, "unknown": True},
        ):
            async with http.post(url, json=bad_body, headers=HEADERS) as response:
                assert response.status == 400
                assert (await response.json())["error"]["code"] == "invalid_request"


async def test_metadata_proxy_validates_and_forwards_to_service():
    received = []

    async def upstream(request):
        received.append((request.method, request.raw_path, await request.json()))
        return web.json_response({"session_id": "s1", "metadata": {"title": "Renamed"}})

    service = web.Application()
    service.router.add_patch("/v1/runtimes/main/sessions/s1/metadata", upstream)
    async with (
        TestServer(service) as target,
        TestServer(create_app(str(target.make_url("/")))) as host,
        ClientSession() as http,
    ):
        url = host.make_url("/api/metadata?runtime=main&session=s1")
        payload = {"metadata": {"title": "Renamed"}}
        async with http.patch(url, json=payload, headers=HEADERS) as response:
            assert response.status == 200
            assert await response.json() == {"session_id": "s1", "metadata": {"title": "Renamed"}}
        assert received == [("PATCH", "/v1/runtimes/main/sessions/s1/metadata", payload)]

        for bad_body in ({}, {"metadata": "not-an-object"}, {"metadata": {}, "extra": 1}):
            async with http.patch(url, json=bad_body, headers=HEADERS) as response:
                assert response.status == 400
                assert (await response.json())["error"]["code"] == "invalid_request"
