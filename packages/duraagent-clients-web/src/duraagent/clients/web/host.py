"""Loopback assets and an explicitly mapped, fixed-upstream browser transport."""

import argparse
import asyncio
import json
import logging
from importlib.resources import files
from urllib.parse import quote

from aiohttp import (
    ClientError,
    ClientSession,
    ClientTimeout,
    DummyCookieJar,
    TCPConnector,
    TraceConfig,
    WSMsgType,
    WSServerHandshakeError,
    web,
)
from yarl import URL

logger = logging.getLogger(__name__)

MAX_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_REQUEST_BYTES = 1024 * 1024
MAX_STREAMS = 8
MAX_FRAME_BYTES = 1024 * 1024
STREAM_DEADLINE = 5
_HTTP = web.AppKey("http", ClientSession)
_STREAM_HTTP = web.AppKey("stream_http", ClientSession)
_CONTENT_TYPES = {
    ".js": "text/javascript",
    ".css": "text/css",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".json": "application/json",
}
_OPERATIONS = {
    "runtimes": ("GET", ()),
    "models": ("GET", ("runtime",)),
    "sessions": ("GET", ("runtime",)),
    "session": ("GET", ("runtime", "session")),
    "history": ("GET", ("runtime", "session")),
    "create": ("POST", ("runtime",)),
    "metadata": ("PATCH", ("runtime", "session")),
    "send": ("POST", ("runtime", "session")),
    "resume": ("POST", ("runtime", "session")),
    "external-event": ("POST", ("runtime", "session")),
    "answer": ("POST", ("runtime", "session", "call")),
}


class _RedirectRejected(ClientError):
    pass


def _unique_pairs(items):
    value = {}
    for key, item in items:
        if key in value:
            raise ValueError("Duplicate JSON key")
        value[key] = item
    return value


def _validate_write_body(body: str, operation: str) -> None:
    value = json.loads(body, object_pairs_hook=_unique_pairs)
    # Reject non-finite numbers at any depth, including overflowing JSON exponents.
    json.dumps(value, allow_nan=False)
    if operation == "answer":
        if (
            not isinstance(value, dict)
            or set(value) != {"outcome", "result"}
            or value["outcome"] not in ("succeeded", "failed")
        ):
            raise ValueError("Invalid receipt body")
        return
    required, optional = {
        "create": (
            {"session_id", "model"},
            {
                "system_prompt",
                "reasoning_effort",
                "context_window_tokens",
                "max_operations_per_run",
                "tools",
                "extension_config",
                "metadata",
            },
        ),
        "metadata": ({"metadata"}, {"event_id"}),
        "send": ({"content"}, {"input_id"}),
        "resume": (set(), {"input_id"}),
        "external-event": (
            {"source", "name", "value"},
            {"event_id", "causation_id", "correlation_id"},
        ),
    }[operation]
    if not isinstance(value, dict) or not required <= value.keys() <= required | optional:
        raise ValueError("Invalid request body")
    for key, item in value.items():
        if key == "value":
            valid = True
        elif key == "metadata":
            valid = isinstance(item, dict)
        elif key == "extension_config":
            valid = isinstance(item, dict) and all(
                isinstance(config, dict) for config in item.values()
            )
        elif key == "tools":
            valid = item is None or (
                isinstance(item, list) and all(isinstance(name, str) for name in item)
            )
        elif key in {"context_window_tokens", "max_operations_per_run"}:
            valid = (type(item) is int and item > 0) or (
                key == "context_window_tokens" and item is None
            )
        elif key in {"input_id", "reasoning_effort", "event_id", "causation_id", "correlation_id"}:
            valid = item is None or isinstance(item, str)
        else:
            valid = isinstance(item, str)
        if not valid:
            raise ValueError("Invalid request body")


def _error(status: int, code: str, message: str) -> web.Response:
    return web.json_response({"error": {"code": code, "message": message}}, status=status)


def _upstream(value: str) -> URL:
    url = URL(value)
    if (
        url.scheme not in {"http", "https"}
        or not url.host
        or url.user is not None
        or url.query_string
        or url.fragment
        or url.path != "/"
    ):
        raise ValueError("--service-url must be an HTTP(S) origin without credentials or a path")
    # Force invalid port validation before the server starts.
    _ = url.port
    return url


def _component(value: str) -> str:
    # Preserve dot-only identities too; aiohttp receives the encoded path unchanged.
    return quote(value, safe="").replace(".", "%2E")


def create_app(service_url: str = "http://127.0.0.1:8765") -> web.Application:
    """Create a local client host, without owning Service execution or credentials."""
    upstream = _upstream(service_url)
    sockets: set[web.WebSocketResponse] = set()

    @web.middleware
    async def boundary(request: web.Request, handler):
        authority = URL(f"http://{request.host}")
        if authority.host not in {"127.0.0.1", "localhost", "::1"}:
            response = _error(403, "forbidden", "Use the loopback Web address")
        elif request.headers.get(
            "Origin", f"http://{request.host}"
        ) != f"http://{request.host}" or request.headers.get("Sec-Fetch-Site") not in {
            None,
            "none",
            "same-origin",
        }:
            response = _error(403, "forbidden", "Cross-origin access is disabled")
        else:
            try:
                response = await handler(request)
            except web.HTTPException as error:
                response = _error(error.status, "invalid_request", error.reason)
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "Content-Security-Policy": (
                    "default-src 'none'; script-src 'self'; style-src 'self'; "
                    "connect-src 'self'; base-uri 'none'; "
                    "frame-ancestors 'none'; form-action 'none'"
                ),
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
            }
        )
        return response

    async def assets(request: web.Request) -> web.Response:
        if request.query:
            raise web.HTTPNotFound()
        name = request.match_info.get("asset", "")
        static_root = files("duraagent.clients.web").joinpath("static")
        if name == "":
            content = static_root.joinpath("index.html").read_bytes()
            return web.Response(body=content, content_type="text/html")
        if "/" in name or "\\" in name or name in {".", ".."}:
            raise web.HTTPNotFound()
        suffix = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
        content_type = _CONTENT_TYPES.get(suffix)
        if content_type is None:
            raise web.HTTPNotFound()
        assets_dir = static_root.joinpath("assets")
        target = assets_dir.joinpath(name)
        if not target.is_file():
            raise web.HTTPNotFound()
        return web.Response(body=target.read_bytes(), content_type=content_type)

    async def proxy(request: web.Request) -> web.Response:
        operation = request.match_info["operation"]
        if operation not in _OPERATIONS:
            raise web.HTTPNotFound()
        method, keys = _OPERATIONS[operation]
        if request.method != method:
            raise web.HTTPMethodNotAllowed(request.method, [method])
        if set(request.query) != set(keys) or len(request.query) != len(keys):
            return _error(400, "invalid_request", "Expected only the resource identity parameters")
        if method == "GET" and request.can_read_body:
            return _error(400, "invalid_request", "Read requests must not have a body")
        authorization = request.headers.get("Authorization", "")
        if not authorization.startswith("Bearer ") or not authorization[7:].strip():
            return _error(401, "unauthorized", "Enter a Service token to connect")
        body = None
        if method in {"POST", "PATCH"}:
            if request.content_type != "application/json":
                return _error(415, "invalid_request", "Expected application/json")
            if request.headers.get("Content-Encoding", "identity") != "identity":
                return _error(415, "invalid_request", "Compressed requests are not supported")
            try:
                body = await request.read()
                _validate_write_body(body.decode("utf-8"), operation)
            except (ValueError, LookupError, RecursionError):
                return _error(400, "invalid_request", "Invalid request body")
        path = "/v1/runtimes"
        if operation != "runtimes":
            path += f"/{_component(request.query['runtime'])}"
            path += "/models" if operation == "models" else "/sessions"
        if "session" in keys:
            path += f"/{_component(request.query['session'])}"
        if "call" in keys:
            path += f"/calls/{_component(request.query['call'])}/receipts"
        path += {
            "history": "/history",
            "metadata": "/metadata",
            "send": "/messages",
            "resume": "/continuations",
            "external-event": "/events/external",
        }.get(operation, "")
        target = URL(str(upstream.origin()) + path, encoded=True)
        try:
            async with request.app[_HTTP].request(
                method,
                target,
                data=body,
                headers={
                    "Authorization": authorization,
                    "Accept": "application/json",
                    **({"Content-Type": "application/json"} if body is not None else {}),
                },
                allow_redirects=False,
            ) as response:
                if 300 <= response.status < 400:
                    return _error(502, "invalid_response", "Service redirects are not allowed")
                if response.content_type != "application/json":
                    return _error(502, "invalid_response", "Service did not return JSON")
                body = bytearray()
                async for chunk in response.content.iter_chunked(65536):
                    body.extend(chunk)
                    if len(body) > MAX_RESPONSE_BYTES:
                        return _error(
                            502, "invalid_response", "Service response exceeds the 16 MiB limit"
                        )
                return web.Response(
                    body=bytes(body), status=response.status, content_type="application/json"
                )
        except (ClientError, TimeoutError):
            return _error(502, "unavailable", "Service is unavailable or the request timed out")

    async def _relay_ws(request: web.Request, path: str) -> web.WebSocketResponse | web.Response:
        if request.can_read_body or request.headers.get("Sec-WebSocket-Protocol"):
            return _error(400, "invalid_request", "No body or subprotocol is allowed")
        if len(sockets) >= MAX_STREAMS:
            return _error(503, "unavailable", "Web subscription capacity reached")
        ws = web.WebSocketResponse(heartbeat=30, max_msg_size=65536, timeout=1, compress=False)
        # Reserve capacity before prepare yields to another connection.
        sockets.add(ws)
        tasks: list[asyncio.Task] = []

        async def fail(code: str, message: str):
            if not ws.closed:
                await asyncio.wait_for(
                    ws.send_json({"type": "error", "error": {"code": code, "message": message}}),
                    STREAM_DEADLINE,
                )
                await ws.close(code=1008 if code != "unavailable" else 1011)

        async def watch_browser():
            message = await ws.receive()
            if message.type not in {WSMsgType.CLOSE, WSMsgType.CLOSED}:
                await fail("invalid_request", "Subscription is read-only")

        async def relay(credentials):
            target = URL(str(upstream.origin()) + path, encoded=True)
            try:
                source = await asyncio.wait_for(
                    request.app[_STREAM_HTTP].ws_connect(
                        target, heartbeat=30, max_msg_size=MAX_FRAME_BYTES
                    ),
                    STREAM_DEADLINE,
                )
                async with source:
                    await asyncio.wait_for(source.send_json(credentials), STREAM_DEADLINE)
                    async for message in source:
                        if message.type != WSMsgType.TEXT:
                            await fail(
                                "invalid_response", "Service sent a non-text or oversized frame"
                            )
                            return
                        await asyncio.wait_for(ws.send_str(message.data), STREAM_DEADLINE)
                    await fail("unavailable", "Service subscription closed")
            except _RedirectRejected:
                await fail("invalid_response", "Service redirects are not allowed")
            except WSServerHandshakeError as error:
                await fail(
                    "unauthorized"
                    if error.status == 401
                    else "unavailable"
                    if error.status >= 500
                    else "invalid_response",
                    "Service rejected the subscription handshake",
                )
            except (ClientError, TimeoutError):
                await fail("unavailable", "Service subscription unavailable or timed out")

        try:
            await ws.prepare(request)
            try:
                message = await asyncio.wait_for(ws.receive(), STREAM_DEADLINE)
                credentials = (
                    json.loads(message.data, object_pairs_hook=_unique_pairs)
                    if message.type == WSMsgType.TEXT
                    else None
                )
            except (TimeoutError, ValueError, RecursionError):
                credentials = None
            if (
                not isinstance(credentials, dict)
                or set(credentials) != {"type", "token"}
                or credentials["type"] != "authenticate"
                or not isinstance(credentials["token"], str)
                or not credentials["token"].strip()
            ):
                await fail("unauthorized", "WebSocket authentication required")
            else:
                tasks = [
                    asyncio.create_task(watch_browser()),
                    asyncio.create_task(relay(credentials)),
                ]
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    await task
        except (ConnectionResetError, BrokenPipeError, TimeoutError):
            # The peer is gone or cannot receive an error; close both transports below.
            pass
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            sockets.discard(ws)
            if ws.prepared:
                await ws.close()
        return ws

    async def events(request: web.Request) -> web.WebSocketResponse | web.Response:
        if request.method != "GET":
            raise web.HTTPMethodNotAllowed(request.method, ["GET"])
        if set(request.query) != {"runtime", "session"} or len(request.query) != 2:
            return _error(400, "invalid_request", "Expected only runtime and session")
        path = (
            f"/v1/runtimes/{_component(request.query['runtime'])}/sessions/"
            f"{_component(request.query['session'])}/events"
        )
        return await _relay_ws(request, path)

    async def runtime_events(request: web.Request) -> web.WebSocketResponse | web.Response:
        if request.method != "GET":
            raise web.HTTPMethodNotAllowed(request.method, ["GET"])
        if set(request.query) != {"runtime"} or len(request.query) != 1:
            return _error(400, "invalid_request", "Expected only runtime")
        path = f"/v1/runtimes/{_component(request.query['runtime'])}/events"
        return await _relay_ws(request, path)

    async def shutdown(app: web.Application):
        await asyncio.gather(*(ws.close(code=1001) for ws in tuple(sockets) if ws.prepared))

    async def reject_redirect(session, context, params):
        # ws_connect does not expose allow_redirects. Abort its public redirect hook
        # before any second handshake, and therefore before sending authentication.
        raise _RedirectRejected()

    async def transport(app: web.Application):
        trace = TraceConfig()
        trace.on_request_redirect.append(reject_redirect)
        async with (
            ClientSession(
                timeout=ClientTimeout(total=15),
                connector=TCPConnector(limit=8),
                cookie_jar=DummyCookieJar(),
                trust_env=False,
            ) as http,
            ClientSession(
                timeout=ClientTimeout(
                    total=None, connect=STREAM_DEADLINE, sock_connect=STREAM_DEADLINE
                ),
                connector=TCPConnector(limit=MAX_STREAMS),
                cookie_jar=DummyCookieJar(),
                trust_env=False,
                trace_configs=[trace],
            ) as stream_http,
        ):
            app[_HTTP] = http
            app[_STREAM_HTTP] = stream_http
            yield

    app = web.Application(middlewares=[boundary], client_max_size=MAX_REQUEST_BYTES)
    app.cleanup_ctx.append(transport)
    app.on_shutdown.append(shutdown)
    app.router.add_get("/", assets, allow_head=False)
    app.router.add_get("/assets/{asset}", assets, allow_head=False)
    app.router.add_route("*", "/api/events", events)
    app.router.add_route("*", "/api/runtime-events", runtime_events)
    app.router.add_route("*", "/api/{operation}", proxy)
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service-url", default="http://127.0.0.1:8765")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(argv)
    try:
        app = create_app(args.service_url)
        # Access logs are unnecessary for a local client; never log resource identities or headers.
        web.run_app(app, host="127.0.0.1", port=args.port, access_log=None)
        return 0
    except (ValueError, OSError) as error:
        logger.error("error: %s", error)
        return 1
