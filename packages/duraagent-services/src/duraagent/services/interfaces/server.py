"""REST operations and live committed-Event subscriptions over Harness instances."""

import asyncio
import hmac
import json
import logging
from collections.abc import Mapping

from aiohttp import WSMsgType, web
from jsonschema import Draft202012Validator, ValidationError

from duraagent.harness.runtime import Runtime
from duraagent.services.protocol import ERROR_STATUS, REQUEST_SCHEMAS, RequestError, load_json

from ..application.runtime import RuntimeEndpoint

logger = logging.getLogger(__name__)
PREFIX = "/v1/runtimes/{runtime}/sessions"


def create_app(runtimes: Mapping[str, Runtime], *, token: str) -> web.Application:
    """Mount initialized, host-owned Harness instances. Shutdown does not delete their Sessions."""
    if not runtimes or any(not name.strip() for name in runtimes):
        raise ValueError("Service requires nonblank, explicitly named Runtime instances")
    if not isinstance(token, str) or len(token) < 32:
        raise ValueError("Service token must contain at least 32 characters")
    endpoints = {name: RuntimeEndpoint(runtime) for name, runtime in runtimes.items()}
    sockets: set[web.WebSocketResponse] = set()

    def authorized(candidate: str) -> bool:
        return hmac.compare_digest(candidate.encode(), token.encode())

    def endpoint(request: web.Request) -> RuntimeEndpoint:
        name = request.match_info["runtime"]
        if name not in endpoints:
            raise RequestError(code="runtime_not_found", message=f"Unknown Runtime: {name}")
        return endpoints[name]

    @web.middleware
    async def boundary(request, handler):
        try:
            origin = request.headers.get("Origin")
            if origin is not None and origin != f"{request.scheme}://{request.host}":
                raise RequestError(code="unauthorized", message="Cross-origin access is disabled")
            if request.match_info.route.name != "events":
                supplied = request.headers.get("Authorization", "")
                if not supplied.startswith("Bearer ") or not authorized(supplied[7:]):
                    raise RequestError(
                        code="unauthorized", message="A valid Bearer token is required"
                    )
            return await handler(request)
        except RequestError as error:
            return web.json_response(
                {"error": error.as_dict()},
                status=ERROR_STATUS[error.code],
                headers={"WWW-Authenticate": "Bearer"} if error.code == "unauthorized" else None,
            )
        except web.HTTPException as error:
            return web.json_response(
                {"error": {"code": "invalid_request", "message": error.reason}}, status=error.status
            )
        except Exception:
            logger.exception("Service operation failed")
            return web.json_response(
                {"error": {"code": "internal_error", "message": "Internal service failure"}},
                status=500,
            )

    async def operate(request: web.Request) -> web.Response:
        target = endpoint(request)
        operation = request.match_info.route.name
        if operation is None:
            raise RuntimeError("Operation route has no name")
        arguments = {key: value for key, value in request.match_info.items() if key != "runtime"}
        if request.method == "POST":
            if request.content_type != "application/json":
                raise RequestError(code="invalid_request", message="Expected application/json")
            try:
                body = load_json(await request.text())
                Draft202012Validator(REQUEST_SCHEMAS[operation]).validate(body)
            except (ValueError, ValidationError) as error:
                raise RequestError(
                    code="invalid_request", message="Invalid request body"
                ) from error
            arguments.update(body)
        result = await getattr(target, operation)(**arguments)
        return web.json_response(
            result,
            status=201 if operation == "create" else 200,
            dumps=lambda value: json.dumps(value, allow_nan=False),
        )

    async def list_runtimes(request: web.Request) -> web.Response:
        return web.json_response({"runtimes": sorted(endpoints)})

    async def events(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=30, max_msg_size=65536)
        await ws.prepare(request)
        sockets.add(ws)
        try:
            try:
                message = await asyncio.wait_for(ws.receive(), timeout=5)
                credentials = load_json(message.data) if message.type == WSMsgType.TEXT else None
            except (TimeoutError, ValueError):
                credentials = None
            if (
                not isinstance(credentials, dict)
                or set(credentials) != {"type", "token"}
                or credentials["type"] != "authenticate"
                or not isinstance(credentials["token"], str)
                or not authorized(credentials["token"])
            ):
                raise RequestError(code="unauthorized", message="WebSocket authentication required")
            target = endpoint(request)
            if request.query:
                raise RequestError(
                    code="invalid_request",
                    message="Live subscriptions do not accept query parameters",
                )

            async def read_history():
                history = await target.history(session_id=request.match_info["session_id"])
                if any(
                    type(item["index"]) is not int or item["index"] != index
                    for index, item in enumerate(history)
                ):
                    raise RuntimeError("Stored history positions are not contiguous")
                return history

            history = await read_history()
            cursor = len(history) - 1
            await ws.send_json({"type": "checkpoint", "cursor": cursor})
            while not ws.closed:
                batch = [item for item in history if item["index"] > cursor]
                for item in batch:
                    await ws.send_json({"type": "event", "item": item})
                    cursor = item["index"]
                if batch:
                    await ws.send_json({"type": "checkpoint", "cursor": cursor})
                try:
                    message = await asyncio.wait_for(ws.receive(), timeout=0.1)
                except TimeoutError:
                    history = await read_history()
                    continue
                if message.type in {WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR}:
                    break
                raise RequestError(code="invalid_request", message="Subscription is read-only")
        except RequestError as error:
            await ws.send_json({"type": "error", "error": error.as_dict()})
            await ws.close(code=1008)
        except (ConnectionResetError, BrokenPipeError):
            logger.info("WebSocket peer disconnected")
        except Exception:
            logger.exception("History subscription failed")
            if not ws.closed:
                await ws.send_json(
                    {
                        "type": "error",
                        "error": {"code": "internal_error", "message": "Internal service failure"},
                    }
                )
                await ws.close(code=1011)
        finally:
            sockets.discard(ws)
        return ws

    async def shutdown(app: web.Application) -> None:
        for ws in tuple(sockets):
            await ws.close(code=1001, message=b"Service shutting down")

    async def runtime_lifetime(app: web.Application):
        started = []
        try:
            for runtime in dict.fromkeys(runtimes.values()):
                await runtime.start()
                started.append(runtime)
            yield
        finally:
            for runtime in reversed(started):
                await runtime.close()

    app = web.Application(middlewares=[boundary], client_max_size=1024 * 1024)
    app.router.add_get("/v1/runtimes", list_runtimes)
    app.router.add_get("/v1/runtimes/{runtime}/models", operate, name="models")
    app.router.add_post(PREFIX, operate, name="create")
    app.router.add_get(PREFIX + "/{session_id}", operate, name="status")
    app.router.add_get(PREFIX + "/{session_id}/history", operate, name="history")
    app.router.add_post(PREFIX + "/{session_id}/messages", operate, name="send")
    app.router.add_post(PREFIX + "/{session_id}/continuations", operate, name="resume")
    app.router.add_post(PREFIX + "/{session_id}/events", operate, name="submit_event")
    app.router.add_post(
        PREFIX + "/{session_id}/calls/{call_id}/receipts", operate, name="submit_tool_result"
    )
    app.router.add_get(PREFIX + "/{session_id}/events", events, name="events")
    app.on_shutdown.append(shutdown)
    app.cleanup_ctx.append(runtime_lifetime)
    return app
