"""HTTP and WebSocket endpoints delegating to Service application use cases."""

import asyncio
import json
import logging
import threading
from collections import deque
from collections.abc import Callable, Mapping
from contextlib import suppress
from typing import Any

from aiohttp import WSMsgType, web
from jsonschema import Draft202012Validator, ValidationError

from duraagent.services.protocol import EphemeralUpdateItem, RequestError, RuntimeObservationItem

from ..application.runtime import RuntimeEndpoint

logger = logging.getLogger(__name__)
PREFIX = "/v1/runtimes/{runtime}/sessions"
_CLOSED_MESSAGES = {WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED, WSMsgType.ERROR}
_EPHEMERAL_QUEUE_MAX = 256
_RUNTIME_OBSERVATION_QUEUE_MAX = 256
_HISTORY_POLL_INTERVAL = 0.1


def _load_json(text: str) -> Any:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    value = json.loads(text, object_pairs_hook=pairs)
    json.dumps(value, allow_nan=False)
    return value


def _object(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if required is None else required,
        "additionalProperties": False,
    }


_TEXT = {"type": "string"}
_NULLABLE_TEXT = {"type": ["string", "null"]}
_REQUEST_SCHEMAS = {
    "create": _object(
        {
            "session_id": _TEXT,
            "model": _TEXT,
            "system_prompt": _TEXT,
            "reasoning_effort": _NULLABLE_TEXT,
            "context_window_tokens": {"type": ["integer", "null"], "minimum": 1},
            "max_operations_per_run": {"type": "integer", "minimum": 1},
            "tools": {"type": ["array", "null"], "items": _TEXT, "uniqueItems": True},
            "extension_config": {
                "type": "object",
                "additionalProperties": {"type": "object"},
            },
            "metadata": {"type": "object"},
        },
        ["session_id", "model"],
    ),
    "update_metadata": _object(
        {"metadata": {"type": "object"}, "event_id": _NULLABLE_TEXT},
        ["metadata"],
    ),
    "send": _object({"content": _TEXT, "input_id": _NULLABLE_TEXT}, ["content"]),
    "resume": _object({"input_id": _NULLABLE_TEXT}, []),
    "submit_event": _object({"event": {"type": "object"}}),
    "submit_external_event": _object(
        {
            "source": _TEXT,
            "name": _TEXT,
            "value": {},
            "event_id": _NULLABLE_TEXT,
            "causation_id": _NULLABLE_TEXT,
            "correlation_id": _NULLABLE_TEXT,
        },
        ["source", "name", "value"],
    ),
    "submit_tool_result": _object(
        {"outcome": {"enum": ["succeeded", "failed"]}, "result": {}}, ["result"]
    ),
}


class Endpoints:
    def __init__(
        self,
        targets: Mapping[str, RuntimeEndpoint],
        *,
        authorized: Callable[[str], bool],
        sockets: set[web.WebSocketResponse],
    ):
        self._targets = targets
        self._authorized = authorized
        self._sockets = sockets

    def routes(self) -> list[web.RouteDef]:
        return [
            web.get("/v1/runtimes", self.list_runtimes),
            web.get("/v1/runtimes/{runtime}/models", self.operate, name="models"),
            web.get("/v1/runtimes/{runtime}/events", self.runtime_events, name="runtime_events"),
            web.get(PREFIX, self.operate, name="sessions"),
            web.post(PREFIX, self.operate, name="create"),
            web.get(PREFIX + "/{session_id}", self.operate, name="status"),
            web.patch(PREFIX + "/{session_id}/metadata", self.operate, name="update_metadata"),
            web.get(PREFIX + "/{session_id}/history", self.operate, name="history"),
            web.post(PREFIX + "/{session_id}/messages", self.operate, name="send"),
            web.post(PREFIX + "/{session_id}/continuations", self.operate, name="resume"),
            web.post(PREFIX + "/{session_id}/events", self.operate, name="submit_event"),
            web.post(
                PREFIX + "/{session_id}/events/external",
                self.operate,
                name="submit_external_event",
            ),
            web.post(
                PREFIX + "/{session_id}/calls/{call_id}/receipts",
                self.operate,
                name="submit_tool_result",
            ),
            web.get(PREFIX + "/{session_id}/events", self.events, name="events"),
        ]

    def _target(self, request: web.Request) -> RuntimeEndpoint:
        name = request.match_info["runtime"]
        if name not in self._targets:
            raise RequestError(code="runtime_not_found", message=f"Unknown Runtime: {name}")
        return self._targets[name]

    async def operate(self, request: web.Request) -> web.Response:
        target = self._target(request)
        operation = request.match_info.route.name
        if operation is None:
            raise RuntimeError("Operation route has no name")
        arguments = {key: value for key, value in request.match_info.items() if key != "runtime"}
        if request.method in {"POST", "PATCH"}:
            if request.content_type != "application/json":
                raise RequestError(code="invalid_request", message="Expected application/json")
            try:
                body = _load_json(await request.text())
                Draft202012Validator(_REQUEST_SCHEMAS[operation]).validate(body)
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

    async def list_runtimes(self, request: web.Request) -> web.Response:
        return web.json_response({"runtimes": sorted(self._targets)})

    async def _authenticate_ws(
        self, ws: web.WebSocketResponse, request: web.Request
    ) -> RuntimeEndpoint | None:
        try:
            message = await asyncio.wait_for(ws.receive(), timeout=5)
            if message.type in _CLOSED_MESSAGES:
                return None
            credentials = _load_json(message.data) if message.type == WSMsgType.TEXT else None
        except (TimeoutError, ValueError):
            credentials = None
        if (
            not isinstance(credentials, dict)
            or set(credentials) != {"type", "token"}
            or credentials["type"] != "authenticate"
            or not isinstance(credentials["token"], str)
            or not self._authorized(credentials["token"])
        ):
            raise RequestError(code="unauthorized", message="WebSocket authentication required")
        target = self._target(request)
        if request.query:
            raise RequestError(
                code="invalid_request",
                message="Live subscriptions do not accept query parameters",
            )
        return target

    async def runtime_events(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=30, max_msg_size=65536)
        await ws.prepare(request)
        self._sockets.add(ws)
        try:
            target = await self._authenticate_ws(ws, request)
            if target is None:
                return ws

            observation_buffer: deque[RuntimeObservationItem] = deque(
                maxlen=_RUNTIME_OBSERVATION_QUEUE_MAX
            )
            observation_ready = asyncio.Event()
            loop = asyncio.get_running_loop()
            loop_thread = threading.get_ident()

            def enqueue_now(item: RuntimeObservationItem) -> None:
                observation_buffer.append(item)
                observation_ready.set()

            def enqueue_observation(item: RuntimeObservationItem) -> None:
                if threading.get_ident() == loop_thread:
                    enqueue_now(item)
                else:
                    with suppress(RuntimeError):
                        loop.call_soon_threadsafe(enqueue_now, item)

            unsubscribe = target.subscribe_runtime(callback=enqueue_observation)
            receive_task: asyncio.Task[Any] | None = None
            ready_wait_task: asyncio.Task[bool] | None = None
            try:
                await ws.send_json({"type": "ready"})
                receive_task = asyncio.create_task(ws.receive())
                while not ws.closed:
                    drained = 0
                    while observation_buffer and drained < 64 and not ws.closed:
                        item = observation_buffer.popleft()
                        await ws.send_json({"type": "observation", "item": item})
                        drained += 1

                    if ws.closed:
                        break
                    if observation_buffer:
                        continue

                    observation_ready.clear()
                    if observation_buffer:
                        continue
                    if ready_wait_task is None or ready_wait_task.done():
                        ready_wait_task = asyncio.create_task(observation_ready.wait())
                    done, _ = await asyncio.wait(
                        {receive_task, ready_wait_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if receive_task in done:
                        message = receive_task.result()
                        if message.type in _CLOSED_MESSAGES:
                            break
                        raise RequestError(
                            code="invalid_request", message="Subscription is read-only"
                        )
                    if ready_wait_task in done:
                        ready_wait_task = None
            finally:
                unsubscribe()
                for pending in (receive_task, ready_wait_task):
                    if pending is not None and not pending.done():
                        pending.cancel()
                        with suppress(asyncio.CancelledError, Exception):
                            await pending
        except RequestError as error:
            await ws.send_json({"type": "error", "error": error.as_dict()})
            await ws.close(code=1008)
        except (ConnectionResetError, BrokenPipeError):
            logger.info("WebSocket peer disconnected")
        except Exception:
            logger.exception("Runtime observation subscription failed")
            if not ws.closed:
                await ws.send_json(
                    {
                        "type": "error",
                        "error": {"code": "internal_error", "message": "Internal service failure"},
                    }
                )
                await ws.close(code=1011)
        finally:
            self._sockets.discard(ws)
        return ws

    async def events(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=30, max_msg_size=65536)
        await ws.prepare(request)
        self._sockets.add(ws)
        try:
            target = await self._authenticate_ws(ws, request)
            if target is None:
                return ws

            session_id = request.match_info["session_id"]

            async def read_history():
                history = await target.history(session_id=session_id)
                if any(
                    type(item["index"]) is not int or item["index"] != index
                    for index, item in enumerate(history)
                ):
                    raise RuntimeError("Stored history positions are not contiguous")
                return history

            history = await read_history()
            cursor = len(history) - 1
            await ws.send_json({"type": "checkpoint", "cursor": cursor})

            ephemeral_buffer: deque[EphemeralUpdateItem] = deque(maxlen=_EPHEMERAL_QUEUE_MAX)
            ephemeral_ready = asyncio.Event()
            loop = asyncio.get_running_loop()
            loop_thread = threading.get_ident()

            def enqueue_now(item: EphemeralUpdateItem) -> None:
                ephemeral_buffer.append(item)
                ephemeral_ready.set()

            def enqueue_ephemeral(item: EphemeralUpdateItem) -> None:
                if threading.get_ident() == loop_thread:
                    enqueue_now(item)
                else:
                    with suppress(RuntimeError):
                        loop.call_soon_threadsafe(enqueue_now, item)

            unsubscribe_ephemeral = target.subscribe_ephemeral(
                session_id=session_id,
                callback=enqueue_ephemeral,
            )
            receive_task = asyncio.create_task(ws.receive())
            ephemeral_wait_task: asyncio.Task[bool] | None = None
            try:
                next_poll = loop.time() + _HISTORY_POLL_INTERVAL
                while not ws.closed:
                    batch = [item for item in history if item["index"] > cursor]
                    for item in batch:
                        await ws.send_json({"type": "event", "item": item})
                        cursor = item["index"]
                    if batch:
                        await ws.send_json({"type": "checkpoint", "cursor": cursor})

                    drained = 0
                    while ephemeral_buffer and drained < 64 and not ws.closed:
                        ephemeral_item = ephemeral_buffer.popleft()
                        await ws.send_json({"type": "ephemeral", "item": ephemeral_item})
                        drained += 1

                    if ws.closed:
                        break
                    if loop.time() >= next_poll:
                        history = await read_history()
                        next_poll = loop.time() + _HISTORY_POLL_INTERVAL
                        continue
                    if ephemeral_buffer:
                        continue

                    ephemeral_ready.clear()
                    if ephemeral_wait_task is None or ephemeral_wait_task.done():
                        ephemeral_wait_task = asyncio.create_task(ephemeral_ready.wait())
                    wait_seconds = max(0.0, next_poll - loop.time())
                    done, _ = await asyncio.wait(
                        {receive_task, ephemeral_wait_task},
                        timeout=wait_seconds,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if receive_task in done:
                        message = receive_task.result()
                        if message.type in _CLOSED_MESSAGES:
                            break
                        raise RequestError(
                            code="invalid_request", message="Subscription is read-only"
                        )
                    if ephemeral_wait_task in done:
                        ephemeral_wait_task = None
                        continue
                    history = await read_history()
                    next_poll = loop.time() + _HISTORY_POLL_INTERVAL
            finally:
                unsubscribe_ephemeral()
                for pending in (receive_task, ephemeral_wait_task):
                    if pending is not None and not pending.done():
                        pending.cancel()
                        with suppress(asyncio.CancelledError, Exception):
                            await pending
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
            self._sockets.discard(ws)
        return ws
