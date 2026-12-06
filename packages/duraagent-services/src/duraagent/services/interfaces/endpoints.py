"""HTTP and WebSocket endpoints delegating to Service application use cases."""

import asyncio
import json
import logging
import threading
from collections import deque
from collections.abc import Awaitable, Callable
from contextlib import suppress
from typing import Any, TypeVar

from aiohttp import WSMsgType, web
from jsonschema import Draft202012Validator, ValidationError

from duraagent.services.protocol import EphemeralUpdateItem, RequestError, RuntimeObservationItem

from ..application.runtime import RuntimeEndpoint

logger = logging.getLogger(__name__)
PREFIX = "/v1/sessions"
_CLOSED_MESSAGES = {WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED, WSMsgType.ERROR}
_EPHEMERAL_QUEUE_MAX = 256
_RUNTIME_OBSERVATION_QUEUE_MAX = 256
_HISTORY_POLL_INTERVAL = 0.1
_T = TypeVar("_T")


def _make_ws_buffer(
    maxlen: int,
) -> tuple[deque[_T], asyncio.Event, Callable[[_T], None]]:
    buffer: deque[_T] = deque(maxlen=maxlen)
    ready = asyncio.Event()
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()

    def enqueue_now(item: _T) -> None:
        buffer.append(item)
        ready.set()

    def enqueue(item: _T) -> None:
        if threading.get_ident() == loop_thread:
            enqueue_now(item)
        else:
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(enqueue_now, item)

    return buffer, ready, enqueue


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
    "update_config": {
        **_object(
            {
                "model": _TEXT,
                "reasoning_effort": _NULLABLE_TEXT,
                "context_window_tokens": {"type": ["integer", "null"], "minimum": 1},
                "max_operations_per_run": {"type": "integer", "minimum": 1},
                "event_id": _NULLABLE_TEXT,
            },
            [],
        ),
        "anyOf": [
            {"required": ["model"]},
            {"required": ["reasoning_effort"]},
            {"required": ["context_window_tokens"]},
            {"required": ["max_operations_per_run"]},
        ],
    },
    "update_binding": _object(
        {
            "extension_config": {
                "type": "object",
                "additionalProperties": {"type": "object"},
            },
            "event_id": _NULLABLE_TEXT,
        },
        [],
    ),
    "update_extension": {
        **_object(
            {
                "enabled": {"type": "boolean"},
                "config": {"type": "object"},
            },
            [],
        ),
        "anyOf": [
            {"required": ["enabled"]},
            {"required": ["config"]},
        ],
    },
    "invoke_extension_action": _object(
        {"arguments": {"type": "object"}},
        [],
    ),
    "fork": _object(
        {
            "target_session_id": _NULLABLE_TEXT,
            "up_to_sequence": {"type": ["integer", "null"], "minimum": 0},
            "metadata": {"type": "object"},
            "request_id": _NULLABLE_TEXT,
        },
        [],
    ),
    "rename": _object({"title": _TEXT, "event_id": _NULLABLE_TEXT}, ["title"]),
    "archive": _object({"event_id": _NULLABLE_TEXT}, []),
    "unarchive": _object({"event_id": _NULLABLE_TEXT}, []),
    "send": _object(
        {
            "content": _TEXT,
            "input_id": _NULLABLE_TEXT,
            "content_blocks": {
                "type": "array",
                "maxItems": 16,
                "items": _object(
                    {
                        "type": {"type": "string", "enum": ["text", "image", "file"]},
                        "text": _NULLABLE_TEXT,
                        "media_type": _NULLABLE_TEXT,
                        "data": _NULLABLE_TEXT,
                        "name": _NULLABLE_TEXT,
                    },
                    ["type"],
                ),
            },
        },
        ["content"],
    ),
    "update_pending_input": _object(
        {
            "content": _TEXT,
            "content_blocks": {
                "type": "array",
                "maxItems": 16,
                "items": _object(
                    {
                        "type": {"type": "string", "enum": ["text", "image", "file"]},
                        "text": _NULLABLE_TEXT,
                        "media_type": _NULLABLE_TEXT,
                        "data": _NULLABLE_TEXT,
                        "name": _NULLABLE_TEXT,
                    },
                    ["type"],
                ),
            },
        },
        ["content"],
    ),
    "resume": _object({"input_id": _NULLABLE_TEXT}, []),
    "cancel": _object({"reason": _NULLABLE_TEXT}, []),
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
    "create_trigger": _object(
        {
            "session_id": _TEXT,
            "kind": {"enum": ["cron", "interval", "once", "webhook"]},
            "name": _TEXT,
            "trigger_id": _NULLABLE_TEXT,
            "namespace": _NULLABLE_TEXT,
            "event_name": _NULLABLE_TEXT,
            "payload": {},
            "cron": _NULLABLE_TEXT,
            "timezone": _TEXT,
            "interval_seconds": {"type": ["number", "null"], "exclusiveMinimum": 0},
            "run_at": _NULLABLE_TEXT,
            "misfire_policy": {"enum": ["skip", "fire_once", "catch_up"]},
            "webhook_secret": _NULLABLE_TEXT,
            "signature_header": _TEXT,
        },
        ["session_id", "kind", "name"],
    ),
    "pause_trigger": _object({"namespace": _NULLABLE_TEXT}, []),
    "resume_trigger": _object({"namespace": _NULLABLE_TEXT}, []),
}

_QUERY_KEYS: dict[str, frozenset[str]] = {
    "sessions": frozenset({"include_archived", "query"}),
    "list_triggers": frozenset({"namespace", "session_id", "kind", "status"}),
    "get_trigger": frozenset({"namespace"}),
    "delete_trigger": frozenset({"namespace"}),
}


class Endpoints:
    def __init__(
        self,
        target: RuntimeEndpoint,
        *,
        authorized: Callable[[str], bool],
        sockets: set[web.WebSocketResponse],
    ):
        self._target = target
        self._authorized = authorized
        self._sockets = sockets

    def routes(self) -> list[web.RouteDef]:
        return [
            web.get("/healthz", self.healthz, name="healthz"),
            web.get("/readyz", self.readyz, name="readyz"),
            web.get("/v1/models", self.operate, name="models"),
            web.get("/v1/extensions", self.operate, name="list_extensions"),
            web.patch(
                "/v1/extensions/{extension_id}",
                self.operate,
                name="update_extension",
            ),
            web.post(
                "/v1/extensions/{extension_id}/actions/{action}",
                self.operate,
                name="invoke_extension_action",
            ),
            web.get("/v1/events", self.runtime_events, name="runtime_events"),
            web.get(PREFIX, self.operate, name="sessions"),
            web.post(PREFIX, self.operate, name="create"),
            web.get(PREFIX + "/{session_id}", self.operate, name="status"),
            web.post(PREFIX + "/{session_id}/fork", self.operate, name="fork"),
            web.patch(PREFIX + "/{session_id}/config", self.operate, name="update_config"),
            web.patch(PREFIX + "/{session_id}/binding", self.operate, name="update_binding"),
            web.patch(PREFIX + "/{session_id}/metadata", self.operate, name="update_metadata"),
            web.patch(PREFIX + "/{session_id}/title", self.operate, name="rename"),
            web.post(PREFIX + "/{session_id}/archive", self.operate, name="archive"),
            web.post(PREFIX + "/{session_id}/unarchive", self.operate, name="unarchive"),
            web.get(PREFIX + "/{session_id}/history", self.operate, name="history"),
            web.post(PREFIX + "/{session_id}/messages", self.operate, name="send"),
            web.patch(
                PREFIX + "/{session_id}/inbox/{event_id}",
                self.operate,
                name="update_pending_input",
            ),
            web.delete(
                PREFIX + "/{session_id}/inbox/{event_id}",
                self.operate,
                name="delete_pending_input",
            ),
            web.post(PREFIX + "/{session_id}/continuations", self.operate, name="resume"),
            web.post(PREFIX + "/{session_id}/cancel", self.operate, name="cancel"),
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
            web.get("/v1/triggers", self.operate, name="list_triggers"),
            web.post("/v1/triggers", self.operate, name="create_trigger"),
            web.get("/v1/triggers/{trigger_id}", self.operate, name="get_trigger"),
            web.post("/v1/triggers/{trigger_id}/pause", self.operate, name="pause_trigger"),
            web.post("/v1/triggers/{trigger_id}/resume", self.operate, name="resume_trigger"),
            web.delete("/v1/triggers/{trigger_id}", self.operate, name="delete_trigger"),
            web.post("/v1/webhooks/{trigger_id}", self.webhook, name="deliver_webhook"),
        ]

    async def healthz(self, request: web.Request) -> web.Response:
        if request.query:
            raise RequestError(code="invalid_request", message="Unsupported query parameters")
        return web.json_response(
            self._target.health(),
            status=200,
            dumps=lambda value: json.dumps(value, allow_nan=False),
        )

    async def readyz(self, request: web.Request) -> web.Response:
        if request.query:
            raise RequestError(code="invalid_request", message="Unsupported query parameters")
        is_ready, payload = self._target.ready()
        return web.json_response(
            payload,
            status=200 if is_ready else 503,
            dumps=lambda value: json.dumps(value, allow_nan=False),
        )

    async def webhook(self, request: web.Request) -> web.Response:
        trigger_id = request.match_info["trigger_id"]
        allowed_query = frozenset({"namespace", "idempotency_key"})
        unknown = set(request.query) - allowed_query
        if unknown:
            raise RequestError(
                code="invalid_request",
                message=f"Unknown query parameters: {', '.join(sorted(unknown))}",
            )
        raw_body = await request.read()
        result = await self._target.deliver_webhook(
            trigger_id=trigger_id,
            raw_body=raw_body,
            headers=dict(request.headers),
            idempotency_key=request.query.get("idempotency_key"),
            namespace=request.query.get("namespace"),
        )
        return web.json_response(
            result,
            status=200,
            dumps=lambda value: json.dumps(value, allow_nan=False),
        )

    async def operate(self, request: web.Request) -> web.Response:
        operation = request.match_info.route.name
        if operation is None:
            raise RuntimeError("Operation route has no name")
        arguments: dict[str, Any] = dict(request.match_info.items())
        allowed_query = _QUERY_KEYS.get(operation)
        if request.query:
            if allowed_query is None or not set(request.query) <= allowed_query:
                raise RequestError(
                    code="invalid_request",
                    message="Unsupported query parameters",
                )
            arguments.update(request.query)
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
        result = await getattr(self._target, operation)(**arguments)
        return web.json_response(
            result,
            status=201 if operation in {"create", "create_trigger", "fork"} else 200,
            dumps=lambda value: json.dumps(value, allow_nan=False),
        )

    async def _authenticate_ws(
        self, ws: web.WebSocketResponse, request: web.Request
    ) -> RuntimeEndpoint | None:
        try:
            message = await asyncio.wait_for(ws.receive(), timeout=5)
            if message.type in _CLOSED_MESSAGES:
                return None
            credentials = _load_json(message.data) if message.type == WSMsgType.TEXT else None
        except TimeoutError, ValueError:
            credentials = None
        if (
            not isinstance(credentials, dict)
            or set(credentials) != {"type", "token"}
            or credentials["type"] != "authenticate"
            or not isinstance(credentials["token"], str)
            or not self._authorized(credentials["token"])
        ):
            raise RequestError(code="unauthorized", message="WebSocket authentication required")
        if request.query:
            raise RequestError(
                code="invalid_request",
                message="Live subscriptions do not accept query parameters",
            )
        return self._target

    async def _run_ws(
        self,
        request: web.Request,
        handler: Callable[[web.WebSocketResponse, RuntimeEndpoint], Awaitable[None]],
        *,
        failure_log: str,
    ) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=30, max_msg_size=65536)
        await ws.prepare(request)
        self._sockets.add(ws)
        try:
            target = await self._authenticate_ws(ws, request)
            if target is None:
                return ws
            await handler(ws, target)
        except RequestError as error:
            await ws.send_json({"type": "error", "error": error.as_dict()})
            await ws.close(code=1008)
        except ConnectionResetError, BrokenPipeError:
            logger.info("WebSocket peer disconnected")
        except Exception:
            logger.exception(failure_log)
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

    async def runtime_events(self, request: web.Request) -> web.WebSocketResponse:
        async def handle(ws: web.WebSocketResponse, target: RuntimeEndpoint) -> None:
            observation_buffer: deque[RuntimeObservationItem]
            observation_buffer, observation_ready, enqueue_observation = _make_ws_buffer(
                _RUNTIME_OBSERVATION_QUEUE_MAX
            )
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

        return await self._run_ws(
            request, handle, failure_log="Runtime observation subscription failed"
        )

    async def events(self, request: web.Request) -> web.WebSocketResponse:
        async def handle(ws: web.WebSocketResponse, target: RuntimeEndpoint) -> None:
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

            ephemeral_buffer: deque[EphemeralUpdateItem]
            ephemeral_buffer, ephemeral_ready, enqueue_ephemeral = _make_ws_buffer(
                _EPHEMERAL_QUEUE_MAX
            )
            loop = asyncio.get_running_loop()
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

        return await self._run_ws(request, handle, failure_log="History subscription failed")
