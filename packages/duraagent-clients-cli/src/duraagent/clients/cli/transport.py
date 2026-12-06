"""Network client; no Harness objects or server implementation imports."""

from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, aclosing, asynccontextmanager
from typing import NoReturn, Protocol, Unpack, cast, get_args
from urllib.parse import quote, urlencode

from aiohttp import ClientSession, ClientTimeout, TraceConfig, WSMessage, WSMsgType
from jsonschema import Draft202012Validator, ValidationError
from yarl import URL

from duraagent.services.protocol import (
    CancelSessionResult,
    DeleteTriggerResult,
    EphemeralUpdateItem,
    ExtensionResource,
    HistoryItem,
    InputReceipt,
    InvokeExtensionActionResult,
    Json,
    MisfirePolicy,
    ModelResource,
    Outcome,
    PendingInputDeletedResult,
    PendingInputUpdatedResult,
    RequestError,
    RequestErrorCode,
    RuntimeObservationItem,
    SessionOverrides,
    SessionResource,
    SessionSummary,
    TriggerKind,
    TriggerResource,
    TriggerStatus,
    UpdateExtensionResult,
)

from ._wire import (
    CANCEL_SESSION_RESULT_SCHEMA,
    DELETE_TRIGGER_SCHEMA,
    EPHEMERAL_UPDATE_SCHEMA,
    EXTENSIONS_SCHEMA,
    HISTORY_ITEM_SCHEMA,
    HISTORY_SCHEMA,
    INPUT_RECEIPT_SCHEMA,
    INVOKE_EXTENSION_ACTION_RESULT_SCHEMA,
    MODELS_SCHEMA,
    PENDING_INPUT_DELETED_SCHEMA,
    PENDING_INPUT_UPDATED_SCHEMA,
    RUNTIME_OBSERVATION_ITEM_SCHEMA,
    SESSION_SCHEMA,
    SESSION_SUMMARY_SCHEMA,
    SESSIONS_SCHEMA,
    TRIGGER_SCHEMA,
    TRIGGERS_SCHEMA,
    UPDATE_EXTENSION_RESULT_SCHEMA,
    load_json,
)

_UNSET: object = object()


class Connection(Protocol):
    """Client-side access to Service operations using transport-independent input/output data."""

    async def models(self) -> list[ModelResource]: ...

    async def list_extensions(self) -> list[ExtensionResource]: ...

    async def update_extension(
        self,
        *,
        extension_id: str,
        enabled: bool | None = None,
        config: dict[str, Json] | None = None,
    ) -> UpdateExtensionResult: ...

    async def invoke_extension_action(
        self,
        *,
        extension_id: str,
        action: str,
        arguments: dict[str, Json] | None = None,
    ) -> InvokeExtensionActionResult: ...

    async def sessions(
        self,
        *,
        include_archived: bool = False,
        query: str | None = None,
    ) -> list[SessionSummary]: ...

    async def create(
        self,
        *,
        session_id: str,
        model: str,
        **overrides: Unpack[SessionOverrides],
    ) -> SessionResource: ...

    async def fork(
        self,
        *,
        session_id: str,
        target_session_id: str | None = None,
        up_to_sequence: int | None = None,
        metadata: dict[str, Json] | None = None,
        request_id: str | None = None,
    ) -> SessionResource: ...

    async def update_config(
        self,
        *,
        session_id: str,
        model: str | object = _UNSET,
        reasoning_effort: str | object | None = _UNSET,
        context_window_tokens: int | object | None = _UNSET,
        max_operations_per_run: int | object = _UNSET,
        event_id: str | None = None,
    ) -> SessionResource: ...

    async def update_binding(
        self,
        *,
        session_id: str,
        extension_config: dict[str, dict[str, Json]],
        event_id: str | None = None,
    ) -> SessionResource: ...

    async def update_pending_input(
        self,
        *,
        session_id: str,
        event_id: str,
        content: str,
    ) -> PendingInputUpdatedResult: ...

    async def delete_pending_input(
        self,
        *,
        session_id: str,
        event_id: str,
    ) -> PendingInputDeletedResult: ...

    async def update_metadata(
        self,
        *,
        session_id: str,
        metadata: dict[str, Json],
        event_id: str | None = None,
    ) -> SessionSummary: ...

    async def rename(
        self,
        *,
        session_id: str,
        title: str,
        event_id: str | None = None,
    ) -> SessionSummary: ...

    async def archive(
        self,
        *,
        session_id: str,
        event_id: str | None = None,
    ) -> SessionSummary: ...

    async def unarchive(
        self,
        *,
        session_id: str,
        event_id: str | None = None,
    ) -> SessionSummary: ...

    async def send(
        self,
        *,
        session_id: str,
        content: str,
        input_id: str | None = None,
    ) -> InputReceipt: ...

    async def resume(self, *, session_id: str, input_id: str | None = None) -> InputReceipt: ...

    async def cancel(
        self, *, session_id: str, reason: str | None = None
    ) -> CancelSessionResult: ...

    async def status(self, *, session_id: str) -> SessionResource: ...

    async def history(self, *, session_id: str) -> list[HistoryItem]: ...

    async def submit_event(self, *, session_id: str, event: dict[str, Json]) -> InputReceipt: ...

    async def submit_external_event(
        self,
        *,
        session_id: str,
        source: str,
        name: str,
        value: Json,
        event_id: str | None = None,
        causation_id: str | None = None,
        correlation_id: str | None = None,
    ) -> InputReceipt: ...

    async def submit_tool_result(
        self,
        *,
        session_id: str,
        call_id: str,
        result: Json,
        outcome: Outcome = "succeeded",
    ) -> InputReceipt: ...

    def events(
        self,
        *,
        session_id: str,
        on_ephemeral: Callable[[EphemeralUpdateItem], None] | None = None,
    ) -> AbstractAsyncContextManager[AsyncIterator[HistoryItem]]: ...

    def runtime_events(
        self,
    ) -> AbstractAsyncContextManager[AsyncIterator[RuntimeObservationItem]]: ...

    async def list_triggers(
        self,
        *,
        namespace: str | None = None,
        session_id: str | None = None,
        kind: TriggerKind | None = None,
        status: TriggerStatus | None = None,
    ) -> list[TriggerResource]: ...

    async def create_trigger(
        self,
        *,
        session_id: str,
        kind: TriggerKind,
        name: str,
        trigger_id: str | None = None,
        namespace: str | None = None,
        event_name: str | None = None,
        payload: Json = None,
        cron: str | None = None,
        timezone: str = "UTC",
        interval_seconds: float | None = None,
        run_at: str | None = None,
        misfire_policy: MisfirePolicy = "fire_once",
        webhook_secret: str | None = None,
        signature_header: str = "X-DuraAgent-Signature",
    ) -> TriggerResource: ...

    async def get_trigger(
        self,
        *,
        trigger_id: str,
        namespace: str | None = None,
    ) -> TriggerResource: ...

    async def pause_trigger(
        self,
        *,
        trigger_id: str,
        namespace: str | None = None,
    ) -> TriggerResource: ...

    async def resume_trigger(
        self,
        *,
        trigger_id: str,
        namespace: str | None = None,
    ) -> TriggerResource: ...

    async def delete_trigger(
        self,
        *,
        trigger_id: str,
        namespace: str | None = None,
    ) -> DeleteTriggerResult: ...


class ServiceError(RuntimeError):
    """A failed or malformed transport response, not a domain outcome."""


def _reject(error: object, transport: str) -> NoReturn:
    if not isinstance(error, dict) or not isinstance(error.get("message"), str):
        raise ServiceError(f"Malformed error response ({transport})")
    code = error.get("code")
    if isinstance(code, str) and code in get_args(RequestErrorCode.__value__):
        raise RequestError(code=cast(RequestErrorCode, code), message=error["message"])
    raise ServiceError(f"{transport}: {error['message']}")


def _segment(value: str) -> str:
    # Dot-only identities are data, not relative URL navigation.
    return "%2E" * len(value) if value in {".", ".."} else quote(value, safe="")


async def _deny_redirect(session, context, parameters) -> None:
    raise ServiceError("WebSocket redirects are not allowed")


def _frame(message: WSMessage) -> dict[str, Json]:
    if message.type != WSMsgType.TEXT:
        raise ServiceError("WebSocket did not deliver a JSON text frame")
    frame = load_json(message.data)
    if not isinstance(frame, dict):
        raise ServiceError("Invalid WebSocket envelope")
    if frame.get("type") == "error":
        _reject(frame.get("error"), "WebSocket")
    return frame


class HttpConnection:
    def __init__(self, base_url: str, *, token: str = ""):
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("Connection requires an HTTP(S) URL")
        self._base_url = base_url.rstrip("/")
        self._api_url = f"{self._base_url}/v1"
        self._root = self._api_url + "/sessions"
        self._token = token

    def session_url(self, session_id: str) -> str:
        return f"{self._root}/{_segment(session_id)}"

    async def models(self) -> list[ModelResource]:
        return cast(
            list[ModelResource],
            await self._request("GET", self._api_url + "/models", schema=MODELS_SCHEMA),
        )

    async def sessions(
        self,
        *,
        include_archived: bool = False,
        query: str | None = None,
    ) -> list[SessionSummary]:
        params: dict[str, str] = {}
        if include_archived:
            params["include_archived"] = "true"
        if query is not None and query.strip():
            params["query"] = query
        url = self._root if not params else f"{self._root}?{urlencode(params)}"
        result = cast(
            list[SessionSummary],
            await self._request("GET", url, schema=SESSIONS_SCHEMA),
        )
        if len({item["session_id"] for item in result}) != len(result):
            raise ValidationError("Session directory contains duplicate session_id entries")
        return result

    async def update_config(
        self,
        *,
        session_id: str,
        model: str | object = _UNSET,
        reasoning_effort: str | object | None = _UNSET,
        context_window_tokens: int | object | None = _UNSET,
        max_operations_per_run: int | object = _UNSET,
        event_id: str | None = None,
    ) -> SessionResource:
        body: dict[str, object] = {}
        if model is not _UNSET:
            body["model"] = model
        if reasoning_effort is not _UNSET:
            body["reasoning_effort"] = reasoning_effort
        if context_window_tokens is not _UNSET:
            body["context_window_tokens"] = context_window_tokens
        if max_operations_per_run is not _UNSET:
            body["max_operations_per_run"] = max_operations_per_run
        if event_id is not None:
            body["event_id"] = event_id
        return cast(
            SessionResource,
            await self._request("PATCH", self.session_url(session_id) + "/config", body=body),
        )

    async def fork(
        self,
        *,
        session_id: str,
        target_session_id: str | None = None,
        up_to_sequence: int | None = None,
        metadata: dict[str, Json] | None = None,
        request_id: str | None = None,
    ) -> SessionResource:
        body: dict[str, object] = {}
        if target_session_id is not None:
            body["target_session_id"] = target_session_id
        if up_to_sequence is not None:
            body["up_to_sequence"] = up_to_sequence
        if metadata is not None:
            body["metadata"] = metadata
        if request_id is not None:
            body["request_id"] = request_id
        return cast(
            SessionResource,
            await self._request("POST", self.session_url(session_id) + "/fork", body=body),
        )

    async def _request(self, method: str, url: str, *, body=None, schema=SESSION_SCHEMA):
        headers = {"Authorization": f"Bearer {self._token}"} if self._token else {}
        async with (
            ClientSession(timeout=ClientTimeout(total=None, sock_connect=30)) as client,
            client.request(
                method,
                URL(url, encoded=True),
                json=body,
                headers=headers,
                allow_redirects=False,
            ) as response,
        ):
            payload = load_json(await response.text())
            if response.status >= 400:
                error = payload.get("error") if isinstance(payload, dict) else None
                _reject(error, f"HTTP {response.status}")
            if response.status not in {200, 201}:
                raise ServiceError(f"Unexpected HTTP status: {response.status}")
            Draft202012Validator(schema).validate(payload)
            return payload

    @asynccontextmanager
    async def _ws_connect(self, url: str):
        trace = TraceConfig()
        trace.on_request_redirect.append(_deny_redirect)
        async with (
            ClientSession(
                timeout=ClientTimeout(total=None, sock_connect=30), trace_configs=[trace]
            ) as client,
            client.ws_connect(URL(url, encoded=True)) as ws,
        ):
            await ws.send_json({"type": "authenticate", "token": self._token})
            yield ws

    @asynccontextmanager
    async def events(
        self,
        *,
        session_id: str,
        on_ephemeral: Callable[[EphemeralUpdateItem], None] | None = None,
    ) -> AsyncIterator[AsyncIterator[HistoryItem]]:
        """Establish a live subscription before yielding; callers own history catch-up and state."""
        async with self._ws_connect(self.session_url(session_id) + "/events") as ws:
            initial = _frame(await ws.receive())
            position = initial.get("cursor")
            if initial.get("type") != "checkpoint" or type(position) is not int or position < -1:
                raise ServiceError("WebSocket subscription requires an initial checkpoint")

            async def read_events() -> AsyncGenerator[HistoryItem]:
                cursor = position
                async for message in ws:
                    frame = _frame(message)
                    if frame.get("type") == "event":
                        item = frame.get("item")
                        Draft202012Validator(HISTORY_ITEM_SCHEMA).validate(item)
                        event = cast(HistoryItem, item)
                        if event["index"] != cursor + 1:
                            raise ServiceError("WebSocket history is not contiguous")
                        cursor = event["index"]
                        yield event
                    elif frame.get("type") == "checkpoint":
                        if type(frame.get("cursor")) is not int or frame["cursor"] != cursor:
                            raise ServiceError("WebSocket checkpoint skips history")
                    elif frame.get("type") == "ephemeral":
                        if set(frame) != {"type", "item"}:
                            raise ServiceError("Malformed WebSocket ephemeral envelope")
                        raw_item = frame.get("item")
                        Draft202012Validator(EPHEMERAL_UPDATE_SCHEMA).validate(raw_item)
                        ephemeral = cast(EphemeralUpdateItem, raw_item)
                        if ephemeral["session_id"] != session_id:
                            raise ServiceError(
                                "WebSocket ephemeral update belongs to another Session"
                            )
                        if on_ephemeral is not None:
                            on_ephemeral(ephemeral)
                    else:
                        raise ServiceError("Unknown WebSocket envelope")
                if ws.close_code not in {1000, 1001}:
                    raise ServiceError(f"WebSocket closed unexpectedly: {ws.close_code}")

            async with aclosing(read_events()) as stream:
                yield stream

    @asynccontextmanager
    async def runtime_events(self) -> AsyncIterator[AsyncIterator[RuntimeObservationItem]]:
        """Establish a live Runtime observation subscription before yielding."""
        async with self._ws_connect(self._api_url + "/events") as ws:
            initial = _frame(await ws.receive())
            if initial != {"type": "ready"}:
                raise ServiceError("WebSocket runtime subscription requires an initial ready frame")

            async def read_observations() -> AsyncGenerator[RuntimeObservationItem]:
                async for message in ws:
                    frame = _frame(message)
                    if frame.get("type") == "observation":
                        if set(frame) != {"type", "item"}:
                            raise ServiceError("Malformed WebSocket observation envelope")
                        raw_item = frame.get("item")
                        Draft202012Validator(RUNTIME_OBSERVATION_ITEM_SCHEMA).validate(raw_item)
                        observation = cast(RuntimeObservationItem, raw_item)
                        if observation["summary"]["session_id"] != observation["session_id"]:
                            raise ServiceError(
                                "WebSocket runtime observation session_id does not match summary"
                            )
                        yield observation
                    else:
                        raise ServiceError("Unknown WebSocket envelope")
                if ws.close_code not in {1000, 1001}:
                    raise ServiceError(f"WebSocket closed unexpectedly: {ws.close_code}")

            async with aclosing(read_observations()) as stream:
                yield stream

    async def create(
        self,
        *,
        session_id: str,
        model: str,
        **overrides: Unpack[SessionOverrides],
    ) -> SessionResource:
        return cast(
            SessionResource,
            await self._request(
                "POST",
                self._root,
                body={
                    "session_id": session_id,
                    "model": model,
                    **overrides,
                },
            ),
        )

    async def update_metadata(
        self,
        *,
        session_id: str,
        metadata: dict[str, Json],
        event_id: str | None = None,
    ) -> SessionSummary:
        body: dict[str, Json] = {"metadata": metadata}
        if event_id is not None:
            body["event_id"] = event_id
        return cast(
            SessionSummary,
            await self._request(
                "PATCH",
                self.session_url(session_id) + "/metadata",
                body=body,
                schema=SESSION_SUMMARY_SCHEMA,
            ),
        )

    async def rename(
        self,
        *,
        session_id: str,
        title: str,
        event_id: str | None = None,
    ) -> SessionSummary:
        body: dict[str, Json] = {"title": title}
        if event_id is not None:
            body["event_id"] = event_id
        return cast(
            SessionSummary,
            await self._request(
                "PATCH",
                self.session_url(session_id) + "/title",
                body=body,
                schema=SESSION_SUMMARY_SCHEMA,
            ),
        )

    async def archive(
        self,
        *,
        session_id: str,
        event_id: str | None = None,
    ) -> SessionSummary:
        body: dict[str, Json] = {} if event_id is None else {"event_id": event_id}
        return cast(
            SessionSummary,
            await self._request(
                "POST",
                self.session_url(session_id) + "/archive",
                body=body,
                schema=SESSION_SUMMARY_SCHEMA,
            ),
        )

    async def unarchive(
        self,
        *,
        session_id: str,
        event_id: str | None = None,
    ) -> SessionSummary:
        body: dict[str, Json] = {} if event_id is None else {"event_id": event_id}
        return cast(
            SessionSummary,
            await self._request(
                "POST",
                self.session_url(session_id) + "/unarchive",
                body=body,
                schema=SESSION_SUMMARY_SCHEMA,
            ),
        )

    async def send(
        self,
        *,
        session_id: str,
        content: str,
        input_id: str | None = None,
    ) -> InputReceipt:
        return cast(
            InputReceipt,
            await self._request(
                "POST",
                self.session_url(session_id) + "/messages",
                body={"content": content, "input_id": input_id},
                schema=INPUT_RECEIPT_SCHEMA,
            ),
        )

    async def resume(self, *, session_id: str, input_id: str | None = None) -> InputReceipt:
        return cast(
            InputReceipt,
            await self._request(
                "POST",
                self.session_url(session_id) + "/continuations",
                body={} if input_id is None else {"input_id": input_id},
                schema=INPUT_RECEIPT_SCHEMA,
            ),
        )

    async def cancel(self, *, session_id: str, reason: str | None = None) -> CancelSessionResult:
        return cast(
            CancelSessionResult,
            await self._request(
                "POST",
                self.session_url(session_id) + "/cancel",
                body={} if reason is None else {"reason": reason},
                schema=CANCEL_SESSION_RESULT_SCHEMA,
            ),
        )

    async def status(self, *, session_id: str) -> SessionResource:
        return cast(SessionResource, await self._request("GET", self.session_url(session_id)))

    async def history(self, *, session_id: str) -> list[HistoryItem]:
        return cast(
            list[HistoryItem],
            await self._request(
                "GET",
                self.session_url(session_id) + "/history",
                schema=HISTORY_SCHEMA,
            ),
        )

    async def submit_event(self, *, session_id: str, event: dict[str, Json]) -> InputReceipt:
        return cast(
            InputReceipt,
            await self._request(
                "POST",
                self.session_url(session_id) + "/events",
                body={"event": event},
                schema=INPUT_RECEIPT_SCHEMA,
            ),
        )

    async def submit_external_event(
        self,
        *,
        session_id: str,
        source: str,
        name: str,
        value: Json,
        event_id: str | None = None,
        causation_id: str | None = None,
        correlation_id: str | None = None,
    ) -> InputReceipt:
        body: dict[str, Json] = {"source": source, "name": name, "value": value}
        if event_id is not None:
            body["event_id"] = event_id
        if causation_id is not None:
            body["causation_id"] = causation_id
        if correlation_id is not None:
            body["correlation_id"] = correlation_id
        return cast(
            InputReceipt,
            await self._request(
                "POST",
                self.session_url(session_id) + "/events/external",
                body=body,
                schema=INPUT_RECEIPT_SCHEMA,
            ),
        )

    async def submit_tool_result(
        self,
        *,
        session_id: str,
        call_id: str,
        result: Json,
        outcome: Outcome = "succeeded",
    ) -> InputReceipt:
        return cast(
            InputReceipt,
            await self._request(
                "POST",
                self.session_url(session_id) + f"/calls/{_segment(call_id)}/receipts",
                body={"outcome": outcome, "result": result},
                schema=INPUT_RECEIPT_SCHEMA,
            ),
        )

    def _trigger_url(
        self, trigger_id: str | None = None, *, query: dict[str, str] | None = None
    ) -> str:
        base = f"{self._api_url}/triggers"
        if trigger_id is not None:
            base = f"{base}/{_segment(trigger_id)}"
        if query:
            return f"{base}?{urlencode(query)}"
        return base

    async def list_triggers(
        self,
        *,
        namespace: str | None = None,
        session_id: str | None = None,
        kind: TriggerKind | None = None,
        status: TriggerStatus | None = None,
    ) -> list[TriggerResource]:
        query: dict[str, str] = {}
        if namespace is not None:
            query["namespace"] = namespace
        if session_id is not None:
            query["session_id"] = session_id
        if kind is not None:
            query["kind"] = kind
        if status is not None:
            query["status"] = status
        return cast(
            list[TriggerResource],
            await self._request("GET", self._trigger_url(query=query), schema=TRIGGERS_SCHEMA),
        )

    async def create_trigger(
        self,
        *,
        session_id: str,
        kind: TriggerKind,
        name: str,
        trigger_id: str | None = None,
        namespace: str | None = None,
        event_name: str | None = None,
        payload: Json = None,
        cron: str | None = None,
        timezone: str = "UTC",
        interval_seconds: float | None = None,
        run_at: str | None = None,
        misfire_policy: MisfirePolicy = "fire_once",
        webhook_secret: str | None = None,
        signature_header: str = "X-DuraAgent-Signature",
    ) -> TriggerResource:
        body: dict[str, Json] = {
            "session_id": session_id,
            "kind": kind,
            "name": name,
            "timezone": timezone,
            "misfire_policy": misfire_policy,
            "signature_header": signature_header,
        }
        if trigger_id is not None:
            body["trigger_id"] = trigger_id
        if namespace is not None:
            body["namespace"] = namespace
        if event_name is not None:
            body["event_name"] = event_name
        if payload is not None:
            body["payload"] = payload
        if cron is not None:
            body["cron"] = cron
        if interval_seconds is not None:
            body["interval_seconds"] = interval_seconds
        if run_at is not None:
            body["run_at"] = run_at
        if webhook_secret is not None:
            body["webhook_secret"] = webhook_secret
        return cast(
            TriggerResource,
            await self._request("POST", self._trigger_url(), body=body, schema=TRIGGER_SCHEMA),
        )

    async def get_trigger(
        self,
        *,
        trigger_id: str,
        namespace: str | None = None,
    ) -> TriggerResource:
        query = {"namespace": namespace} if namespace is not None else None
        return cast(
            TriggerResource,
            await self._request(
                "GET", self._trigger_url(trigger_id, query=query), schema=TRIGGER_SCHEMA
            ),
        )

    async def pause_trigger(
        self,
        *,
        trigger_id: str,
        namespace: str | None = None,
    ) -> TriggerResource:
        body: dict[str, Json] = {} if namespace is None else {"namespace": namespace}
        return cast(
            TriggerResource,
            await self._request(
                "POST",
                self._trigger_url(trigger_id) + "/pause",
                body=body,
                schema=TRIGGER_SCHEMA,
            ),
        )

    async def resume_trigger(
        self,
        *,
        trigger_id: str,
        namespace: str | None = None,
    ) -> TriggerResource:
        body: dict[str, Json] = {} if namespace is None else {"namespace": namespace}
        return cast(
            TriggerResource,
            await self._request(
                "POST",
                self._trigger_url(trigger_id) + "/resume",
                body=body,
                schema=TRIGGER_SCHEMA,
            ),
        )

    async def delete_trigger(
        self,
        *,
        trigger_id: str,
        namespace: str | None = None,
    ) -> DeleteTriggerResult:
        query = {"namespace": namespace} if namespace is not None else None
        return cast(
            DeleteTriggerResult,
            await self._request(
                "DELETE",
                self._trigger_url(trigger_id, query=query),
                schema=DELETE_TRIGGER_SCHEMA,
            ),
        )

    async def list_extensions(self) -> list[ExtensionResource]:
        payload = cast(
            dict[str, list[ExtensionResource]],
            await self._request("GET", f"{self._api_url}/extensions", schema=EXTENSIONS_SCHEMA),
        )
        return payload["extensions"]

    async def update_extension(
        self,
        *,
        extension_id: str,
        enabled: bool | None = None,
        config: dict[str, Json] | None = None,
    ) -> UpdateExtensionResult:
        body: dict[str, Json] = {}
        if enabled is not None:
            body["enabled"] = enabled
        if config is not None:
            body["config"] = config
        return cast(
            UpdateExtensionResult,
            await self._request(
                "PATCH",
                f"{self._api_url}/extensions/{_segment(extension_id)}",
                body=body,
                schema=UPDATE_EXTENSION_RESULT_SCHEMA,
            ),
        )

    async def invoke_extension_action(
        self,
        *,
        extension_id: str,
        action: str,
        arguments: dict[str, Json] | None = None,
    ) -> InvokeExtensionActionResult:
        body: dict[str, Json] = {} if arguments is None else {"arguments": arguments}
        return cast(
            InvokeExtensionActionResult,
            await self._request(
                "POST",
                f"{self._api_url}/extensions/{_segment(extension_id)}/actions/{_segment(action)}",
                body=body,
                schema=INVOKE_EXTENSION_ACTION_RESULT_SCHEMA,
            ),
        )

    async def update_binding(
        self,
        *,
        session_id: str,
        extension_config: dict[str, dict[str, Json]],
        event_id: str | None = None,
    ) -> SessionResource:
        body: dict[str, Json] = {"extension_config": cast(dict[str, Json], extension_config)}
        if event_id is not None:
            body["event_id"] = event_id
        return cast(
            SessionResource,
            await self._request(
                "PATCH",
                self.session_url(session_id) + "/binding",
                body=body,
                schema=SESSION_SCHEMA,
            ),
        )

    async def update_pending_input(
        self,
        *,
        session_id: str,
        event_id: str,
        content: str,
    ) -> PendingInputUpdatedResult:
        return cast(
            PendingInputUpdatedResult,
            await self._request(
                "PATCH",
                self.session_url(session_id) + f"/inbox/{_segment(event_id)}",
                body={"content": content},
                schema=PENDING_INPUT_UPDATED_SCHEMA,
            ),
        )

    async def delete_pending_input(
        self,
        *,
        session_id: str,
        event_id: str,
    ) -> PendingInputDeletedResult:
        return cast(
            PendingInputDeletedResult,
            await self._request(
                "DELETE",
                self.session_url(session_id) + f"/inbox/{_segment(event_id)}",
                schema=PENDING_INPUT_DELETED_SCHEMA,
            ),
        )
