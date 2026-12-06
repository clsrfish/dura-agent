"""Service application boundary translating requests into Harness operations."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections import deque
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import aclosing, asynccontextmanager, contextmanager, suppress
from copy import deepcopy
from dataclasses import replace
from functools import wraps
from types import CoroutineType
from typing import Any, Unpack, cast, get_args

from duraagent.harness.codec import decode_event, encode_event
from duraagent.harness.domain import (
    ContentBlock,
    ExternalInputEvent,
    ResumeRequestedEvent,
    ToolResponse,
    UserInputEvent,
)
from duraagent.harness.domain._validation import finite_json, nonblank
from duraagent.harness.domain.events import (
    CallStartedEvent,
    Event,
    ModelResultEvent,
    ToolResultEvent,
    new_id,
)
from duraagent.harness.runtime import (
    EphemeralUpdate,
    InputAlreadyConsumedError,
    InputRejectedError,
    InvalidForkBoundaryError,
    PendingInputNotFoundError,
    RunLeaseLostError,
    Runtime,
    RuntimeNotification,
    SessionAlreadyExistsError,
    SessionBindingError,
    SessionConfigurationError,
    SessionNotFoundError,
)
from duraagent.harness.runtime import SessionSummary as HarnessSessionSummary
from duraagent.services.protocol.contracts import (
    CancelSessionResult,
    ContentBlockInput,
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
    SessionUsageMetrics,
    TriggerKind,
    TriggerResource,
    TriggerStatus,
    UpdateExtensionResult,
    WebhookDeliveryResult,
)

from .extensions import ExtensionCatalog
from .triggers import TriggerManager

logger = logging.getLogger(__name__)
_RUNTIME_OBSERVATION_BUFFER_MAX = 256
_UNSET: object = object()


def _parse_bool_flag(value: bool | str, *, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1"}:
            return True
        if normalized in {"false", "0"}:
            return False
    raise ValueError(f"{name} must be a boolean")


def _operation[**P, R](
    method: Callable[P, Awaitable[R]],
) -> Callable[P, CoroutineType[Any, Any, R]]:
    @wraps(method)
    async def execute(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return await method(*args, **kwargs)
        except SessionNotFoundError as error:
            raise RequestError(code="session_not_found", message=str(error)) from error
        except SessionAlreadyExistsError as error:
            raise RequestError(code="session_exists", message=str(error)) from error
        except SessionBindingError as error:
            raise RequestError(code="binding_mismatch", message=str(error)) from error
        except SessionConfigurationError as error:
            raise RequestError(code="invalid_request", message=str(error)) from error
        except InvalidForkBoundaryError as error:
            raise RequestError(code="invalid_request", message=str(error)) from error
        except InputRejectedError as error:
            raise RequestError(code="invalid_request", message=str(error)) from error
        except PendingInputNotFoundError as error:
            raise RequestError(code="pending_input_not_found", message=str(error)) from error
        except InputAlreadyConsumedError as error:
            raise RequestError(code="input_already_consumed", message=str(error)) from error
        except RunLeaseLostError as error:
            raise RequestError(code="execution_conflict", message=str(error)) from error

    return execute


@contextmanager
def _request_values() -> Iterator[None]:
    try:
        yield
    except ValueError as error:
        raise RequestError(code="invalid_request", message=str(error)) from error


def _event(event: Event) -> dict[str, Json]:
    value = json.loads(encode_event(event))
    if not isinstance(value, dict):
        raise TypeError("An Event encoding must be a JSON object")
    return value


def _summary(summary: HarnessSessionSummary) -> SessionSummary:
    return {
        "session_id": summary.session_id,
        "model": summary.model,
        "metadata": deepcopy(summary.metadata),
        "execution_state": summary.execution_state,
        "waiting_call_count": summary.waiting_call_count,
        "pending_input_count": summary.pending_input_count,
        "last_wake_source": summary.last_wake_source,
        "needs_attention": summary.needs_attention,
        "can_resume": summary.can_resume,
        "created_at": summary.created_at.isoformat(),
        "updated_at": summary.updated_at.isoformat(),
    }


class RuntimeEndpoint:
    """Expose a host-owned Runtime without exposing its objects to clients."""

    def __init__(
        self,
        runtime: Runtime,
        *,
        triggers: TriggerManager | None = None,
        extensions: ExtensionCatalog | None = None,
    ):
        self._runtime = runtime
        self._triggers = triggers
        self._extensions = extensions
        self._ready = False
        self._draining = False

    def _extension_catalog(self) -> ExtensionCatalog:
        if self._extensions is None:
            self._extensions = ExtensionCatalog.from_runtime(self._runtime)
        return self._extensions

    def mark_ready(self) -> None:
        self._ready = True
        self._draining = False

    def mark_draining(self) -> None:
        self._draining = True
        self._ready = False

    def health(self) -> dict[str, Json]:
        return {
            "status": "ok",
            "ready": self._ready and not self._draining,
        }

    def ready(self) -> tuple[bool, dict[str, Json]]:
        if self._draining:
            return False, {"status": "not_ready", "reason": "draining"}
        if not self._ready:
            return False, {"status": "not_ready", "reason": "starting"}
        return True, {"status": "ready"}

    def _require_triggers(self) -> TriggerManager:
        if self._triggers is None:
            raise RequestError(
                code="invalid_request",
                message="Trigger extension is not enabled on this Service",
            )
        return self._triggers

    @contextmanager
    def _trigger_errors(self) -> Iterator[None]:
        try:
            yield
        except RequestError:
            raise
        except Exception as error:
            code = getattr(error, "trigger_error_code", None)
            if isinstance(code, str) and code in get_args(RequestErrorCode.__value__):
                raise RequestError(code=cast(RequestErrorCode, code), message=str(error)) from error
            raise

    @_operation
    async def sessions(
        self,
        *,
        include_archived: bool | str = False,
        query: str | None = None,
    ) -> list[SessionSummary]:
        with _request_values():
            parsed_include_archived = _parse_bool_flag(include_archived, name="include_archived")
            if query is not None and not isinstance(query, str):
                raise ValueError("query must be a string")
        return [
            _summary(summary)
            for summary in await self._runtime.list_session_summaries(
                include_archived=parsed_include_archived,
                query=query,
            )
        ]

    @_operation
    async def models(self) -> list[ModelResource]:
        result: list[ModelResource] = []
        for model in await self._runtime.models():
            resource: ModelResource = {
                "name": model.name,
                "provider_id": model.provider_id,
                "provider_type": model.provider_type,
                "vendor": model.vendor,
                "model_id": model.model_id,
            }
            if model.display_name is not None:
                resource["display_name"] = model.display_name
            if model.reasoning_efforts is not None:
                resource["reasoning_efforts"] = list(model.reasoning_efforts)
            if model.max_context_window_tokens is not None:
                resource["max_context_window_tokens"] = model.max_context_window_tokens
            if model.max_output_tokens is not None:
                resource["max_output_tokens"] = model.max_output_tokens
            result.append(resource)
        return result

    @_operation
    async def list_extensions(self) -> dict[str, list[ExtensionResource]]:
        return {"extensions": self._extension_catalog().list()}

    @_operation
    async def update_extension(
        self,
        *,
        extension_id: str,
        enabled: bool | None = None,
        config: dict[str, Json] | None = None,
    ) -> UpdateExtensionResult:
        with _request_values():
            nonblank(extension_id, "extension_id")
        return self._extension_catalog().update(
            extension_id,
            enabled=enabled,
            config=config,
        )

    @_operation
    async def invoke_extension_action(
        self,
        *,
        extension_id: str,
        action: str,
        arguments: dict[str, Json] | None = None,
    ) -> InvokeExtensionActionResult:
        with _request_values():
            nonblank(extension_id, "extension_id")
            nonblank(action, "action")
        return await self._extension_catalog().invoke_action(
            extension_id,
            action,
            arguments=arguments,
        )

    @_operation
    async def create(
        self,
        *,
        session_id: str,
        model: str,
        **overrides: Unpack[SessionOverrides],
    ) -> SessionResource:
        with _request_values():
            nonblank(session_id, "session_id")
            if not overrides.keys() <= SessionOverrides.__optional_keys__:
                raise ValueError("Unknown Session configuration fields")
            if "extension_config" in overrides and not isinstance(
                overrides["extension_config"], dict
            ):
                raise ValueError("Extension configuration must be a JSON object")
            if "metadata" in overrides:
                if not isinstance(overrides["metadata"], dict):
                    raise ValueError("Session metadata must be a JSON object")
                finite_json(overrides["metadata"])
            defaults = self._runtime.defaults
            choices = replace(
                defaults,
                model=replace(
                    defaults.model,
                    name=model,
                    **{
                        key: value
                        for key, value in overrides.items()
                        if key in {"reasoning_effort", "context_window_tokens"}
                    },
                ),
                **{
                    key: value
                    for key, value in overrides.items()
                    if key in {"max_operations_per_run", "tools"}
                },
            )
        await self._runtime.create_session(
            session_id=session_id,
            metadata=overrides.get("metadata"),
            config=choices,
            extension_config=overrides.get("extension_config"),
            exist_ok=False,
        )
        return await self._snapshot(session_id)

    @_operation
    async def fork(
        self,
        *,
        session_id: str,
        target_session_id: str | None = None,
        up_to_sequence: int | None = None,
        metadata: dict[str, Json] | None = None,
        request_id: str | None = None,
    ) -> SessionResource:
        with _request_values():
            nonblank(session_id, "session_id")
            if target_session_id is not None:
                nonblank(target_session_id, "target_session_id")
            if request_id is not None:
                nonblank(request_id, "request_id")
            if up_to_sequence is not None and (
                type(up_to_sequence) is not int or up_to_sequence < 0
            ):
                raise ValueError("up_to_sequence must be a nonnegative integer")
            if metadata is not None:
                if not isinstance(metadata, dict):
                    raise ValueError("Session metadata must be a JSON object")
                finite_json(metadata)
        forked = await self._runtime.fork_session(
            session_id,
            up_to_sequence=up_to_sequence,
            target_session_id=target_session_id,
            metadata=metadata,
            request_id=request_id,
        )
        return await self._snapshot(forked.session_id)

    @_operation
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
        with _request_values():
            nonblank(session_id, "session_id")
            if event_id is not None:
                nonblank(event_id, "event_id")
            kwargs: dict[str, Any] = {"session_id": session_id, "event_id": event_id}
            if model is not _UNSET:
                kwargs["model"] = model
            if reasoning_effort is not _UNSET:
                kwargs["reasoning_effort"] = reasoning_effort
            if context_window_tokens is not _UNSET:
                kwargs["context_window_tokens"] = context_window_tokens
            if max_operations_per_run is not _UNSET:
                kwargs["max_operations_per_run"] = max_operations_per_run
            await self._runtime.update_session_config(**kwargs)
        return await self._snapshot(session_id)

    @_operation
    async def update_binding(
        self,
        *,
        session_id: str,
        extension_config: dict[str, dict[str, Json]] | None = None,
        event_id: str | None = None,
    ) -> SessionResource:
        with _request_values():
            nonblank(session_id, "session_id")
            if event_id is not None:
                nonblank(event_id, "event_id")
            if extension_config is not None:
                if not isinstance(extension_config, dict):
                    raise ValueError("extension_config must be a JSON object")
                finite_json(extension_config)
            await self._runtime.update_session_binding(
                session_id=session_id,
                extension_config=extension_config,
                event_id=event_id,
            )
        return await self._snapshot(session_id)

    @_operation
    async def update_metadata(
        self,
        *,
        session_id: str,
        metadata: dict[str, Json],
        event_id: str | None = None,
    ) -> SessionSummary:
        with _request_values():
            nonblank(session_id, "session_id")
            if not isinstance(metadata, dict):
                raise ValueError("Session metadata must be a JSON object")
            finite_json(metadata)
            if event_id is not None:
                nonblank(event_id, "event_id")
            await self._runtime.update_session_metadata(
                session_id,
                metadata,
                event_id=event_id,
            )
        return _summary(await self._runtime.summarize_session(session_id=session_id))

    @_operation
    async def rename(
        self,
        *,
        session_id: str,
        title: str,
        event_id: str | None = None,
    ) -> SessionSummary:
        with _request_values():
            nonblank(session_id, "session_id")
            nonblank(title, "title")
            if event_id is not None:
                nonblank(event_id, "event_id")
            await self._runtime.rename_session(
                session_id=session_id,
                title=title,
                event_id=event_id,
            )
        return _summary(await self._runtime.summarize_session(session_id=session_id))

    @_operation
    async def archive(
        self,
        *,
        session_id: str,
        event_id: str | None = None,
    ) -> SessionSummary:
        with _request_values():
            nonblank(session_id, "session_id")
            if event_id is not None:
                nonblank(event_id, "event_id")
            await self._runtime.archive_session(
                session_id=session_id,
                event_id=event_id,
            )
        return _summary(await self._runtime.summarize_session(session_id=session_id))

    @_operation
    async def unarchive(
        self,
        *,
        session_id: str,
        event_id: str | None = None,
    ) -> SessionSummary:
        with _request_values():
            nonblank(session_id, "session_id")
            if event_id is not None:
                nonblank(event_id, "event_id")
            await self._runtime.unarchive_session(
                session_id=session_id,
                event_id=event_id,
            )
        return _summary(await self._runtime.summarize_session(session_id=session_id))

    @_operation
    async def send(
        self,
        *,
        session_id: str,
        content: str,
        input_id: str | None = None,
        content_blocks: list[ContentBlockInput] | None = None,
    ) -> InputReceipt:
        with _request_values():
            blocks = tuple(
                ContentBlock(
                    type=block["type"],
                    text=block.get("text"),
                    media_type=block.get("media_type"),
                    data=block.get("data"),
                    name=block.get("name"),
                )
                for block in (content_blocks or ())
            )
            message = UserInputEvent(
                session_id=session_id,
                content=content,
                content_blocks=blocks,
                event_id=new_id() if input_id is None else input_id,
            )
        receipt = await self._admit(message)
        if receipt["created"] and self._runtime.has_title_generator:
            try:
                await self._runtime.maybe_auto_title(session_id=session_id, event=message)
            except Exception:
                logger.warning("Auto-title failed for Session %s", session_id, exc_info=True)
        return receipt

    @_operation
    async def update_pending_input(
        self,
        *,
        session_id: str,
        event_id: str,
        content: str,
        content_blocks: list[ContentBlockInput] | None = None,
    ) -> PendingInputUpdatedResult:
        with _request_values():
            nonblank(session_id, "session_id")
            nonblank(event_id, "event_id")
            blocks = (
                None
                if content_blocks is None
                else tuple(
                    ContentBlock(
                        type=block["type"],
                        text=block.get("text"),
                        media_type=block.get("media_type"),
                        data=block.get("data"),
                        name=block.get("name"),
                    )
                    for block in content_blocks
                )
            )
        updated = await self._runtime.update_pending_input(
            session_id=session_id,
            event_id=event_id,
            content=content,
            content_blocks=blocks,
        )
        assert isinstance(updated, UserInputEvent)
        return {
            "session_id": session_id,
            "event_id": updated.event_id,
            "content": updated.content,
        }

    @_operation
    async def delete_pending_input(
        self,
        *,
        session_id: str,
        event_id: str,
    ) -> PendingInputDeletedResult:
        with _request_values():
            nonblank(session_id, "session_id")
            nonblank(event_id, "event_id")
        deleted = await self._runtime.delete_pending_input(
            session_id=session_id,
            event_id=event_id,
        )
        return {
            "session_id": session_id,
            "event_id": deleted.event_id,
            "deleted": True,
        }

    @_operation
    async def resume(self, *, session_id: str, input_id: str | None = None) -> InputReceipt:
        with _request_values():
            event = ResumeRequestedEvent(
                session_id=session_id, event_id=new_id() if input_id is None else input_id
            )
        return await self._admit(event)

    @_operation
    async def status(self, *, session_id: str) -> SessionResource:
        with _request_values():
            nonblank(session_id, "session_id")
        return await self._snapshot(session_id)

    @_operation
    async def history(self, *, session_id: str) -> list[HistoryItem]:
        with _request_values():
            nonblank(session_id, "session_id")
        entries = await self._runtime.store.read_history(session_id=session_id)
        if not entries:
            raise RequestError(code="session_not_found", message=f"Unknown Session: {session_id}")
        return [
            {
                "index": entry.index,
                "recorded_at": entry.recorded_at.isoformat(),
                "event": _event(entry.event),
            }
            for entry in entries
        ]

    @_operation
    async def submit_event(
        self,
        *,
        session_id: str,
        event: dict[str, Json],
    ) -> InputReceipt:
        with _request_values():
            incoming = decode_event(json.dumps(event, allow_nan=False))
            if incoming.session_id != session_id:
                raise ValueError("Event belongs to another Session")
        return await self._admit(incoming)

    @_operation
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
        with _request_values():
            event = ExternalInputEvent(
                session_id=session_id,
                source=source,
                name=name,
                value=value,
                event_id=new_id() if event_id is None else event_id,
                causation_id=causation_id,
                correlation_id=correlation_id,
            )
        return await self._admit(event)

    @_operation
    async def submit_tool_result(
        self,
        *,
        session_id: str,
        call_id: str,
        result: Json,
        outcome: Outcome = "succeeded",
    ) -> InputReceipt:
        with _request_values():
            response = ToolResponse(
                session_id=session_id,
                call_id=call_id,
                result=result,
                outcome=outcome,
            )
        try:
            admission = await self._runtime.submit_response(
                session_id=session_id,
                response=response,
            )
        except InputRejectedError as error:
            raise RequestError(code="invalid_request", message=str(error)) from error
        return {
            "session_id": session_id,
            "created": admission.created,
            "event_id": admission.response_id,
        }

    @_operation
    async def cancel(
        self,
        *,
        session_id: str,
        reason: str | None = None,
    ) -> CancelSessionResult:
        with _request_values():
            result = await self._runtime.cancel_session(
                session_id=session_id,
                reason="Cancelled by user" if reason is None else reason,
            )
        return {
            "session_id": result.session_id,
            "cancelled": result.cancelled,
            "execution_state": result.execution_state,
            "event_id": result.event_id,
        }

    @_operation
    async def list_triggers(
        self,
        *,
        namespace: str | None = None,
        session_id: str | None = None,
        kind: TriggerKind | None = None,
        status: TriggerStatus | None = None,
    ) -> list[TriggerResource]:
        manager = self._require_triggers()
        with self._trigger_errors(), _request_values():
            items = manager.list_triggers(
                namespace=namespace,
                session_id=session_id,
                kind=kind,
                status=status,
            )
        return cast(list[TriggerResource], items)

    @_operation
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
        manager = self._require_triggers()
        with self._trigger_errors(), _request_values():
            resource = manager.register_trigger(
                session_id=session_id,
                kind=kind,
                name=name,
                trigger_id=trigger_id,
                namespace=namespace,
                event_name=event_name,
                payload=payload,
                cron=cron,
                timezone=timezone,
                interval_seconds=interval_seconds,
                run_at=run_at,
                misfire_policy=misfire_policy,
                webhook_secret=webhook_secret,
                signature_header=signature_header,
            )
        return cast(TriggerResource, resource)

    @_operation
    async def get_trigger(
        self,
        *,
        trigger_id: str,
        namespace: str | None = None,
    ) -> TriggerResource:
        manager = self._require_triggers()
        with self._trigger_errors(), _request_values():
            resource = manager.get_trigger(trigger_id=trigger_id, namespace=namespace)
        return cast(TriggerResource, resource)

    @_operation
    async def pause_trigger(
        self,
        *,
        trigger_id: str,
        namespace: str | None = None,
    ) -> TriggerResource:
        manager = self._require_triggers()
        with self._trigger_errors(), _request_values():
            resource = manager.pause_trigger(trigger_id=trigger_id, namespace=namespace)
        return cast(TriggerResource, resource)

    @_operation
    async def resume_trigger(
        self,
        *,
        trigger_id: str,
        namespace: str | None = None,
    ) -> TriggerResource:
        manager = self._require_triggers()
        with self._trigger_errors(), _request_values():
            resource = manager.resume_trigger(trigger_id=trigger_id, namespace=namespace)
        return cast(TriggerResource, resource)

    @_operation
    async def delete_trigger(
        self,
        *,
        trigger_id: str,
        namespace: str | None = None,
    ) -> DeleteTriggerResult:
        manager = self._require_triggers()
        with self._trigger_errors(), _request_values():
            deleted = manager.delete_trigger(trigger_id=trigger_id, namespace=namespace)
        if not deleted:
            raise RequestError(code="trigger_not_found", message=f"Unknown trigger: {trigger_id}")
        return {"trigger_id": trigger_id, "deleted": True}

    @_operation
    async def deliver_webhook(
        self,
        *,
        trigger_id: str,
        raw_body: bytes,
        headers: Mapping[str, str],
        idempotency_key: str | None = None,
        namespace: str | None = None,
    ) -> WebhookDeliveryResult:
        manager = self._require_triggers()
        with self._trigger_errors(), _request_values():
            result = await manager.deliver_webhook(
                trigger_id=trigger_id,
                raw_body=raw_body,
                headers=headers,
                idempotency_key=idempotency_key,
                namespace=namespace,
            )
        return cast(WebhookDeliveryResult, result)

    def subscribe_ephemeral(
        self,
        *,
        session_id: str,
        callback: Callable[[EphemeralUpdateItem], None],
    ) -> Callable[[], None]:
        def forward(update: EphemeralUpdate) -> None:
            callback(
                {
                    "session_id": update.session_id,
                    "call_id": update.call_id,
                    "kind": update.kind,
                    "text": update.text,
                    "data": update.data,
                    "timestamp": update.timestamp.isoformat(),
                }
            )

        return self._runtime.subscribe_ephemeral(session_id, forward)

    def subscribe_runtime(
        self,
        *,
        callback: Callable[[RuntimeObservationItem], None],
    ) -> Callable[[], None]:
        def forward(notification: RuntimeNotification) -> None:
            callback(
                {
                    "kind": notification.kind,
                    "session_id": notification.session_id,
                    "summary": _summary(notification.summary),
                    "timestamp": notification.timestamp.isoformat(),
                }
            )

        return self._runtime.subscribe_runtime(forward)

    @asynccontextmanager
    async def runtime_events(self) -> AsyncIterator[AsyncIterator[RuntimeObservationItem]]:
        buffer: deque[RuntimeObservationItem] = deque(maxlen=_RUNTIME_OBSERVATION_BUFFER_MAX)
        ready = asyncio.Event()
        loop = asyncio.get_running_loop()
        loop_thread = threading.get_ident()

        def enqueue_now(item: RuntimeObservationItem) -> None:
            buffer.append(item)
            ready.set()

        def enqueue(item: RuntimeObservationItem) -> None:
            if threading.get_ident() == loop_thread:
                enqueue_now(item)
            else:
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(enqueue_now, item)

        unsubscribe = self.subscribe_runtime(callback=enqueue)
        try:

            async def read_observations() -> AsyncGenerator[RuntimeObservationItem]:
                while True:
                    while buffer:
                        yield buffer.popleft()
                    ready.clear()
                    if not buffer:
                        await ready.wait()

            async with aclosing(read_observations()) as stream:
                yield stream
        finally:
            unsubscribe()

    async def _admit(self, event: Event) -> InputReceipt:
        try:
            admission = await self._runtime.submit_event(event)
        except InputRejectedError as error:
            raise RequestError(code="invalid_request", message=str(error)) from error
        return {
            "session_id": admission.item.session_id,
            "created": admission.created,
            "event_id": admission.item.event_id,
        }

    async def _snapshot(self, session_id: str) -> SessionResource:
        session, pending = await self._runtime.inspect_state(session_id=session_id)
        entries = await self._runtime.store.read_history(session_id=session_id)
        disposition = self._runtime.inbox_disposition(session_id=session_id)
        config = session.config
        context_window_tokens = config.model.context_window_tokens
        if context_window_tokens is None:
            for model in await self._runtime.models():
                if model.name == config.model.name:
                    context_window_tokens = model.max_context_window_tokens
                    break
        usage = _compute_session_usage(entries, context_window_tokens=context_window_tokens)
        return {
            "session_id": session.session_id,
            "version": session.version,
            "config": {
                "system_prompt": config.system_prompt,
                "model": {
                    "name": config.model.name,
                    "reasoning_effort": config.model.reasoning_effort,
                    "context_window_tokens": config.model.context_window_tokens,
                },
                "max_operations_per_run": config.max_operations_per_run,
                "tools": list(config.tools) if config.tools is not None else None,
                "extension_config": {item.id: item.config for item in session.binding.extensions},
            },
            "metadata": session.metadata,
            "pending_inputs": [
                {
                    "event_id": event.event_id,
                    "type": type(event).__name__,
                    "disposition": disposition,
                }
                for event in pending
            ],
            "calls": [
                {
                    "call_id": call.request.call_id,
                    "kind": call.request.kind,
                    "status": call.status,
                    "waiting": call.waiting,
                    "request": _event(call.request),
                    "start": _event(call.start) if call.start is not None else None,
                    "result": _event(call.result) if call.result is not None else None,
                    "attempt_failure": (
                        _event(call.attempt_failure) if call.attempt_failure is not None else None
                    ),
                    "retry": _event(call.retry) if call.retry is not None else None,
                }
                for call in session.calls.values()
            ],
            "usage": usage,
        }


def _compute_session_usage(
    entries: Sequence[Any],
    *,
    context_window_tokens: int | None,
) -> SessionUsageMetrics:
    input_tokens = 0
    output_tokens = 0
    latest_input_tokens: int | None = None
    model_call_count = 0
    tool_call_count = 0
    compaction_count = 0
    call_started_at: dict[str, Any] = {}
    tool_durations_ms: dict[str, int] = {}

    for entry in entries:
        event = entry.event
        if isinstance(event, CallStartedEvent):
            call_started_at[event.call_id] = entry.recorded_at
        elif isinstance(event, ModelResultEvent):
            model_call_count += 1
            metadata = event.metadata
            if metadata is not None:
                if metadata.input_tokens is not None:
                    input_tokens += metadata.input_tokens
                    latest_input_tokens = metadata.input_tokens
                if metadata.output_tokens is not None:
                    output_tokens += metadata.output_tokens
        elif isinstance(event, ToolResultEvent):
            tool_call_count += 1
            started_at = call_started_at.get(event.call_id)
            if started_at is not None:
                delta_ms = int((entry.recorded_at - started_at).total_seconds() * 1000)
                tool_durations_ms[event.call_id] = max(0, delta_ms)
        elif isinstance(event, ExternalInputEvent) and event.name == "context_compacted":
            compaction_count += 1

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "latest_input_tokens": latest_input_tokens,
        "context_window_tokens": context_window_tokens,
        "model_call_count": model_call_count,
        "tool_call_count": tool_call_count,
        "compaction_count": compaction_count,
        "tool_durations_ms": tool_durations_ms,
    }
