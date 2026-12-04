"""Durable Scheduler and Webhook Trigger engine coordinating SQLite state and Runtime delivery."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Mapping
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from duraagent.harness.domain import ExternalInputEvent
from duraagent.harness.domain._validation import Json, finite_json, nonblank
from duraagent.harness.domain.events import new_id
from duraagent.harness.extensions.api import ToolRuntimeHandle
from duraagent.harness.runtime import current_runtime_handle

from ._cron import CronSchedule
from ._models import (
    DEFAULT_NAMESPACE,
    DEFAULT_SIGNATURE_HEADER,
    SCHEDULER_EVENT_SOURCE,
    WEBHOOK_EVENT_SOURCE,
    MisfirePolicy,
    TriggerDefinition,
    TriggerDeliveryResult,
    TriggerFireRecord,
    TriggerKind,
    TriggerPausedError,
    TriggerStatus,
    TriggerValidationError,
    WebhookSignatureError,
)
from ._signature import verify_webhook_signature
from ._store import SqliteTriggerStore

logger = logging.getLogger(__name__)

_DELIVERY_ID_HEADERS = ("x-idempotency-key", "x-github-delivery", "x-webhook-id")


def derive_trigger_event_id(namespace: str, idempotency_key: str) -> str:
    """Derive a deterministic Harness Event ID from ``(namespace, idempotency_key)``."""
    return f"trig:{uuid5(NAMESPACE_URL, f'{namespace}:{idempotency_key}').hex}"


def _parse_iso_datetime(value: datetime | str | None, label: str) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise TriggerValidationError(f"{label} must be timezone-aware")
        return value.astimezone(UTC)
    if isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip())
        except ValueError as error:
            raise TriggerValidationError(
                f"Invalid ISO-8601 datetime for {label}: {value!r}"
            ) from error
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise TriggerValidationError(f"{label} must include a timezone offset")
        return parsed.astimezone(UTC)
    raise TriggerValidationError(f"{label} must be an ISO-8601 datetime string")


def _extract_delivery_id(headers: Mapping[str, str], explicit: str | None) -> str:
    if explicit is not None and explicit.strip():
        return explicit.strip()
    lowered = {k.lower(): v for k, v in headers.items()}
    for header in _DELIVERY_ID_HEADERS:
        candidate = lowered.get(header)
        if candidate is not None and candidate.strip():
            return candidate.strip()
    return new_id()


def _parse_webhook_body(raw_body: bytes) -> Json:
    if not raw_body:
        return None
    text = raw_body.decode("utf-8", errors="replace")
    try:
        parsed = json.loads(text)
    except ValueError:
        return text
    try:
        finite_json(parsed)
    except ValueError as error:
        raise TriggerValidationError(
            "Webhook JSON payload must contain only finite values"
        ) from error
    return parsed


def compute_due_slots(
    trigger: TriggerDefinition,
    *,
    now: datetime,
    max_catch_up_fires: int = 10,
    misfire_grace_seconds: float = 60.0,
) -> tuple[tuple[datetime, ...], datetime | None, TriggerStatus]:
    """Compute due fire timestamps, next scheduled time, and resulting trigger status."""
    now_utc = now.astimezone(UTC)
    if trigger.status != "active" or trigger.next_fire_at is None:
        return (), trigger.next_fire_at, trigger.status
    due_at = trigger.next_fire_at.astimezone(UTC)
    if due_at > now_utc:
        return (), due_at, trigger.status

    lag_seconds = (now_utc - due_at).total_seconds()
    is_misfire = lag_seconds > misfire_grace_seconds

    if trigger.kind == "once":
        if trigger.misfire_policy == "skip" and is_misfire:
            return (), None, "completed"
        return (due_at,), None, "completed"

    if trigger.kind == "interval":
        assert trigger.interval_seconds is not None
        step = timedelta(seconds=trigger.interval_seconds)
        elapsed_steps = max(0, int(lag_seconds // trigger.interval_seconds))
        latest_due = due_at + step * elapsed_steps
        next_after_now = latest_due + step
        if trigger.misfire_policy == "skip" and is_misfire:
            return (), next_after_now, "active"
        if trigger.misfire_policy == "catch_up":
            count = min(elapsed_steps + 1, max_catch_up_fires)
            interval_slots = tuple(due_at + step * i for i in range(count))
            return interval_slots, next_after_now, "active"
        return (latest_due,), next_after_now, "active"

    if trigger.kind == "cron":
        assert trigger.cron is not None
        schedule = CronSchedule.parse(trigger.cron, timezone=trigger.timezone)
        next_after_now = schedule.next_fire_after(now_utc)
        if trigger.misfire_policy == "skip" and is_misfire:
            return (), next_after_now, "active"
        if trigger.misfire_policy == "catch_up":
            cron_slots: list[datetime] = [due_at]
            cursor = due_at
            while len(cron_slots) < max_catch_up_fires:
                nxt = schedule.next_fire_after(cursor)
                if nxt > now_utc:
                    break
                cron_slots.append(nxt)
                cursor = nxt
            return tuple(cron_slots), next_after_now, "active"
        # fire_once (or skip within grace): fire the due slot and advance past now.
        return (due_at,), next_after_now, "active"

    return (), None, trigger.status


class TriggerEngine:
    """Namespace-scoped durable Scheduler and Webhook Trigger engine.

    Each engine owns explicit injected storage, namespace, clock, and Runtime handle
    references with zero process-global state.
    """

    def __init__(
        self,
        *,
        store: SqliteTriggerStore,
        namespace: str = DEFAULT_NAMESPACE,
        runtime: ToolRuntimeHandle | None = None,
        now: Callable[[], datetime] | None = None,
        poll_interval_seconds: float = 0.5,
        max_catch_up_fires: int = 10,
        misfire_grace_seconds: float = 60.0,
    ) -> None:
        nonblank(namespace, "namespace")
        self._store = store
        self._namespace = namespace
        self._runtime = runtime
        self._now = now or (lambda: datetime.now(UTC))
        self._poll_interval_seconds = poll_interval_seconds
        self._max_catch_up_fires = max_catch_up_fires
        self._misfire_grace_seconds = misfire_grace_seconds
        self._poll_task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None

    @property
    def store(self) -> SqliteTriggerStore:
        return self._store

    @property
    def namespace(self) -> str:
        return self._namespace

    def bind_runtime(self, runtime: ToolRuntimeHandle) -> None:
        self._runtime = runtime

    def _resolve_namespace(self, namespace: str | None) -> str:
        if namespace is None:
            return self._namespace
        nonblank(namespace, "namespace")
        return namespace

    def _require_runtime(self) -> ToolRuntimeHandle:
        if self._runtime is None:
            raise RuntimeError("TriggerEngine is not bound to a Runtime handle")
        return self._runtime

    async def start(self) -> None:
        """Initialize durable storage, bind the active Runtime handle, and start polling."""
        self._store.initialize()
        if self._runtime is None:
            handle = current_runtime_handle()
            if handle is not None:
                self._runtime = handle
        if self._poll_task is None:
            self._stop_event = asyncio.Event()
            self._poll_task = asyncio.create_task(self._poll_loop())

    async def stop(self) -> None:
        """Stop background scheduler polling cleanly and close the SQLite handle."""
        if self._stop_event is not None:
            self._stop_event.set()
        if self._poll_task is not None:
            self._poll_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._poll_task
            self._poll_task = None
        self._stop_event = None
        self._store.close()

    async def _poll_loop(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                await self.tick()
            except Exception:
                logger.exception("Trigger scheduler tick failed in namespace %s", self._namespace)
            with suppress(TimeoutError):
                await asyncio.wait_for(
                    self._stop_event.wait(), timeout=self._poll_interval_seconds
                )

    def register_trigger(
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
        run_at: datetime | str | None = None,
        misfire_policy: MisfirePolicy = "fire_once",
        webhook_secret: str | None = None,
        signature_header: str = DEFAULT_SIGNATURE_HEADER,
    ) -> dict[str, Json]:
        """Persist a new durable trigger in the target namespace."""
        ns = self._resolve_namespace(namespace)
        self._store.initialize()
        current = self._now().astimezone(UTC)
        parsed_run_at = _parse_iso_datetime(run_at, "run_at")
        next_fire_at: datetime | None = None
        if kind == "cron":
            if cron is None:
                raise TriggerValidationError("Cron trigger requires a cron expression")
            try:
                schedule = CronSchedule.parse(cron, timezone=timezone)
            except ValueError as error:
                raise TriggerValidationError(str(error)) from error
            next_fire_at = schedule.next_fire_after(current)
        elif kind == "interval":
            if (
                interval_seconds is None
                or isinstance(interval_seconds, bool)
                or interval_seconds <= 0
            ):
                raise TriggerValidationError(
                    "Interval trigger requires positive finite interval_seconds"
                )
            next_fire_at = current + timedelta(seconds=float(interval_seconds))
        elif kind == "once":
            if parsed_run_at is None:
                raise TriggerValidationError("One-shot trigger requires run_at")
            next_fire_at = parsed_run_at
        elif kind == "webhook":
            next_fire_at = None
        else:
            raise TriggerValidationError(f"Unsupported trigger kind: {kind!r}")

        try:
            definition = TriggerDefinition(
                trigger_id=new_id() if trigger_id is None else trigger_id,
                namespace=ns,
                session_id=session_id,
                kind=kind,
                name=name,
                status="active",
                event_name=name if event_name is None else event_name,
                payload=payload,
                cron=cron,
                timezone=timezone,
                interval_seconds=float(interval_seconds) if interval_seconds is not None else None,
                run_at=parsed_run_at,
                misfire_policy=misfire_policy,
                webhook_secret=webhook_secret,
                signature_header=signature_header,
                next_fire_at=next_fire_at,
                last_fired_at=None,
                fire_count=0,
                created_at=current,
                updated_at=current,
            )
        except ValueError as error:
            raise TriggerValidationError(str(error)) from error

        stored = self._store.create_trigger(definition)
        return stored.to_resource()

    def get_trigger(
        self,
        *,
        trigger_id: str,
        namespace: str | None = None,
    ) -> dict[str, Json]:
        ns = self._resolve_namespace(namespace)
        self._store.initialize()
        return self._store.get_trigger(namespace=ns, trigger_id=trigger_id).to_resource()

    def list_triggers(
        self,
        *,
        namespace: str | None = None,
        session_id: str | None = None,
        kind: TriggerKind | None = None,
        status: TriggerStatus | None = None,
    ) -> list[dict[str, Json]]:
        ns = self._resolve_namespace(namespace)
        self._store.initialize()
        items = self._store.list_triggers(
            namespace=ns,
            session_id=session_id,
            kind=kind,
            status=status,
        )
        return [item.to_resource() for item in items]

    def pause_trigger(
        self,
        *,
        trigger_id: str,
        namespace: str | None = None,
    ) -> dict[str, Json]:
        ns = self._resolve_namespace(namespace)
        self._store.initialize()
        current = self._now().astimezone(UTC)
        existing = self._store.get_trigger(namespace=ns, trigger_id=trigger_id)
        if existing.status == "completed":
            raise TriggerValidationError("Completed trigger cannot be paused")
        updated = self._store.update_trigger_state(
            namespace=ns,
            trigger_id=trigger_id,
            status="paused",
            next_fire_at=existing.next_fire_at,
            updated_at=current,
        )
        return updated.to_resource()

    def resume_trigger(
        self,
        *,
        trigger_id: str,
        namespace: str | None = None,
    ) -> dict[str, Json]:
        ns = self._resolve_namespace(namespace)
        self._store.initialize()
        current = self._now().astimezone(UTC)
        existing = self._store.get_trigger(namespace=ns, trigger_id=trigger_id)
        if existing.status == "completed":
            raise TriggerValidationError("Completed one-shot trigger cannot be resumed")
        next_fire_at = existing.next_fire_at
        if existing.kind == "cron" and existing.cron is not None:
            if next_fire_at is None or next_fire_at <= current:
                schedule = CronSchedule.parse(existing.cron, timezone=existing.timezone)
                next_fire_at = schedule.next_fire_after(current)
        elif existing.kind == "interval" and existing.interval_seconds is not None:
            if next_fire_at is None or next_fire_at <= current:
                next_fire_at = current + timedelta(seconds=existing.interval_seconds)
        elif existing.kind == "once":
            next_fire_at = existing.run_at
        updated = self._store.update_trigger_state(
            namespace=ns,
            trigger_id=trigger_id,
            status="active",
            next_fire_at=next_fire_at,
            updated_at=current,
        )
        return updated.to_resource()

    def delete_trigger(
        self,
        *,
        trigger_id: str,
        namespace: str | None = None,
    ) -> bool:
        ns = self._resolve_namespace(namespace)
        self._store.initialize()
        return self._store.delete_trigger(namespace=ns, trigger_id=trigger_id)

    def list_fires(
        self,
        *,
        trigger_id: str | None = None,
        namespace: str | None = None,
        limit: int = 50,
    ) -> tuple[TriggerFireRecord, ...]:
        ns = self._resolve_namespace(namespace)
        self._store.initialize()
        return self._store.list_fires(namespace=ns, trigger_id=trigger_id, limit=limit)

    async def deliver_trigger_event(
        self,
        trigger: TriggerDefinition,
        *,
        source: str,
        idempotency_key: str,
        event_value: Json,
        scheduled_for: datetime | None = None,
    ) -> TriggerDeliveryResult:
        """Atomically deduplicate and submit an ``ExternalInputEvent`` to the target Session."""
        runtime = self._require_runtime()
        fired_at = self._now().astimezone(UTC)
        event_id = derive_trigger_event_id(trigger.namespace, idempotency_key)
        record = TriggerFireRecord(
            fire_id=new_id(),
            trigger_id=trigger.trigger_id,
            namespace=trigger.namespace,
            session_id=trigger.session_id,
            idempotency_key=idempotency_key,
            event_id=event_id,
            source=source,
            event_name=trigger.event_name,
            scheduled_for=scheduled_for,
            fired_at=fired_at,
            status="delivered",
        )
        claimed, existing = self._store.try_claim_fire(record)
        if not claimed:
            return TriggerDeliveryResult(
                trigger_id=trigger.trigger_id,
                namespace=trigger.namespace,
                session_id=trigger.session_id,
                event_id=existing.event_id,
                idempotency_key=idempotency_key,
                created=False,
                deduplicated=True,
                source=source,
            )

        event = ExternalInputEvent(
            session_id=trigger.session_id,
            event_id=event_id,
            source=source,
            name=trigger.event_name,
            value=event_value,
        )
        try:
            admission = await runtime.submit_event(event)
        except Exception as error:
            self._store.update_fire_status(
                namespace=trigger.namespace,
                idempotency_key=idempotency_key,
                status="failed",
                error=str(error),
            )
            raise

        return TriggerDeliveryResult(
            trigger_id=trigger.trigger_id,
            namespace=trigger.namespace,
            session_id=trigger.session_id,
            event_id=admission.item.event_id,
            idempotency_key=idempotency_key,
            created=admission.created,
            deduplicated=not admission.created,
            source=source,
        )

    async def tick(self, *, namespace: str | None = None) -> list[TriggerDeliveryResult]:
        """Evaluate due scheduled triggers in ``namespace`` and deliver their events."""
        ns = self._resolve_namespace(namespace)
        self._store.initialize()
        if self._runtime is None:
            return []
        current = self._now().astimezone(UTC)
        due = self._store.list_due_triggers(namespace=ns, now=current)
        results: list[TriggerDeliveryResult] = []
        for trigger in due:
            slots, next_fire_at, next_status = compute_due_slots(
                trigger,
                now=current,
                max_catch_up_fires=self._max_catch_up_fires,
                misfire_grace_seconds=self._misfire_grace_seconds,
            )
            delivered_count = 0
            last_fired: datetime | None = trigger.last_fired_at
            for slot in slots:
                idempotency_key = (
                    f"{SCHEDULER_EVENT_SOURCE}:{trigger.namespace}:"
                    f"{trigger.trigger_id}:{slot.isoformat()}"
                )
                event_value: dict[str, Json] = {
                    "trigger_id": trigger.trigger_id,
                    "namespace": trigger.namespace,
                    "trigger_name": trigger.name,
                    "kind": trigger.kind,
                    "scheduled_for": slot.isoformat(),
                    "fired_at": current.isoformat(),
                    "payload": trigger.payload,
                }
                try:
                    result = await self.deliver_trigger_event(
                        trigger,
                        source=SCHEDULER_EVENT_SOURCE,
                        idempotency_key=idempotency_key,
                        event_value=event_value,
                        scheduled_for=slot,
                    )
                except Exception:
                    logger.exception(
                        "Failed to fire scheduled trigger %s in namespace %s",
                        trigger.trigger_id,
                        trigger.namespace,
                    )
                    continue
                results.append(result)
                if result.created:
                    delivered_count += 1
                    last_fired = current

            self._store.update_trigger_state(
                namespace=trigger.namespace,
                trigger_id=trigger.trigger_id,
                status=next_status,
                next_fire_at=next_fire_at,
                updated_at=current,
                last_fired_at=last_fired,
                increment_fire_count=delivered_count,
            )
        return results

    async def deliver_webhook(
        self,
        *,
        trigger_id: str,
        raw_body: bytes,
        headers: Mapping[str, str],
        idempotency_key: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Json]:
        """Validate an inbound webhook signature and deliver a normalized ExternalInputEvent."""
        ns = self._resolve_namespace(namespace)
        self._store.initialize()
        trigger = self._store.get_trigger(namespace=ns, trigger_id=trigger_id)
        if trigger.kind != "webhook":
            raise TriggerValidationError(f"Trigger {trigger_id!r} is not a webhook trigger")
        if trigger.status != "active":
            raise TriggerPausedError(
                f"Webhook trigger {trigger_id!r} is {trigger.status} and cannot accept deliveries"
            )
        if trigger.webhook_secret is not None:
            valid = verify_webhook_signature(
                secret=trigger.webhook_secret,
                payload=raw_body,
                headers=headers,
                signature_header=trigger.signature_header,
            )
            if not valid:
                raise WebhookSignatureError("Invalid or missing webhook signature")

        body = _parse_webhook_body(raw_body)
        delivery_id = _extract_delivery_id(headers, idempotency_key)
        dedup_key = f"{WEBHOOK_EVENT_SOURCE}:{trigger.namespace}:{trigger.trigger_id}:{delivery_id}"
        current = self._now().astimezone(UTC)
        event_value: dict[str, Json] = {
            "trigger_id": trigger.trigger_id,
            "namespace": trigger.namespace,
            "trigger_name": trigger.name,
            "delivery_id": delivery_id,
            "received_at": current.isoformat(),
            "payload": body,
            "static_payload": trigger.payload,
        }
        result = await self.deliver_trigger_event(
            trigger,
            source=WEBHOOK_EVENT_SOURCE,
            idempotency_key=dedup_key,
            event_value=event_value,
        )
        if result.created:
            self._store.update_trigger_state(
                namespace=trigger.namespace,
                trigger_id=trigger.trigger_id,
                status=trigger.status,
                next_fire_at=trigger.next_fire_at,
                updated_at=current,
                last_fired_at=current,
                increment_fire_count=1,
            )
        return result.to_dict()


def build_trigger_engine(
    *,
    db_path: str | None = None,
    namespace: str = DEFAULT_NAMESPACE,
    poll_interval_seconds: float = 0.5,
    max_catch_up_fires: int = 10,
    misfire_grace_seconds: float = 60.0,
    runtime: ToolRuntimeHandle | None = None,
    now: Callable[[], datetime] | None = None,
) -> TriggerEngine:
    location = ":memory:" if db_path is None else db_path
    store = SqliteTriggerStore(location)
    return TriggerEngine(
        store=store,
        namespace=namespace,
        runtime=runtime,
        now=now,
        poll_interval_seconds=poll_interval_seconds,
        max_catch_up_fires=max_catch_up_fires,
        misfire_grace_seconds=misfire_grace_seconds,
    )


__all__ = [
    "Any",
    "TriggerEngine",
    "build_trigger_engine",
    "compute_due_slots",
    "derive_trigger_event_id",
]
