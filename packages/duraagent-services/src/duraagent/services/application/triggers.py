"""Application-layer port for durable Trigger and Webhook management."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from duraagent.services.protocol.contracts import (
    Json,
    MisfirePolicy,
    TriggerKind,
    TriggerStatus,
)


@runtime_checkable
class TriggerManager(Protocol):
    """Port implemented by a Trigger extension engine without coupling Service to it."""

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
        run_at: Any = None,
        misfire_policy: MisfirePolicy = "fire_once",
        webhook_secret: str | None = None,
        signature_header: str = "X-DuraAgent-Signature",
    ) -> dict[str, Json]: ...

    def get_trigger(
        self,
        *,
        trigger_id: str,
        namespace: str | None = None,
    ) -> dict[str, Json]: ...

    def list_triggers(
        self,
        *,
        namespace: str | None = None,
        session_id: str | None = None,
        kind: TriggerKind | None = None,
        status: TriggerStatus | None = None,
    ) -> list[dict[str, Json]]: ...

    def pause_trigger(
        self,
        *,
        trigger_id: str,
        namespace: str | None = None,
    ) -> dict[str, Json]: ...

    def resume_trigger(
        self,
        *,
        trigger_id: str,
        namespace: str | None = None,
    ) -> dict[str, Json]: ...

    def delete_trigger(
        self,
        *,
        trigger_id: str,
        namespace: str | None = None,
    ) -> bool: ...

    async def deliver_webhook(
        self,
        *,
        trigger_id: str,
        raw_body: bytes,
        headers: Mapping[str, str],
        idempotency_key: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Json]: ...
