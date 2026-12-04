"""Value objects, configuration, and errors for the durable Trigger extension."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from math import isfinite
from typing import Literal

from duraagent.harness.domain._validation import Json, aware_time, finite_json, nonblank

from ._cron import CronSchedule

type TriggerKind = Literal["cron", "interval", "once", "webhook"]
type TriggerStatus = Literal["active", "paused", "completed"]
type MisfirePolicy = Literal["skip", "fire_once", "catch_up"]
type TriggerFireStatus = Literal["delivered", "deduplicated", "failed"]

SCHEDULER_EVENT_SOURCE = "scheduler"
WEBHOOK_EVENT_SOURCE = "webhook"
DEFAULT_NAMESPACE = "default"
DEFAULT_SIGNATURE_HEADER = "X-DuraAgent-Signature"

VALID_TRIGGER_KINDS: frozenset[str] = frozenset({"cron", "interval", "once", "webhook"})
VALID_TRIGGER_STATUSES: frozenset[str] = frozenset({"active", "paused", "completed"})
VALID_MISFIRE_POLICIES: frozenset[str] = frozenset({"skip", "fire_once", "catch_up"})


class TriggerError(Exception):
    """Base error for durable Trigger operations."""

    trigger_error_code: str = "invalid_request"


class TriggerValidationError(TriggerError, ValueError):
    """Invalid trigger configuration or request payload."""

    trigger_error_code: str = "invalid_request"


class TriggerNotFoundError(TriggerError, LookupError):
    """Requested trigger does not exist in the specified namespace."""

    trigger_error_code: str = "trigger_not_found"


class TriggerAlreadyExistsError(TriggerError):
    """A trigger with the same identity already exists in the namespace."""

    trigger_error_code: str = "trigger_exists"


class TriggerPausedError(TriggerError):
    """Target trigger is paused or completed and cannot accept deliveries."""

    trigger_error_code: str = "trigger_paused"


class WebhookSignatureError(TriggerError):
    """Inbound webhook failed secret or signature verification."""

    trigger_error_code: str = "unauthorized"


@dataclass(frozen=True, kw_only=True)
class TriggersConfig:
    """Configuration for the ``builtin.triggers`` Harness extension."""

    db_path: str | None = None
    namespace: str = DEFAULT_NAMESPACE
    poll_interval_seconds: float = 0.5
    max_catch_up_fires: int = 10
    misfire_grace_seconds: float = 60.0
    expose_tools: bool = True

    def __post_init__(self) -> None:
        if self.db_path is not None:
            nonblank(self.db_path, "db_path")
        nonblank(self.namespace, "namespace")
        if (
            isinstance(self.poll_interval_seconds, bool)
            or not isinstance(self.poll_interval_seconds, int | float)
            or not isfinite(self.poll_interval_seconds)
            or self.poll_interval_seconds <= 0
        ):
            raise ValueError("poll_interval_seconds must be a positive finite number")
        if type(self.max_catch_up_fires) is not int or self.max_catch_up_fires < 1:
            raise ValueError("max_catch_up_fires must be a positive integer")
        if (
            isinstance(self.misfire_grace_seconds, bool)
            or not isinstance(self.misfire_grace_seconds, int | float)
            or not isfinite(self.misfire_grace_seconds)
            or self.misfire_grace_seconds < 0
        ):
            raise ValueError("misfire_grace_seconds must be a nonnegative finite number")
        if not isinstance(self.expose_tools, bool):
            raise ValueError("expose_tools must be a boolean")


@dataclass(frozen=True, kw_only=True)
class TriggerDefinition:
    """Persisted durable trigger record scoped to an explicit namespace."""

    trigger_id: str
    namespace: str
    session_id: str
    kind: TriggerKind
    name: str
    status: TriggerStatus
    event_name: str
    payload: Json = None
    cron: str | None = None
    timezone: str = "UTC"
    interval_seconds: float | None = None
    run_at: datetime | None = None
    misfire_policy: MisfirePolicy = "fire_once"
    webhook_secret: str | None = None
    signature_header: str = DEFAULT_SIGNATURE_HEADER
    next_fire_at: datetime | None = None
    last_fired_at: datetime | None = None
    fire_count: int = 0
    created_at: datetime
    updated_at: datetime

    def __post_init__(self) -> None:
        nonblank(self.trigger_id, "trigger_id")
        nonblank(self.namespace, "namespace")
        nonblank(self.session_id, "session_id")
        nonblank(self.name, "name")
        nonblank(self.event_name, "event_name")
        if self.kind not in VALID_TRIGGER_KINDS:
            raise TriggerValidationError(f"Unsupported trigger kind: {self.kind!r}")
        if self.status not in VALID_TRIGGER_STATUSES:
            raise TriggerValidationError(f"Unsupported trigger status: {self.status!r}")
        if self.misfire_policy not in VALID_MISFIRE_POLICIES:
            raise TriggerValidationError(f"Unsupported misfire policy: {self.misfire_policy!r}")
        finite_json(self.payload)
        object.__setattr__(self, "payload", deepcopy(self.payload))
        aware_time(self.created_at)
        aware_time(self.updated_at)
        if self.next_fire_at is not None:
            aware_time(self.next_fire_at)
        if self.last_fired_at is not None:
            aware_time(self.last_fired_at)
        if self.run_at is not None:
            aware_time(self.run_at)
        if type(self.fire_count) is not int or self.fire_count < 0:
            raise TriggerValidationError("fire_count must be a nonnegative integer")

        if self.kind == "cron":
            if self.cron is None:
                raise TriggerValidationError("Cron trigger requires a cron expression")
            try:
                parsed = CronSchedule.parse(self.cron, timezone=self.timezone)
            except ValueError as error:
                raise TriggerValidationError(str(error)) from error
            object.__setattr__(self, "cron", parsed.expression)
        elif self.kind == "interval":
            if (
                self.interval_seconds is None
                or isinstance(self.interval_seconds, bool)
                or not isinstance(self.interval_seconds, int | float)
                or not isfinite(self.interval_seconds)
                or self.interval_seconds <= 0
            ):
                raise TriggerValidationError(
                    "Interval trigger requires positive finite interval_seconds"
                )
        elif self.kind == "once":
            if self.run_at is None:
                raise TriggerValidationError("One-shot trigger requires run_at")
        elif self.kind == "webhook":
            nonblank(self.signature_header, "signature_header")
            if self.webhook_secret is not None:
                nonblank(self.webhook_secret, "webhook_secret")

    def to_resource(self) -> dict[str, Json]:
        """Serialize to a transport-independent public resource dict (never leaking secrets)."""
        resource: dict[str, Json] = {
            "trigger_id": self.trigger_id,
            "namespace": self.namespace,
            "session_id": self.session_id,
            "kind": self.kind,
            "name": self.name,
            "status": self.status,
            "event_name": self.event_name,
            "payload": deepcopy(self.payload),
            "timezone": self.timezone,
            "misfire_policy": self.misfire_policy,
            "has_webhook_secret": self.webhook_secret is not None,
            "signature_header": self.signature_header,
            "fire_count": self.fire_count,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "cron": self.cron,
            "interval_seconds": self.interval_seconds,
            "run_at": self.run_at.isoformat() if self.run_at is not None else None,
            "next_fire_at": (
                self.next_fire_at.isoformat() if self.next_fire_at is not None else None
            ),
            "last_fired_at": (
                self.last_fired_at.isoformat() if self.last_fired_at is not None else None
            ),
        }
        return resource


@dataclass(frozen=True, kw_only=True)
class TriggerFireRecord:
    """Durable record of a trigger fire attempt and its deduplication key."""

    fire_id: str
    trigger_id: str
    namespace: str
    session_id: str
    idempotency_key: str
    event_id: str
    source: str
    event_name: str
    scheduled_for: datetime | None = None
    fired_at: datetime
    status: TriggerFireStatus = "delivered"
    error: str | None = None

    def __post_init__(self) -> None:
        nonblank(self.fire_id, "fire_id")
        nonblank(self.trigger_id, "trigger_id")
        nonblank(self.namespace, "namespace")
        nonblank(self.session_id, "session_id")
        nonblank(self.idempotency_key, "idempotency_key")
        nonblank(self.event_id, "event_id")
        nonblank(self.source, "source")
        nonblank(self.event_name, "event_name")
        aware_time(self.fired_at)
        if self.scheduled_for is not None:
            aware_time(self.scheduled_for)


@dataclass(frozen=True, kw_only=True)
class TriggerDeliveryResult:
    """Result of firing a scheduled or webhook trigger."""

    trigger_id: str
    namespace: str
    session_id: str
    event_id: str
    idempotency_key: str
    created: bool
    deduplicated: bool
    source: str = field(default=WEBHOOK_EVENT_SOURCE)

    def to_dict(self) -> dict[str, Json]:
        return {
            "trigger_id": self.trigger_id,
            "namespace": self.namespace,
            "session_id": self.session_id,
            "event_id": self.event_id,
            "idempotency_key": self.idempotency_key,
            "created": self.created,
            "deduplicated": self.deduplicated,
            "source": self.source,
        }
