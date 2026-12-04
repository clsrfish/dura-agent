"""Durable Scheduler (cron/interval/one-shot) and Webhook Trigger Harness extension."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime

from duraagent.harness.extensions.api import (
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
    ToolRuntimeHandle,
)

from ._cron import CronSchedule
from ._engine import (
    TriggerEngine,
    build_trigger_engine,
    compute_due_slots,
    derive_trigger_event_id,
)
from ._models import (
    DEFAULT_NAMESPACE,
    DEFAULT_SIGNATURE_HEADER,
    SCHEDULER_EVENT_SOURCE,
    WEBHOOK_EVENT_SOURCE,
    MisfirePolicy,
    TriggerAlreadyExistsError,
    TriggerDefinition,
    TriggerDeliveryResult,
    TriggerError,
    TriggerFireRecord,
    TriggerFireStatus,
    TriggerKind,
    TriggerNotFoundError,
    TriggerPausedError,
    TriggersConfig,
    TriggerStatus,
    TriggerValidationError,
    WebhookSignatureError,
)
from ._signature import compute_webhook_signature, verify_webhook_signature
from ._store import SqliteTriggerStore
from ._tools import build_trigger_tools

__all__ = [
    "DEFAULT_NAMESPACE",
    "DEFAULT_SIGNATURE_HEADER",
    "SCHEDULER_EVENT_SOURCE",
    "WEBHOOK_EVENT_SOURCE",
    "CronSchedule",
    "MisfirePolicy",
    "SqliteTriggerStore",
    "TriggerAlreadyExistsError",
    "TriggerDefinition",
    "TriggerDeliveryResult",
    "TriggerEngine",
    "TriggerError",
    "TriggerFireRecord",
    "TriggerFireStatus",
    "TriggerKind",
    "TriggerNotFoundError",
    "TriggerPausedError",
    "TriggerStatus",
    "TriggerValidationError",
    "TriggersConfig",
    "WebhookSignatureError",
    "build_trigger_engine",
    "compute_due_slots",
    "compute_webhook_signature",
    "derive_trigger_event_id",
    "register",
    "triggers",
    "verify_webhook_signature",
]


def triggers(
    config: TriggersConfig | None = None,
    *,
    engine: TriggerEngine | None = None,
    runtime: ToolRuntimeHandle | None = None,
    now: Callable[[], datetime] | None = None,
) -> Extension:
    """Create the durable Scheduler and Webhook Trigger Harness extension."""
    settings = TriggersConfig() if config is None else config
    settings.__post_init__()
    active_engine = (
        engine
        if engine is not None
        else build_trigger_engine(
            db_path=settings.db_path,
            namespace=settings.namespace,
            poll_interval_seconds=settings.poll_interval_seconds,
            max_catch_up_fires=settings.max_catch_up_fires,
            misfire_grace_seconds=settings.misfire_grace_seconds,
            runtime=runtime,
            now=now,
        )
    )
    tools = build_trigger_tools(active_engine) if settings.expose_tools else ()
    return Extension(
        id="builtin.triggers",
        version="1",
        config=asdict(settings),
        tools=tools,
        start=active_engine.start,
        stop=active_engine.stop,
        bind_to_session=settings.expose_tools,
    )


def register(registry: ExtensionRegistry) -> ExtensionSpec:
    registry.register("builtin.triggers", "1", TriggersConfig, triggers)
    return ExtensionSpec(id="builtin.triggers", version="1")
