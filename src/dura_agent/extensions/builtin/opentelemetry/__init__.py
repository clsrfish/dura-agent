"""GenAI invocation telemetry and separate durable-event audit observations.

Use ``opentelemetry_extension`` or ``register_opentelemetry`` for standard
GenAI agent/model/tool spans and metrics. ``OpenTelemetryObserver`` below is
the event-only audit observer, not GenAI execution instrumentation.

Install the ``telemetry`` extra and inject application-owned tracer and/or
meter providers into :class:`OpenTelemetryObserver`. Omitted providers are
local no-ops; this module never installs exporters or changes global providers.
The application owns provider flushing and shutdown.

The event store, not telemetry, is the authoritative causal history. Each
observed event produces a finite, zero-duration span at its recorded timestamp,
not an execution-duration span. No span stays open across approval waits or
restarts. Only actual previously observed span contexts are linked, using a
bounded process-local cache scoped to session and agent. After restart, eviction,
or sampling, durable event/causation/operation IDs still permit correlation but
missing contexts are not invented. Attaching this observer to a runtime does
not trace replay; explicitly invoking it with historical events would do so.

For event-only audit spans, only IDs, event types, timestamps, versions, operation kinds and
outcomes are exported. Arguments, operation names, messages, input requests,
responses, tool results, and exception contents are never exported. IDs should
be opaque identifiers, not user content. Audit metrics use low-cardinality event type
and outcome labels, never event, session, operation or agent IDs.

GenAI spans additionally export provider/model names, tool names, skill/resource
names, reported token counts and finish reasons. Names are operational metadata
and must not contain secrets. GenAI metric labels never contain invocation IDs.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from opentelemetry.context import Context
from opentelemetry.metrics import MeterProvider, NoOpMeterProvider
from opentelemetry.trace import Link, NoOpTracerProvider, SpanContext, TracerProvider

from dura_agent.core.hooks.event_commit import EventCommitExtensionPoint
from dura_agent.core.hooks.model_call import ModelCallExtensionPoint
from dura_agent.core.hooks.run import RunExtensionPoint
from dura_agent.core.hooks.tool_call import ToolCallExtensionPoint
from dura_agent.core.session.models import EventEnvelope
from dura_agent.extensions.builtin.opentelemetry.genai import GenAIObserver, OpenTelemetryConfig
from dura_agent.extensions.contracts import Extension

if TYPE_CHECKING:
    from dura_agent.extensions.registry import ExtensionRegistry

__all__ = [
    "GenAIObserver",
    "OpenTelemetryConfig",
    "OpenTelemetryObserver",
    "opentelemetry_extension",
    "register_opentelemetry",
]

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
logger = logging.getLogger(__name__)


def opentelemetry_extension(
    config: OpenTelemetryConfig,
    *,
    tracer_provider: TracerProvider | None = None,
    meter_provider: MeterProvider | None = None,
) -> Extension:
    if tracer_provider is None and meter_provider is None:
        raise ValueError("OpenTelemetry extension requires a tracer or meter provider")
    observer = GenAIObserver(config, tracer_provider=tracer_provider, meter_provider=meter_provider)
    return Extension(
        id="opentelemetry",
        version="1",
        model_call=ModelCallExtensionPoint(observers=(observer.model_observer(),)),
        tool_call=ToolCallExtensionPoint(observers=(observer.tool_observer(),)),
        run=RunExtensionPoint(observers=(observer.run_observer(),)),
        event_commit=EventCommitExtensionPoint(
            observers=(
                OpenTelemetryObserver(
                    tracer_provider=tracer_provider,
                    meter_provider=meter_provider,
                    causal_cache_size=config.causal_cache_size,
                ),
            )
        ),
    )


def register_opentelemetry(
    registry: ExtensionRegistry,
    *,
    tracer_provider: TracerProvider | None = None,
    meter_provider: MeterProvider | None = None,
) -> None:
    """Bind host-owned providers to a declaratively selectable extension."""
    if tracer_provider is None and meter_provider is None:
        raise ValueError("OpenTelemetry registration requires a tracer or meter provider")

    def build(config: OpenTelemetryConfig) -> Extension:
        return opentelemetry_extension(
            config,
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
        )

    registry.register("opentelemetry", "1", OpenTelemetryConfig, build)


class OpenTelemetryObserver:
    """An async event observer with no execution-control or replay responsibilities.

    Ordinary telemetry failures are suppressed independently for traces and
    metrics; cancellation and other ``BaseException`` subclasses propagate.
    Provider/exporter calls are synchronous: applications should use SDK batch
    processing for network exporters. Do not share one observer across threads.
    ``causal_cache_size=0`` disables links without disabling durable ID attributes.
    """

    def __init__(
        self,
        *,
        tracer_provider: TracerProvider | None = None,
        meter_provider: MeterProvider | None = None,
        causal_cache_size: int = 1024,
    ) -> None:
        if causal_cache_size < 0:
            raise ValueError("causal_cache_size must be nonnegative")
        self._causal_cache_size = causal_cache_size
        self._contexts: OrderedDict[tuple[str, str, str], SpanContext] = OrderedDict()
        tracer_provider = tracer_provider if tracer_provider is not None else NoOpTracerProvider()
        meter_provider = meter_provider if meter_provider is not None else NoOpMeterProvider()
        self._tracer = tracer_provider.get_tracer("dura_agent.extensions.builtin.opentelemetry")
        meter = meter_provider.get_meter("dura_agent.extensions.builtin.opentelemetry")
        self._events = meter.create_counter(
            "dura_agent.events.committed",
            unit="{event}",
            description="Newly committed durable events observed by this process.",
        )
        self._outcomes = meter.create_counter(
            "dura_agent.operations.completed",
            unit="{operation}",
            description="Durable operation completion outcomes observed by this process.",
        )

    async def __call__(self, envelope: EventEnvelope) -> None:
        try:
            self._record_metrics(envelope)
        except Exception:
            logger.exception("OpenTelemetry metric observation failed")
        try:
            self._record_span(envelope)
        except Exception:
            logger.exception("OpenTelemetry trace observation failed")

    def _record_metrics(self, envelope: EventEnvelope) -> None:
        event = envelope.event
        self._events.add(1, {"dura_agent.event.type": event.event_type})
        if event.event_type == "operation_completed":
            self._outcomes.add(1, {"dura_agent.operation.outcome": event.outcome})

    def _record_span(self, envelope: EventEnvelope) -> None:
        event = envelope.event
        attributes: dict[str, str | int] = {
            "dura_agent.session.id": envelope.session_id,
            "dura_agent.agent.id": envelope.agent_id,
            "dura_agent.event.id": event.event_id,
            "dura_agent.event.type": event.event_type,
            "dura_agent.event.index": envelope.event_index,
            "dura_agent.event.schema_version": event.schema_version,
            "dura_agent.event.recorded_at": envelope.recorded_at.isoformat(),
        }
        for field, attribute in (
            ("causation_id", "dura_agent.event.causation_id"),
            ("correlation_id", "dura_agent.event.correlation_id"),
            ("operation_id", "dura_agent.operation.id"),
            ("attempt_id", "dura_agent.operation.attempt_id"),
        ):
            value = getattr(event, field, None)
            if isinstance(value, str):
                attributes[attribute] = value
        if event.event_type == "operation_requested":
            operation = event.operation
            attributes["dura_agent.operation.id"] = operation.operation_id
            attributes["dura_agent.operation.kind"] = operation.kind
        if event.event_type == "operation_completed":
            attributes["dura_agent.operation.outcome"] = event.outcome
        if event.event_type == "input_requested":
            attributes["dura_agent.input.request_id"] = event.request.request_id
        if event.event_type == "input_received":
            attributes["dura_agent.input.request_id"] = event.response.request_id
        if event.event_type == "input_expired":
            attributes["dura_agent.input.request_id"] = event.request_id

        links: list[Link] = []
        causation_id = event.causation_id
        if causation_id is not None:
            cause_key = (envelope.session_id, envelope.agent_id, causation_id)
            cause_context = self._contexts.get(cause_key)
            if cause_context is not None:
                self._contexts.move_to_end(cause_key)
                links.append(Link(cause_context))

        recorded_at = envelope.recorded_at
        if recorded_at.tzinfo is None:
            recorded_at = recorded_at.replace(tzinfo=UTC)
        delta = recorded_at - _EPOCH
        timestamp = ((delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds) * 1000
        span = self._tracer.start_span(
            f"dura_agent.event.{event.event_type}",
            context=Context(),
            attributes=attributes,
            links=links,
            start_time=timestamp,
        )
        try:
            span_context = span.get_span_context()
        finally:
            span.end(end_time=timestamp)
        if self._causal_cache_size and span_context.is_valid and span_context.trace_flags.sampled:
            key = (envelope.session_id, envelope.agent_id, event.event_id)
            self._contexts[key] = span_context
            self._contexts.move_to_end(key)
            while len(self._contexts) > self._causal_cache_size:
                self._contexts.popitem(last=False)
