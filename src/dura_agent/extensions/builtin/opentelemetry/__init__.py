"""GenAI invocation and committed-event telemetry through ordinary pipeline wrappers.

Use ``opentelemetry_extension`` or ``register_opentelemetry`` for standard
GenAI agent/model/tool spans and metrics. ``EventTelemetry`` records event-only
audit spans.

Install the ``telemetry`` extra and inject application-owned tracer and/or
meter providers into :class:`EventTelemetry`. Omitted providers are
local no-ops; this module never installs exporters or changes global providers.
The application owns provider flushing and shutdown.

The event store, not telemetry, is the authoritative causal history. Each
observed event produces a finite, zero-duration span at its recorded timestamp,
not an execution-duration span. No span stays open across approval waits or
restarts. Only actual previously observed span contexts are linked, using a
bounded process-local cache scoped to session and agent. After restart, eviction,
or sampling, durable event/causation/operation IDs still permit correlation but
missing contexts are not invented. Attaching this middleware to a runtime does
not trace replay; explicitly invoking it with historical events would do so.

For event-only audit spans, only IDs, event types, timestamps, versions, operation kinds and
outcomes are exported. Arguments, operation names, messages, requests,
responses, tool results, and exception contents are never exported. IDs should
be opaque identifiers, not user content. Audit metrics use low-cardinality event type
and outcome labels, never event, session, operation or agent IDs.

GenAI spans additionally export provider/model names, tool names, skill/resource
names, reported token counts and finish reasons. Names are operational metadata
and must not contain secrets. GenAI metric labels never contain invocation IDs.
"""

from __future__ import annotations

from collections import OrderedDict
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from opentelemetry.context import Context
from opentelemetry.metrics import MeterProvider, NoOpMeterProvider
from opentelemetry.trace import Link, NoOpTracerProvider, SpanContext, TracerProvider

from dura_agent.core.session.events import CallRequestedEvent
from dura_agent.extensions.builtin.opentelemetry.genai import GenAITelemetry, OpenTelemetryConfig
from dura_agent.extensions.contracts import CallContributions, Extension
from dura_agent.runtime._async import best_effort
from dura_agent.runtime.pipeline import PipelineHandler
from dura_agent.runtime.storage import EventEnvelope

if TYPE_CHECKING:
    from dura_agent.extensions.registry import ExtensionRegistry

__all__ = [
    "EventTelemetry",
    "GenAITelemetry",
    "OpenTelemetryConfig",
    "opentelemetry_extension",
    "register_opentelemetry",
]

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def opentelemetry_extension(
    config: OpenTelemetryConfig,
    *,
    tracer_provider: TracerProvider | None = None,
    meter_provider: MeterProvider | None = None,
) -> Extension:
    if tracer_provider is None and meter_provider is None:
        raise ValueError("OpenTelemetry extension requires a tracer or meter provider")
    telemetry = GenAITelemetry(
        config, tracer_provider=tracer_provider, meter_provider=meter_provider
    )
    return Extension(
        id="opentelemetry",
        version="1",
        bind_to_session=False,
        model_call=CallContributions(wrappers=(telemetry,)),
        tool_call=CallContributions(wrappers=(telemetry,)),
        run=(telemetry,),
        event_commit=(
            EventTelemetry(
                tracer_provider=tracer_provider,
                meter_provider=meter_provider,
                causal_cache_size=config.causal_cache_size,
            ),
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


class EventTelemetry:
    """Publish audit telemetry before passing a committed envelope to the next wrapper.

    Ordinary telemetry failures are suppressed independently for traces and
    metrics; caller cancellation propagates.
    Provider/exporter calls are synchronous: applications should use SDK batch
    processing for network exporters. Do not share one instance across threads.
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
        self._contexts: OrderedDict[tuple[str, str], SpanContext] = OrderedDict()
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

    async def __call__(
        self, envelope: EventEnvelope, call_next: PipelineHandler[EventEnvelope, None]
    ) -> None:
        async with best_effort("OpenTelemetry event metrics"):
            self._record_metrics(envelope)
        async with best_effort("OpenTelemetry event trace"):
            self._record_span(envelope)
        await call_next(envelope)

    def _record_metrics(self, envelope: EventEnvelope) -> None:
        event = envelope.event
        self._events.add(1, {"dura_agent.event.type": event.event_type})
        if event.event_type in ("model_call_finished", "tool_call_finished"):
            self._outcomes.add(1, {"dura_agent.operation.outcome": event.outcome})

    def _record_span(self, envelope: EventEnvelope) -> None:
        event = envelope.event
        attributes: dict[str, str | int | tuple[str, ...]] = {
            "dura_agent.session.id": envelope.event.session_id,
            "dura_agent.event.id": event.event_id,
            "dura_agent.event.type": event.event_type,
            "dura_agent.event.index": envelope.event_index,
            "dura_agent.event.recorded_at": envelope.recorded_at.isoformat(),
        }
        for field, attribute in (
            ("causation_id", "dura_agent.event.causation_id"),
            ("correlation_id", "dura_agent.event.correlation_id"),
            ("operation_id", "dura_agent.operation.id"),
        ):
            value = getattr(event, field, None)
            if isinstance(value, str):
                attributes[attribute] = value
        if isinstance(event, CallRequestedEvent):
            attributes["dura_agent.operation.kind"] = event.kind
            if event.parent_event_id is not None:
                attributes["dura_agent.event.parent_id"] = event.parent_event_id
        if event.dependencies:
            attributes["dura_agent.event.dependencies"] = event.dependencies
        if event.event_type == "extension_event" and event.in_reply_to is not None:
            attributes["dura_agent.extension.request_id"] = event.in_reply_to
        if event.event_type in ("model_call_finished", "tool_call_finished"):
            attributes["dura_agent.operation.outcome"] = event.outcome
        if event.event_type == "tool_call_dispatched":
            attributes["dura_agent.tool.request_id"] = event.request.request_id
        if event.event_type == "tool_call_finished" and event.request_id is not None:
            attributes["dura_agent.tool.request_id"] = event.request_id

        links: list[Link] = []
        parent_event_id = event.parent_event_id if isinstance(event, CallRequestedEvent) else None
        causes = (*event.dependencies, event.causation_id, parent_event_id)
        for causation_id in dict.fromkeys(causes):
            if causation_id is None:
                continue
            cause_key = (
                envelope.event.session_id,
                causation_id,
            )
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
            key = (
                envelope.event.session_id,
                event.event_id,
            )
            self._contexts[key] = span_context
            self._contexts.move_to_end(key)
            while len(self._contexts) > self._causal_cache_size:
                self._contexts.popitem(last=False)
