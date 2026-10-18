import asyncio
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.approval import ApprovalRequest, ApprovalResponse
from dura_agent.core.events import (
    ApprovalExpiredEvent,
    ApprovalRequestedEvent,
    ApprovalResolvedEvent,
    Event,
    OperationCompletedEvent,
    OperationRequestedEvent,
    OperationStartedEvent,
    ReasoningEvent,
    SessionStartedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    UserMessageEvent,
)
from dura_agent.core.model import ModelMessage, ModelProvider, ModelRequest, ModelResponse
from dura_agent.core.operations import Operation
from dura_agent.core.session.models import AgentSessionConfig, RunState
from dura_agent.core.storage import EventEnvelope
from dura_agent.core.tools.contracts import ToolCall, ToolDispatch
from dura_agent.extensions.builtin.hitl import ApprovalConfig, ApprovalInterceptor
from dura_agent.extensions.builtin.tools import built_in_tools
from dura_agent.extensions.contracts import CallContributions, Extension

try:
    from opentelemetry import metrics, trace
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.sdk.trace.sampling import ALWAYS_OFF

    from dura_agent.extensions.builtin.opentelemetry import OpenTelemetryObserver
except ModuleNotFoundError as exc:
    if exc.name is None or not exc.name.startswith("opentelemetry"):
        raise
    pytest.skip("install the telemetry extra to test this adapter", allow_module_level=True)


def envelope(event: Event, index: int = 0) -> EventEnvelope:
    return EventEnvelope(
        event_index=index,
        recorded_at=datetime(2026, 1, 1, tzinfo=UTC),
        event=event,
    )


@pytest.fixture
def telemetry() -> Iterator[
    tuple[OpenTelemetryObserver, InMemorySpanExporter, InMemoryMetricReader, TracerProvider]
]:
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[reader])
    observer = OpenTelemetryObserver(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
    )
    yield observer, exporter, reader, tracer_provider
    tracer_provider.shutdown()
    meter_provider.shutdown()


async def test_finite_event_spans_link_actual_cause_and_keep_durable_ids(telemetry) -> None:
    observer, exporter, _, _ = telemetry
    requested = OperationRequestedEvent(
        session_id="session",
        event_id="requested",
        correlation_id="correlation",
        operation=Operation(operation_id="operation", kind="tool", name="echo"),
    )
    started = OperationStartedEvent(
        session_id="session",
        event_id="started",
        causation_id=requested.event_id,
        operation_id="operation",
        attempt_id="attempt",
    )
    await observer(envelope(requested))
    await observer(envelope(started, 1))

    first, second = exporter.get_finished_spans()
    assert first.name == "dura_agent.event.operation_requested"
    assert first.start_time == first.end_time == 1767225600000000000
    assert second.start_time == second.end_time
    assert first.parent is None and second.parent is None
    assert first.attributes["dura_agent.operation.id"] == "operation"
    assert first.attributes["dura_agent.operation.kind"] == "tool"
    assert first.attributes["dura_agent.event.correlation_id"] == "correlation"
    assert second.attributes["dura_agent.event.causation_id"] == "requested"
    assert second.attributes["dura_agent.operation.attempt_id"] == "attempt"
    assert second.attributes["dura_agent.event.index"] == 1
    assert second.links[0].context == first.context
    assert second.links[0].context.is_valid


async def test_input_expiry_retains_request_correlation(telemetry) -> None:
    observer, exporter, _, _ = telemetry
    await observer(
        envelope(
            ApprovalExpiredEvent(
                session_id="session",
                request_id="request",
                operation_id="operation",
            )
        )
    )
    span = exporter.get_finished_spans()[0]
    assert span.name == "dura_agent.event.approval_expired"
    assert span.attributes["dura_agent.approval.request_id"] == "request"
    assert span.attributes["dura_agent.operation.id"] == "operation"


async def test_completion_after_restart_needs_no_started_span(telemetry) -> None:
    observer, exporter, _, _ = telemetry
    completed = OperationCompletedEvent(
        session_id="session",
        event_id="completed",
        causation_id="started-before-restart",
        operation_id="operation",
        attempt_id="attempt",
        outcome="unknown",
    )
    await observer(envelope(completed))
    (span,) = exporter.get_finished_spans()
    assert span.end_time is not None
    assert span.links == ()
    assert span.attributes["dura_agent.event.causation_id"] == "started-before-restart"
    assert span.attributes["dura_agent.operation.id"] == "operation"
    assert span.attributes["dura_agent.operation.outcome"] == "unknown"


@pytest.mark.parametrize("cache_size", [0, 1])
async def test_causal_cache_is_bounded(telemetry, cache_size: int) -> None:
    _, exporter, _, tracer_provider = telemetry
    observer = OpenTelemetryObserver(tracer_provider=tracer_provider, causal_cache_size=cache_size)
    await observer(
        envelope(
            SessionStartedEvent(
                session_id="session",
                event_id="first",
                config=AgentSessionConfig(max_operations_per_run=32),
            )
        )
    )
    await observer(
        envelope(
            SessionStartedEvent(
                session_id="session",
                event_id="second",
                config=AgentSessionConfig(max_operations_per_run=32),
            ),
            1,
        )
    )
    await observer(
        envelope(
            UserMessageEvent(session_id="session", causation_id="first", content="hidden"),
            2,
        )
    )
    assert exporter.get_finished_spans()[-1].links == ()
    assert len(observer._contexts) <= cache_size


async def test_causal_links_do_not_cross_session_boundaries(telemetry) -> None:
    observer, exporter, _, _ = telemetry
    await observer(
        envelope(
            SessionStartedEvent(
                session_id="one",
                event_id="cause",
                config=AgentSessionConfig(max_operations_per_run=32),
            ),
        )
    )
    await observer(
        envelope(
            UserMessageEvent(session_id="two", causation_id="cause", content="hidden"),
        )
    )
    assert exporter.get_finished_spans()[-1].links == ()


async def test_event_spans_do_not_inherit_ambient_execution_parent(telemetry) -> None:
    observer, exporter, _, provider = telemetry
    with provider.get_tracer("caller").start_as_current_span("ambient"):
        await observer(
            envelope(
                SessionStartedEvent(
                    session_id="session", config=AgentSessionConfig(max_operations_per_run=32)
                )
            )
        )
    span = exporter.get_finished_spans()[0]
    assert span.name == "dura_agent.event.session_started"
    assert span.parent is None
    assert span.links == ()


@pytest.mark.parametrize(
    "event",
    [
        UserMessageEvent(session_id="session", content="PRIVATE_MESSAGE"),
        ReasoningEvent(
            session_id="session",
            content="PRIVATE_REASONING",
            stop_reason="PRIVATE_STOP",
            tool_calls=(
                ToolCall(
                    tool_call_id="call",
                    name="PRIVATE_TOOL_NAME",
                    arguments={"secret": "PRIVATE_ARGUMENT"},
                ),
            ),
        ),
        OperationRequestedEvent(
            session_id="session",
            operation=Operation(
                kind="tool",
                name="PRIVATE_OPERATION_NAME",
                arguments={"secret": "PRIVATE_ARGUMENT"},
            ),
        ),
        ToolCallFinishedEvent(
            session_id="session",
            tool_call_id="call",
            outcome="failed",
            result={"secret": "PRIVATE_RESULT"},
        ),
        OperationCompletedEvent(
            session_id="session",
            operation_id="operation",
            attempt_id="attempt",
            outcome="failed",
            error="PRIVATE_ERROR",
        ),
        ApprovalRequestedEvent(
            session_id="session",
            operation_id="operation",
            request=ApprovalRequest(
                request_id="request", prompt="PRIVATE_PROMPT", allowed_actors=("PRIVATE_ACTOR",)
            ),
            interceptor_id="PRIVATE_INTERCEPTOR",
            interceptor_version="PRIVATE_VERSION",
            operation_fingerprint="PRIVATE_FINGERPRINT",
        ),
        ApprovalResolvedEvent(
            session_id="session",
            operation_id="operation",
            response=ApprovalResponse(
                request_id="request", actor_id="PRIVATE_ACTOR", approved=True
            ),
        ),
        ToolCallDispatchedEvent(
            session_id="session",
            operation_id="operation",
            request=ToolDispatch(
                request_id="request",
                arguments={"prompt": "PRIVATE_PROMPT"},
                result_schema={"type": "string"},
                allowed_actors=("PRIVATE_ACTOR",),
            ),
            tool_call_id="call",
            tool_name="ask_user",
            tool_version="1",
            operation_fingerprint="PRIVATE_FINGERPRINT",
        ),
        ToolCallFinishedEvent(
            session_id="session",
            operation_id="operation",
            tool_call_id="call",
            request_id="request",
            actor_id="PRIVATE_ACTOR",
            received_at=datetime.now(UTC),
            outcome="succeeded",
            result="PRIVATE_REPLY",
        ),
    ],
)
async def test_private_payloads_are_never_exported(telemetry, event: Event) -> None:
    observer, exporter, reader, _ = telemetry
    await observer(envelope(event))
    (span,) = exporter.get_finished_spans()
    assert span.events == ()
    assert "PRIVATE_" not in repr(dict(span.attributes))
    assert "PRIVATE_" not in span.name
    assert "PRIVATE_" not in repr(reader.get_metrics_data())
    if event.event_type in {"approval_requested", "approval_resolved"}:
        assert span.attributes["dura_agent.approval.request_id"] == "request"
        assert span.attributes["dura_agent.operation.id"] == "operation"
        assert span.start_time == span.end_time
    if event.event_type == "tool_call_dispatched" or (
        isinstance(event, ToolCallFinishedEvent) and event.request_id is not None
    ):
        assert span.attributes["dura_agent.tool.request_id"] == "request"
        assert "dura_agent.approval.request_id" not in span.attributes


async def test_counters_count_committed_events_and_completion_outcomes(telemetry) -> None:
    observer, _, reader, _ = telemetry
    await observer(
        envelope(
            SessionStartedEvent(
                session_id="session", config=AgentSessionConfig(max_operations_per_run=32)
            )
        )
    )
    for outcome in ("succeeded", "failed", "unknown"):
        await observer(
            envelope(
                OperationCompletedEvent(
                    session_id="session",
                    operation_id="operation",
                    attempt_id="attempt",
                    outcome=outcome,
                )
            )
        )
    data = reader.get_metrics_data()
    exported = {
        metric.name: metric
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }
    events = exported["dura_agent.events.committed"].data.data_points
    assert {point.attributes["dura_agent.event.type"]: point.value for point in events} == {
        "session_started": 1,
        "operation_completed": 3,
    }
    outcomes = exported["dura_agent.operations.completed"].data.data_points
    assert {
        point.attributes["dura_agent.operation.outcome"]: point.value for point in outcomes
    } == {"succeeded": 1, "failed": 1, "unknown": 1}
    for point in events:
        assert set(point.attributes) == {"dura_agent.event.type"}
    for point in outcomes:
        assert set(point.attributes) == {"dura_agent.operation.outcome"}


async def test_ordinary_trace_failure_preserves_metrics(telemetry, monkeypatch) -> None:
    observer, exporter, reader, _ = telemetry

    def fail(*args, **kwargs):
        raise RuntimeError("export infrastructure failed")

    monkeypatch.setattr(observer._tracer, "start_span", fail)
    await observer(
        envelope(
            SessionStartedEvent(
                session_id="session", config=AgentSessionConfig(max_operations_per_run=32)
            )
        )
    )
    assert exporter.get_finished_spans() == ()
    assert reader.get_metrics_data() is not None


async def test_exporter_exception_does_not_escape_observer(telemetry, monkeypatch) -> None:
    observer, exporter, reader, _ = telemetry

    def fail(*args, **kwargs):
        raise RuntimeError("exporter unavailable")

    monkeypatch.setattr(exporter, "export", fail)
    await observer(
        envelope(
            SessionStartedEvent(
                session_id="session", config=AgentSessionConfig(max_operations_per_run=32)
            )
        )
    )
    assert reader.get_metrics_data() is not None


async def test_ordinary_metric_failure_preserves_traces(telemetry, monkeypatch) -> None:
    observer, exporter, _, _ = telemetry

    def fail(*args, **kwargs):
        raise RuntimeError("metric infrastructure failed")

    monkeypatch.setattr(observer._events, "add", fail)
    await observer(
        envelope(
            SessionStartedEvent(
                session_id="session", config=AgentSessionConfig(max_operations_per_run=32)
            )
        )
    )
    assert len(exporter.get_finished_spans()) == 1


async def test_cancellation_is_not_swallowed(telemetry, monkeypatch) -> None:
    observer, _, _, _ = telemetry

    def cancel(*args, **kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr(observer._events, "add", cancel)
    with pytest.raises(asyncio.CancelledError):
        await observer(
            envelope(
                SessionStartedEvent(
                    session_id="session", config=AgentSessionConfig(max_operations_per_run=32)
                )
            )
        )


async def test_missing_providers_are_local_noops(telemetry) -> None:
    _, exporter, _, _ = telemetry
    tracer_provider = trace.get_tracer_provider()
    meter_provider = metrics.get_meter_provider()
    observer = OpenTelemetryObserver()
    await observer(
        envelope(
            SessionStartedEvent(
                session_id="session", config=AgentSessionConfig(max_operations_per_run=32)
            )
        )
    )
    assert trace.get_tracer_provider() is tracer_provider
    assert metrics.get_meter_provider() is meter_provider
    assert not observer._contexts
    assert exporter.get_finished_spans() == ()


async def test_unsampled_span_contexts_are_not_cached_or_fabricated() -> None:
    provider = TracerProvider(sampler=ALWAYS_OFF)
    observer = OpenTelemetryObserver(tracer_provider=provider)
    try:
        await observer(
            envelope(
                SessionStartedEvent(
                    session_id="session",
                    event_id="cause",
                    config=AgentSessionConfig(max_operations_per_run=32),
                )
            )
        )
        assert not observer._contexts
    finally:
        provider.shutdown()


def test_negative_cache_size_is_rejected() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        OpenTelemetryObserver(causal_cache_size=-1)


async def test_runtime_traces_committed_history_through_approval_without_replay(
    telemetry, tmp_path: Path
) -> None:
    observer, exporter, reader, tracer_provider = telemetry
    database = tmp_path / "telemetry.db"
    key = {"session_id": "session"}
    policy = ApprovalInterceptor(
        config=ApprovalConfig(approval_tools=("echo",), allowed_actors=("PRIVATE_ACTOR",))
    )
    config = AgentSessionConfig(max_operations_per_run=8, system_prompt="PRIVATE_SYSTEM_PROMPT")

    class Provider(ModelProvider):
        def __init__(self, response: ModelResponse) -> None:
            self.response = response
            self.requests: list[Sequence[ModelMessage]] = []

        async def complete(self, request: ModelRequest) -> ModelResponse:
            messages = request.messages
            assert not self.requests, "restore or idle run must not invoke the model"
            self.requests.append(messages)
            return self.response

    first_provider = Provider(
        ModelResponse(
            content="PRIVATE_REASONING",
            tool_calls=(
                ToolCall(
                    tool_call_id="call",
                    name="echo",
                    arguments={"text": "PRIVATE_TOOL_ARGUMENT"},
                ),
            ),
        )
    )
    store = SqliteRuntimeStore(database)
    runtime = create_runtime(
        store=store,
        provider=first_provider,
        tool_executions=store,
        default_session_config=config,
        extensions=(
            Extension(id="test_tools", version="1", tools=tuple(built_in_tools(enabled=("echo",)))),
            Extension(
                id="observed-policy",
                version="1",
                event_commit=(observer,),
                tool_call=CallContributions(interceptors=(policy,)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**key, content="PRIVATE_USER_MESSAGE")
    assert (await runtime.run(**key)).state == RunState.WAITING
    waiting_history = await runtime.history(**key)
    request = next(
        item.event for item in waiting_history if isinstance(item.event, ApprovalRequestedEvent)
    )
    waiting_spans = exporter.get_finished_spans()
    assert any(span.attributes["dura_agent.event.id"] == request.event_id for span in waiting_spans)
    assert all(span.end_time is not None for span in waiting_spans)

    resumed_store = SqliteRuntimeStore(database)
    resumed_provider = Provider(ModelResponse(content="PRIVATE_FINAL_REPLY"))
    resumed = create_runtime(
        store=resumed_store,
        provider=resumed_provider,
        tool_executions=resumed_store,
        default_session_config=config,
        extensions=(
            Extension(id="test_tools", version="1", tools=tuple(built_in_tools(enabled=("echo",)))),
            Extension(
                id="observed-policy",
                version="1",
                event_commit=(OpenTelemetryObserver(tracer_provider=tracer_provider),),
                tool_call=CallContributions(interceptors=(policy,)),
            ),
        ),
    )
    await resumed.initialize()
    await resumed.restore(**key)
    assert exporter.get_finished_spans() == waiting_spans
    await resumed.submit_approval(
        **key,
        response=ApprovalResponse(
            request_id=request.request.request_id, actor_id="PRIVATE_ACTOR", approved=True
        ),
    )
    assert (await resumed.run(**key)).state == RunState.COMPLETED
    history = await resumed.history(**key)
    durable_events = {item.event.event_id: item for item in history}
    spans = exporter.get_finished_spans()
    observed_ids = [span.attributes["dura_agent.event.id"] for span in spans]
    assert len(observed_ids) == len(set(observed_ids))
    assert set(observed_ids) <= durable_events.keys()
    assert {
        "user_message",
        "reasoning",
        "operation_requested",
        "operation_started",
        "operation_completed",
        "approval_requested",
        "approval_resolved",
        "tool_call_finished",
    } <= {span.attributes["dura_agent.event.type"] for span in spans}
    for span in spans:
        committed = durable_events[span.attributes["dura_agent.event.id"]]
        assert span.attributes["dura_agent.event.index"] == committed.event_index
        assert span.attributes["dura_agent.event.type"] == committed.event.event_type
        assert span.attributes["dura_agent.session.id"] == committed.event.session_id
        assert "dura_agent.agent.id" not in span.attributes
        assert span.start_time == span.end_time
        assert "PRIVATE_" not in span.to_json()
        assert request.request.prompt not in span.to_json()
    assert "PRIVATE_" not in repr(reader.get_metrics_data())
    assert "PRIVATE_SYSTEM_PROMPT" in repr(first_provider.requests)
    assert "PRIVATE_USER_MESSAGE" in repr(first_provider.requests)
    assert "PRIVATE_TOOL_ARGUMENT" in repr(resumed_provider.requests)

    await resumed.restore(**key)
    assert (await resumed.run(**key)).state == RunState.IDLE
    assert exporter.get_finished_spans() == spans
    assert await resumed.history(**key) == history
    assert len(first_provider.requests) == len(resumed_provider.requests) == 1
