import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from execution_helpers import (
    confirmation_tool,
    model_result,
    submit_confirmation,
    tool_call_request,
)

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.execution import ModelRequest
from dura_agent.core.session.events import (
    CallAwaitingEvent,
    CallRequestedEvent,
    Event,
    ExtensionEvent,
    ModelCallFinishedEvent,
    ModelCallRequestedEvent,
    SessionStartedEvent,
    ToolCallAwaitingEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    UserMessageEvent,
)
from dura_agent.core.session.models import AgentSessionConfig
from dura_agent.core.tools.contracts import ToolCall, ToolDispatch
from dura_agent.extensions.builtin.hitl import ApprovalConfig, ApprovalInterceptor
from dura_agent.extensions.builtin.tools import built_in_tools
from dura_agent.extensions.contracts import CallContributions, Extension
from dura_agent.runtime.contracts import CallContext, ModelProvider
from dura_agent.runtime.storage import EventEnvelope

try:
    from opentelemetry import metrics, trace
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.sdk.trace.sampling import ALWAYS_OFF

    from dura_agent.extensions.builtin.opentelemetry import EventTelemetry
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
    tuple[EventTelemetry, InMemorySpanExporter, InMemoryMetricReader, TracerProvider]
]:
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[reader])
    observer = EventTelemetry(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
    )
    yield observer, exporter, reader, tracer_provider
    tracer_provider.shutdown()
    meter_provider.shutdown()


async def test_finite_event_spans_link_actual_cause_and_keep_durable_ids(telemetry) -> None:
    observer, exporter, _, _ = telemetry
    requested = (
        tool_call_request(session_id="session", operation_id="operation", name="echo")
    ).model_copy(
        update={"session_id": "session", "event_id": "requested", "correlation_id": "correlation"}
    )
    dispatched = ToolCallDispatchedEvent(
        session_id="session",
        event_id="dispatched",
        causation_id=requested.event_id,
        tool_call_id="operation",
        tool_name="echo",
        tool_version="1",
        operation_fingerprint=requested.fingerprint,
        request=ToolDispatch(request_id="request", arguments={}),
    )
    await observer(envelope(requested), call_next=event_terminal)
    await observer(envelope(dispatched, 1), call_next=event_terminal)

    first, second = exporter.get_finished_spans()
    assert first.name == "dura_agent.event.tool_call_requested"
    assert first.start_time == first.end_time == 1767225600000000000
    assert second.start_time == second.end_time
    assert first.parent is None and second.parent is None
    assert first.attributes["dura_agent.operation.id"] == "operation"
    assert first.attributes["dura_agent.operation.kind"] == "tool"
    assert "dura_agent.event.schema_version" not in first.attributes
    assert first.attributes["dura_agent.event.correlation_id"] == "correlation"
    assert second.attributes["dura_agent.event.causation_id"] == "requested"
    assert second.attributes["dura_agent.tool.request_id"] == "request"
    assert second.attributes["dura_agent.event.index"] == 1
    assert second.links[0].context == first.context
    assert second.links[0].context.is_valid


async def test_input_expiry_retains_request_correlation(telemetry) -> None:
    observer, exporter, _, _ = telemetry
    await observer(
        envelope(
            ToolCallFinishedEvent(
                session_id="session",
                request_id="request",
                tool_call_id="operation",
                outcome="failed",
                result="tool call expired",
            )
        ),
        call_next=event_terminal,
    )
    span = exporter.get_finished_spans()[0]
    assert span.name == "dura_agent.event.tool_call_finished"
    assert span.attributes["dura_agent.tool.request_id"] == "request"
    assert span.attributes["dura_agent.operation.id"] == "operation"


async def test_event_dependency_links_include_each_prerequisite_once(telemetry):
    observer, exporter, _, _ = telemetry
    for event_id in ("first", "second"):
        await observer(
            envelope(UserMessageEvent(session_id="session", event_id=event_id, content="hidden")),
            call_next=event_terminal,
        )
    await observer(
        envelope(
            UserMessageEvent(
                session_id="session",
                content="hidden",
                dependencies=("first", "second"),
                causation_id="second",
            )
        ),
        call_next=event_terminal,
    )
    first, second, dependent = exporter.get_finished_spans()
    assert dependent.attributes["dura_agent.event.dependencies"] == ("first", "second")
    assert [link.context for link in dependent.links] == [first.context, second.context]


@pytest.mark.parametrize("sibling_cause", [False, True])
async def test_child_audit_links_the_parent_request_and_immediate_cause_once(
    telemetry, sibling_cause
):
    observer, exporter, _, _ = telemetry
    parent = ModelCallRequestedEvent(session_id="session")
    await observer(envelope(parent), call_next=event_terminal)
    cause = parent
    if sibling_cause:
        cause = tool_call_request(
            session_id="session",
            name="prepare",
            parent_event_id=parent.event_id,
            child_key="first",
            causation_id=parent.event_id,
        )
        await observer(envelope(cause, 1), call_next=event_terminal)
    child = tool_call_request(
        session_id="session",
        name="prepare",
        parent_event_id=parent.event_id,
        child_key="second",
        causation_id=cause.event_id,
        dependencies=(cause.event_id,) if sibling_cause else (),
    )
    await observer(envelope(child, 2), call_next=event_terminal)
    spans = exporter.get_finished_spans()
    audit = spans[-1]
    expected = [spans[1].context, spans[0].context] if sibling_cause else [spans[0].context]
    assert [link.context for link in audit.links] == expected
    assert audit.attributes["dura_agent.event.parent_id"] == parent.event_id
    assert "dura_agent.operation.parent_id" not in audit.attributes
    assert audit.parent is None and audit.start_time == audit.end_time


@pytest.mark.parametrize("missing", ["restart", "evicted", "foreign"])
async def test_child_audit_keeps_parent_ids_without_inventing_span_links(telemetry, missing):
    _, exporter, _, provider = telemetry
    observer = EventTelemetry(tracer_provider=provider, causal_cache_size=1)
    parent = ModelCallRequestedEvent(session_id="foreign" if missing == "foreign" else "session")
    if missing != "restart":
        await observer(envelope(parent), call_next=event_terminal)
    if missing == "evicted":
        await observer(
            envelope(UserMessageEvent(session_id="session", content="evict")),
            call_next=event_terminal,
        )
    child = tool_call_request(
        session_id="session",
        name="prepare",
        parent_event_id=parent.event_id,
        child_key="child",
    )
    await observer(envelope(child), call_next=event_terminal)
    span = exporter.get_finished_spans()[-1]
    assert span.links == ()
    assert span.attributes["dura_agent.event.parent_id"] == parent.event_id


async def test_completion_after_restart_needs_no_started_span(telemetry) -> None:
    observer, exporter, _, _ = telemetry
    completed = ToolCallAwaitingEvent(
        session_id="session",
        event_id="completed",
        causation_id="started-before-restart",
        operation_id="operation",
        operation_fingerprint="fingerprint",
        dependencies=("original-request",),
        error="tool outcome is unknown",
    )
    await observer(envelope(completed), call_next=event_terminal)
    (span,) = exporter.get_finished_spans()
    assert span.end_time is not None
    assert span.links == ()
    assert span.attributes["dura_agent.event.causation_id"] == "started-before-restart"
    assert span.attributes["dura_agent.operation.id"] == "operation"
    assert span.attributes["dura_agent.event.dependencies"] == ("original-request",)
    assert "dura_agent.operation.wait_kind" not in span.attributes
    assert "dura_agent.operation.outcome" not in span.attributes


@pytest.mark.parametrize("cache_size", [0, 1])
async def test_causal_cache_is_bounded(telemetry, cache_size: int) -> None:
    _, exporter, _, tracer_provider = telemetry
    observer = EventTelemetry(tracer_provider=tracer_provider, causal_cache_size=cache_size)
    await observer(
        envelope(
            SessionStartedEvent(
                session_id="session",
                event_id="first",
                config=AgentSessionConfig(max_operations_per_run=32),
            )
        ),
        call_next=event_terminal,
    )
    await observer(
        envelope(
            SessionStartedEvent(
                session_id="session",
                event_id="second",
                config=AgentSessionConfig(max_operations_per_run=32),
            ),
            1,
        ),
        call_next=event_terminal,
    )
    await observer(
        envelope(
            UserMessageEvent(session_id="session", causation_id="first", content="hidden"),
            2,
        ),
        call_next=event_terminal,
    )
    assert exporter.get_finished_spans()[-1].links == ()
    assert len(observer._contexts) <= cache_size


@pytest.mark.parametrize("reference", ["causation_id", "dependencies"])
async def test_causal_links_do_not_cross_session_boundaries(telemetry, reference) -> None:
    observer, exporter, _, _ = telemetry
    await observer(
        envelope(
            SessionStartedEvent(
                session_id="one",
                event_id="cause",
                config=AgentSessionConfig(max_operations_per_run=32),
            ),
        ),
        call_next=event_terminal,
    )
    await observer(
        envelope(
            UserMessageEvent(
                session_id="two",
                content="hidden",
                **{reference: ("cause",) if reference == "dependencies" else "cause"},
            ),
        ),
        call_next=event_terminal,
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
            ),
            call_next=event_terminal,
        )
    span = exporter.get_finished_spans()[0]
    assert span.name == "dura_agent.event.session_started"
    assert span.parent is None
    assert span.links == ()


@pytest.mark.parametrize(
    "event",
    [
        UserMessageEvent(session_id="session", content="PRIVATE_MESSAGE"),
        ModelCallFinishedEvent(
            session_id="session",
            operation_id="model-operation",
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
        (
            tool_call_request(
                session_id="session",
                operation_id="operation",
                name="PRIVATE_OPERATION_NAME",
                arguments={"secret": "PRIVATE_ARGUMENT"},
            )
        ).model_copy(
            update={
                "session_id": "session",
                "parent_event_id": "parent-request",
                "child_key": "PRIVATE_CONTINUATION",
                "source_id": "PRIVATE_CREATOR",
            }
        ),
        ToolCallAwaitingEvent(
            session_id="session",
            operation_id="operation",
            operation_fingerprint="PRIVATE_FINGERPRINT",
            dependencies=("request",),
        ),
        ExtensionEvent(
            session_id="session",
            operation_id="operation",
            source_id="extension",
            source_version="1",
            hook="tool_call",
            phase="input",
            name="PRIVATE_EVENT_NAME",
            value={"secret": "PRIVATE_PAYLOAD"},
            in_reply_to="request",
        ),
        ToolCallFinishedEvent(
            session_id="session",
            tool_call_id="call",
            outcome="failed",
            result={"secret": "PRIVATE_RESULT"},
        ),
        ToolCallAwaitingEvent(
            session_id="session",
            operation_id="operation",
            operation_fingerprint="PRIVATE_FINGERPRINT",
            dependencies=("request",),
            error="PRIVATE_ERROR",
        ),
        ToolCallFinishedEvent(
            session_id="session",
            request_id="request",
            tool_call_id="operation",
            outcome="succeeded",
            result={"approved": True},
        ),
        ToolCallDispatchedEvent(
            session_id="session",
            request=ToolDispatch(
                request_id="request",
                arguments={"prompt": "PRIVATE_PROMPT"},
                result_schema={"type": "string"},
            ),
            tool_call_id="call",
            tool_name="ask_user",
            tool_version="1",
            operation_fingerprint="PRIVATE_FINGERPRINT",
        ),
        ToolCallFinishedEvent(
            session_id="session",
            tool_call_id="call",
            request_id="request",
            received_at=datetime.now(UTC),
            outcome="succeeded",
            result="PRIVATE_REPLY",
        ),
    ],
)
async def test_private_payloads_are_never_exported(telemetry, event: Event) -> None:
    observer, exporter, reader, _ = telemetry
    await observer(envelope(event), call_next=event_terminal)
    (span,) = exporter.get_finished_spans()
    assert span.events == ()
    assert "PRIVATE_" not in repr(dict(span.attributes))
    assert "PRIVATE_" not in span.name
    assert "PRIVATE_" not in repr(reader.get_metrics_data())
    if isinstance(event, CallRequestedEvent):
        assert span.attributes["dura_agent.event.parent_id"] == "parent-request"
        assert span.attributes["dura_agent.operation.id"] == "operation"
    if isinstance(event, ExtensionEvent):
        assert span.attributes["dura_agent.extension.request_id"] == "request"
    if isinstance(event, CallAwaitingEvent):
        assert span.attributes["dura_agent.event.dependencies"] == ("request",)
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
        ),
        call_next=event_terminal,
    )
    for outcome in ("succeeded", "failed"):
        await observer(
            envelope(
                ToolCallFinishedEvent(
                    session_id="session",
                    tool_call_id="operation",
                    outcome=outcome,
                    result="result",
                )
            ),
            call_next=event_terminal,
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
        "tool_call_finished": 2,
    }
    outcomes = exported["dura_agent.operations.completed"].data.data_points
    assert {
        point.attributes["dura_agent.operation.outcome"]: point.value for point in outcomes
    } == {"succeeded": 1, "failed": 1}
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
        ),
        call_next=event_terminal,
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
        ),
        call_next=event_terminal,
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
        ),
        call_next=event_terminal,
    )
    assert len(exporter.get_finished_spans()) == 1


async def test_exporter_local_cancellation_does_not_interrupt_the_pipeline(
    telemetry, monkeypatch
) -> None:
    observer, _, _, _ = telemetry
    delivered = []

    def cancel(*args, **kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr(observer._events, "add", cancel)

    async def following(event):
        delivered.append(event)

    await observer(
        envelope(
            SessionStartedEvent(
                session_id="session", config=AgentSessionConfig(max_operations_per_run=32)
            )
        ),
        call_next=following,
    )
    assert len(delivered) == 1


async def test_event_telemetry_propagates_downstream_cancellation(telemetry) -> None:
    middleware, _, _, _ = telemetry

    async def cancelled(event):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await middleware(
            envelope(
                SessionStartedEvent(
                    session_id="session", config=AgentSessionConfig(max_operations_per_run=32)
                )
            ),
            cancelled,
        )


async def test_missing_providers_are_local_noops(telemetry) -> None:
    _, exporter, _, _ = telemetry
    tracer_provider = trace.get_tracer_provider()
    meter_provider = metrics.get_meter_provider()
    observer = EventTelemetry()
    await observer(
        envelope(
            SessionStartedEvent(
                session_id="session", config=AgentSessionConfig(max_operations_per_run=32)
            )
        ),
        call_next=event_terminal,
    )
    assert trace.get_tracer_provider() is tracer_provider
    assert metrics.get_meter_provider() is meter_provider
    assert not observer._contexts
    assert exporter.get_finished_spans() == ()


async def test_unsampled_span_contexts_are_not_cached_or_fabricated() -> None:
    provider = TracerProvider(sampler=ALWAYS_OFF)
    observer = EventTelemetry(tracer_provider=provider)
    try:
        await observer(
            envelope(
                SessionStartedEvent(
                    session_id="session",
                    event_id="cause",
                    config=AgentSessionConfig(max_operations_per_run=32),
                )
            ),
            call_next=event_terminal,
        )
        assert not observer._contexts
    finally:
        provider.shutdown()


def test_negative_cache_size_is_rejected() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        EventTelemetry(causal_cache_size=-1)


async def test_runtime_traces_committed_history_through_approval_without_replay(
    telemetry, tmp_path: Path
) -> None:
    observer, exporter, reader, tracer_provider = telemetry
    database = tmp_path / "telemetry.db"
    key = {"session_id": "session"}
    policy = ApprovalInterceptor(config=ApprovalConfig(approval_tools=("echo",)))
    config = AgentSessionConfig(max_operations_per_run=8, system_prompt="PRIVATE_SYSTEM_PROMPT")

    class Provider(ModelProvider):
        def __init__(self, response: ModelCallFinishedEvent) -> None:
            self.response = response
            self.requests: list[ModelRequest] = []

        async def complete(self, context: CallContext) -> ModelCallFinishedEvent:
            request = context.model_request
            assert request is not None
            assert not self.requests, "restore or idle run must not invoke the model"
            self.requests.append(request)
            return self.response.model_copy(
                update={
                    "session_id": context.session_id,
                    "operation_id": context.operation.operation_id,
                }
            )

    first_provider = Provider(
        model_result(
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
                tools=(confirmation_tool(),),
                event_commit=(observer,),
                tool_call=CallContributions(interceptors=(policy,)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**key, content="PRIVATE_USER_MESSAGE")
    await runtime.run(**key)
    waiting_history = await runtime.history(**key)
    request = next(
        item.event for item in waiting_history if isinstance(item.event, ToolCallDispatchedEvent)
    )
    waiting_spans = exporter.get_finished_spans()
    assert any(span.attributes["dura_agent.event.id"] == request.event_id for span in waiting_spans)
    assert all(span.end_time is not None for span in waiting_spans)

    resumed_store = SqliteRuntimeStore(database)
    resumed_provider = Provider(model_result(content="PRIVATE_FINAL_REPLY"))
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
                tools=(confirmation_tool(),),
                event_commit=(EventTelemetry(tracer_provider=tracer_provider),),
                tool_call=CallContributions(interceptors=(policy,)),
            ),
        ),
    )
    await resumed.initialize()
    await resumed.restore(**key)
    assert exporter.get_finished_spans() == waiting_spans
    await submit_confirmation(
        resumed, **key, **dict(request_id=request.request.request_id, approved=True)
    )
    await resumed.run(**key)
    history = await resumed.history(**key)
    durable_events = {item.event.event_id: item for item in history}
    spans = exporter.get_finished_spans()
    observed_ids = [span.attributes["dura_agent.event.id"] for span in spans]
    assert len(observed_ids) == len(set(observed_ids))
    assert set(observed_ids) <= durable_events.keys()
    assert {
        "user_message",
        "model_call_finished",
        "model_call_requested",
        "tool_call_requested",
        "tool_call_dispatched",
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
        assert request.request.arguments["prompt"] not in span.to_json()
    assert "PRIVATE_" not in repr(reader.get_metrics_data())
    assert "PRIVATE_SYSTEM_PROMPT" in repr(first_provider.requests)
    assert "PRIVATE_USER_MESSAGE" in repr(first_provider.requests)
    assert "PRIVATE_TOOL_ARGUMENT" in repr(resumed_provider.requests)

    await resumed.restore(**key)
    await resumed.run(**key)
    assert exporter.get_finished_spans() == spans
    assert await resumed.history(**key) == history
    assert len(first_provider.requests) == len(resumed_provider.requests) == 1


async def event_terminal(envelope):
    pass
