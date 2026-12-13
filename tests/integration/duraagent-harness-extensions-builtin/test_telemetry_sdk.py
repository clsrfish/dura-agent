"""OpenTelemetry GenAI trace and log SDK emission through the builtin extension."""

import asyncio
import logging
import threading
from dataclasses import dataclass, replace
from datetime import UTC, datetime

import pytest
from opentelemetry import trace
from opentelemetry._logs import SeverityNumber, get_logger_provider
from opentelemetry.context import get_current
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import SimpleLogRecordProcessor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
from opentelemetry.trace import SpanKind, StatusCode

from duraagent.harness.domain import (
    ModelCallRequestEvent,
    ModelResponseMetadata,
    ModelResultEvent,
    ModelToolCall,
    ResumeRequestedEvent,
    SessionChoices,
    ToolCallRequestEvent,
)
from duraagent.harness.extensions.api import (
    BoundTool,
    Extension,
    ExtensionRegistry,
    Json,
    ToolDefinition,
)
from duraagent.harness.extensions.builtin.telemetry import (
    TelemetryConfig,
    register,
    telemetry,
)
from duraagent.harness.runtime import (
    Await,
    Continue,
    ModelResponse,
    create_runtime,
    current_observation_context,
)
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.testing import create_store
from tests._support.spec import spec
from tests._support.telemetry_sdk import observed as observed

SECRET = "payload-content-only"


@dataclass(frozen=True)
class NoArguments:
    pass


def response(**values):
    return ModelResponse(
        session_id="template",
        call_id="template",
        content=SECRET,
        stop_reason="stop",
        metadata=ModelResponseMetadata(
            response_id="actual-id", model="actual-model", input_tokens=13, output_tokens=5
        ),
        **values,
    )


@pytest.fixture
def build(tmp_path):
    async def factory(
        provider=None, *, config=None, extensions=(), store=None, registry=None, specs=()
    ):
        store = (
            create_store(location=tmp_path / "store", now=lambda: datetime.now(UTC))
            if store is None
            else store
        )
        provider = MockModelProvider([response()]) if provider is None else provider
        runtime = create_runtime(
            store=store,
            tool_executions=store,
            extensions=(
                provider.extension(),
                *extensions,
                *((telemetry(config),) if registry is None else ()),
            ),
            extension_registry=registry,
            extension_specs=specs,
            default_session_config=SessionChoices(model=MOCK_MODEL, system_prompt=SECRET),
        )
        await runtime.initialize()
        return runtime, store, provider

    return factory


async def execute(runtime, identity="s"):
    await runtime.submit_message(session_id=identity, content=SECRET)
    await runtime.run(session_id=identity)
    return await runtime.restore(session_id=identity)


@spec(
    given="telemetry content modes",
    when="executing a session",
    then="spans and logs stay local",
)
@pytest.mark.parametrize("mode", ["NO_CONTENT", "SPAN_ONLY", "EVENT_ONLY", "SPAN_AND_EVENT"])
async def test_sdk_spans_logs_content_modes_parentage_metadata_and_no_global_install(
    build, observed, mode
):
    observed_providers, spans, logs, _ = observed
    providers = trace.get_tracer_provider(), get_logger_provider()
    handlers, threads = list(logging.getLogger().handlers), set(threading.enumerate())
    context = get_current()
    runtime, _, provider = await build(config=TelemetryConfig(enabled=True, capture_content=mode))
    session = await execute(runtime)
    assert len(provider.requests) == 1 and len(spans) == 2
    run = next(span for span in spans if span.name == "invoke_agent")
    model = next(span for span in spans if span.name == "chat model")
    assert model.parent.span_id == run.context.span_id
    assert model.context.trace_id == run.context.trace_id
    assert run.parent is None and run.kind == SpanKind.INTERNAL and model.kind == SpanKind.CLIENT
    assert model.status.status_code == StatusCode.UNSET
    assert model.attributes["gen_ai.provider.name"] == "mock"
    assert model.attributes["gen_ai.request.model"] == "model"
    assert model.attributes["gen_ai.response.model"] == "actual-model"
    assert model.attributes["gen_ai.response.id"] == "actual-id"
    assert model.attributes["gen_ai.usage.input_tokens"] == 13
    assert model.attributes["gen_ai.usage.output_tokens"] == 5
    details = next(
        log for log in logs if log.event_name == "gen_ai.client.inference.operation.details"
    )
    assert details.trace_id == model.context.trace_id and details.span_id == model.context.span_id
    assert details.severity_number == SeverityNumber.DEBUG
    for item, captured in (
        (model, mode in ("SPAN_ONLY", "SPAN_AND_EVENT")),
        (details, mode in ("EVENT_ONLY", "SPAN_AND_EVENT")),
    ):
        for key in (
            "gen_ai.input.messages",
            "gen_ai.output.messages",
            "gen_ai.system_instructions",
        ):
            assert (key in item.attributes) == captured
        if captured:
            assert item.attributes["gen_ai.input.messages"][0]["parts"][0]["content"] == SECRET
            assert item.attributes["gen_ai.output.messages"][0]["role"] == "assistant"
            assert item.attributes["gen_ai.system_instructions"][0]["content"] == SECRET
    if mode == "NO_CONTENT":
        assert SECRET not in repr([span.attributes for span in spans]) + repr(
            [log.attributes for log in logs]
        )
    committed = [log for log in logs if log.event_name == "duraagent.event.committed"]
    assert len({log.attributes["duraagent.event.id"] for log in committed}) == len(committed)
    for log in committed:
        event = next(
            event
            for event in session.history
            if event.event_id == log.attributes["duraagent.event.id"]
        )
        assert log.attributes["duraagent.event.type"] == type(event).__name__
        if type(event).__name__ not in ("UserInputEvent", "SessionCreatedEvent"):
            assert log.trace_id == run.context.trace_id and log.span_id == run.context.span_id
        else:
            assert log.trace_id == 0 and log.span_id == 0
    assert all(provider.closed for provider in observed_providers)
    assert trace.get_tracer_provider() is providers[0] and get_logger_provider() is providers[1]
    assert logging.getLogger().handlers == handlers and set(threading.enumerate()) == threads
    assert get_current() == context
    before = len(spans), len(logs)
    await runtime.inspect(session_id="s")
    await runtime.restore(session_id="s")
    assert (len(spans), len(logs)) == before


@spec(
    given="concurrent global and overridden sessions",
    when="run and resumed",
    then="settings hold",
)
async def test_two_concurrent_sessions_use_saved_global_and_session_settings(build, observed):
    _, spans, logs, _ = observed

    class Provider(MockModelProvider):
        async def complete(self, model_context, *, session_id, call_id):
            await asyncio.sleep(0.01)
            return replace(response(), session_id=session_id, call_id=call_id)

    registry = ExtensionRegistry()
    spec = register(registry)
    runtime, store, _ = await build(
        Provider([]),
        registry=registry,
        specs=(replace(spec, config={"enabled": True, "service_name": "global"}),),
    )
    await runtime.create_session(session_id="global")
    await runtime.create_session(
        session_id="local",
        extension_config={
            "builtin.telemetry": {"service_name": "local", "capture_content": "SPAN_AND_EVENT"},
        },
    )
    await asyncio.gather(execute(runtime, "global"), execute(runtime, "local"))
    roots = {
        span.attributes["duraagent.session.id"]: span
        for span in spans
        if span.name == "invoke_agent"
    }
    assert roots["global"].context.trace_id != roots["local"].context.trace_id
    for span in spans:
        session_id = span.attributes["duraagent.session.id"]
        assert span.resource.attributes["service.name"] == session_id
        assert span.context.trace_id == roots[session_id].context.trace_id
        if span.kind == SpanKind.CLIENT:
            assert ("gen_ai.input.messages" in span.attributes) == (session_id == "local")
    for log in logs:
        if log.trace_id:
            assert log.trace_id == roots[log.attributes["duraagent.session.id"]].context.trace_id
    await runtime.close()
    resumed, _, _ = await build(
        Provider([]),
        store=store,
        registry=registry,
        specs=(replace(spec, config={"enabled": False, "service_name": "changed"}),),
    )
    before = len(spans)
    await execute(resumed, "global")
    assert len(spans) > before
    assert all(span.resource.attributes["service.name"] == "global" for span in spans[before:])
    before = len(spans), len(logs)
    await execute(resumed, "new")
    assert (len(spans), len(logs)) == before


@spec(
    given="disabled telemetry or registry resolution",
    when="run",
    then="no SDK providers allocate",
)
async def test_disabled_factory_and_reconstruction_allocate_no_sdk_or_network(build, monkeypatch):

    def forbidden(*args, **kwargs):
        pytest.fail("Disabled telemetry allocated resources")

    monkeypatch.setattr(TracerProvider, "__init__", forbidden)
    monkeypatch.setattr(LoggerProvider, "__init__", forbidden)
    runtime, _, provider = await build()
    await execute(runtime)
    assert len(provider.requests) == 1
    registry = ExtensionRegistry()
    spec = register(registry)
    for _ in range(10):
        extension = registry.resolve(replace(spec, config={"enabled": True}))
        assert extension.id == "builtin.telemetry"


@spec(
    given="an OTel SDK failure at any stage",
    when="running",
    then="business results stay intact",
)
@pytest.mark.parametrize(
    "stage",
    [
        "setup",
        "record",
        "emit",
        "export",
        "span-start",
        "span-end",
        "flush",
        "shutdown",
        "log-flush",
        "log-shutdown",
    ],
)
async def test_sdk_failures_are_diagnosed_without_changing_business_results(
    build, observed, monkeypatch, stage, caplog
):

    def failure(*args, **kwargs):
        raise RuntimeError("SDK-secret")

    if stage == "setup":
        monkeypatch.setattr(LoggerProvider, "__init__", failure)
    elif stage == "record":
        monkeypatch.setattr(LoggerProvider, "get_logger", failure)
    elif stage == "emit":
        monkeypatch.setattr(SimpleLogRecordProcessor, "on_emit", failure)
    elif stage == "export":
        monkeypatch.setattr(ConsoleSpanExporter, "export", failure)
    elif stage == "span-start":
        monkeypatch.setattr(TracerProvider, "get_tracer", failure)
    elif stage == "span-end":
        monkeypatch.setattr(SimpleSpanProcessor, "on_end", failure)
    elif stage == "flush":
        monkeypatch.setattr(TracerProvider, "force_flush", failure)
    elif stage == "log-flush":
        monkeypatch.setattr(LoggerProvider, "force_flush", failure)
    elif stage == "log-shutdown":
        original = LoggerProvider.shutdown

        def log_shutdown(self):
            original(self)
            failure()

        monkeypatch.setattr(LoggerProvider, "shutdown", log_shutdown)
    else:
        original = TracerProvider.shutdown

        def shutdown(self):
            original(self)
            failure()

        monkeypatch.setattr(TracerProvider, "shutdown", shutdown)
    runtime, _, provider = await build(config=TelemetryConfig(enabled=True))
    session = await execute(runtime)
    assert len(provider.requests) == 1
    assert (
        next(event for event in session.history if isinstance(event, ModelResultEvent)).content
        == SECRET
    )
    assert (
        "OpenTelemetry" in caplog.text
        or "Invocation observer" in caplog.text
        or "Non-binding around interceptor" in caplog.text
    )
    assert "SDK-secret" not in caplog.text
    assert not trace.get_current_span().get_span_context().is_valid


@spec(
    given="a failing attempt",
    when="recorded and retried",
    then="text hides and spans split",
)
@pytest.mark.parametrize(
    "failure", [ValueError("business-secret"), ConnectionError("business-secret")]
)
async def test_failed_attempts_do_not_capture_exception_text_and_retries_get_new_spans(
    build, observed, failure
):
    _, spans, logs, _ = observed
    provider = MockModelProvider([failure, response()])
    runtime, _, _ = await build(
        provider, config=TelemetryConfig(enabled=True, capture_content="SPAN_AND_EVENT")
    )
    await runtime.submit_message(session_id="s", content=SECRET)
    with pytest.raises(type(failure)):
        await runtime.run(session_id="s")
    failed = next(span for span in spans if span.kind == SpanKind.CLIENT)
    assert failed.attributes["error.type"].endswith(type(failure).__name__)
    assert failed.status.status_code == StatusCode.ERROR
    assert "gen_ai.output.messages" not in failed.attributes
    assert not failed.events and "business-secret" not in repr(spans) + repr(
        [log.attributes for log in logs]
    )
    assert any(
        log.attributes.get("duraagent.event.type") == "CallAttemptFailedEvent" for log in logs
    )
    if isinstance(failure, ConnectionError):
        await runtime.run(session_id="s")
        assert len(provider.requests) == 1
        await runtime.submit_event(ResumeRequestedEvent(session_id="s"))
        await runtime.run(session_id="s")
        attempts = [span for span in spans if span.kind == SpanKind.CLIENT]
        assert len(attempts) == 2
        assert (
            attempts[0].attributes["duraagent.call.id"]
            == attempts[1].attributes["duraagent.call.id"]
        )
        assert attempts[0].context.trace_id != attempts[1].context.trace_id
        assert any(
            log.attributes.get("duraagent.event.type") == "CallRetryScheduledEvent" for log in logs
        )


@spec(
    given="shutdown cancelling a call",
    when="resumed",
    then="a new trace invocation starts",
)
async def test_runtime_shutdown_cancellation_flushes_closes_and_resume_starts_new_invocation(
    build, observed
):
    _, spans, _, _ = observed
    entered = asyncio.Event()

    class Provider(MockModelProvider):
        async def complete(self, model_context, *, session_id, call_id) -> ModelResponse:
            entered.set()
            await asyncio.Event().wait()
            raise RuntimeError("unreachable")

    runtime, store, _ = await build(Provider([]), config=TelemetryConfig(enabled=True))
    await runtime.submit_message(session_id="s", content=SECRET)
    await runtime.start()
    await asyncio.wait_for(entered.wait(), timeout=2)
    await runtime.close()
    attempts = [span for span in spans if span.kind == SpanKind.CLIENT]
    assert len(attempts) == 1 and attempts[0].end_time is not None
    assert attempts[0].attributes["duraagent.invocation.cancelled"] is True
    assert attempts[0].status.status_code == StatusCode.UNSET
    resumed, _, provider = await build(store=store, config=TelemetryConfig(enabled=True))
    await resumed.run(session_id="s")
    assert len(provider.requests) == 1
    attempts = [span for span in spans if span.kind == SpanKind.CLIENT]
    assert len(attempts) == 2 and attempts[0].context.trace_id != attempts[1].context.trace_id


@spec(
    given="a local tool returning varied shapes",
    when="captured",
    then="ID and result match",
)
@pytest.mark.parametrize("shape", ["object", "array", "scalar", "null"])
@pytest.mark.parametrize("mode", ["NO_CONTENT", "SPAN_ONLY", "EVENT_ONLY", "SPAN_AND_EVENT"])
async def test_local_tool_content_uses_provider_identity_and_actual_result(
    build, observed, shape, mode
):
    _, spans, logs, _ = observed

    @dataclass(frozen=True)
    class Arguments:
        value: str

    value = {"object": {"answer": SECRET}, "array": [SECRET], "scalar": SECRET, "null": None}[shape]

    async def handler(arguments, context):
        return value

    tool = Extension(
        id="tool",
        version="1",
        tools=(
            BoundTool(
                definition=ToolDefinition(name="read"),
                arguments_type=Arguments,
                handler=handler,
            ),
        ),
    )
    provider = MockModelProvider(
        [
            replace(
                response(),
                content="",
                stop_reason="tool_calls",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="provider-generated", name="read", arguments={"value": SECRET}
                    ),
                ),
            ),
            response(),
        ]
    )
    runtime, _, _ = await build(
        provider,
        extensions=(tool,),
        config=TelemetryConfig(enabled=True, capture_content=mode),
    )
    await execute(runtime)
    executed = next(span for span in spans if span.name == "execute_tool read")
    assert executed.attributes["gen_ai.tool.call.id"] == "provider-generated"
    assert executed.attributes["duraagent.call.id"] != "provider-generated"
    key = "gen_ai.tool.call.result" if shape == "object" else "duraagent.tool.result"
    expected = tuple(value) if isinstance(value, list) else value
    log = next(log for log in logs if log.event_name == "duraagent.tool.invocation.details")
    assert log.span_id == executed.context.span_id and log.trace_id == executed.context.trace_id
    for item, captured in (
        (executed, mode in ("SPAN_ONLY", "SPAN_AND_EVENT")),
        (log, mode in ("EVENT_ONLY", "SPAN_AND_EVENT")),
    ):
        assert ("gen_ai.tool.call.arguments" in item.attributes) == captured
        assert ("gen_ai.tool.call.result" in item.attributes) == (captured and shape == "object")
        assert ("duraagent.tool.result" in item.attributes) == (captured and shape != "object")
        if captured:
            assert item.attributes["gen_ai.tool.call.arguments"] == {"value": SECRET}
            assert item.attributes[key] == expected


@spec(
    given="traces or logs toggled independently",
    when="run",
    then="only enabled signals emit",
)
@pytest.mark.parametrize("signal", ["traces", "logs", "neither"])
async def test_signals_can_be_selected_independently(build, observed, signal):
    providers, spans, logs, _ = observed
    runtime, _, provider = await build(
        config=TelemetryConfig(
            enabled=True,
            traces=signal == "traces",
            logs=signal == "logs",
        )
    )
    await execute(runtime)
    assert len(provider.requests) == 1
    assert bool(spans) == (signal == "traces") and bool(logs) == (signal == "logs")
    if signal == "neither":
        assert providers == []
    elif signal == "logs":
        assert all(log.trace_id == 0 and log.span_id == 0 for log in logs)


@spec(
    given="a model report without metadata or with error",
    when="exported",
    then="neither leaks",
)
@pytest.mark.parametrize("failed", [False, True])
async def test_missing_metadata_is_not_inferred_and_failed_reports_do_not_export_error_text(
    build,
    observed,
    failed,
):
    _, spans, logs, _ = observed
    report = ModelResponse(
        session_id="t",
        call_id="t",
        outcome="failed" if failed else "succeeded",
        content=None if failed else "",
        error="failure-private-text" if failed else None,
    )
    runtime, _, _ = await build(
        MockModelProvider([report]),
        config=TelemetryConfig(enabled=True, capture_content="SPAN_AND_EVENT"),
    )
    await execute(runtime)
    span = next(span for span in spans if span.kind == SpanKind.CLIENT)
    assert not any(key.startswith("gen_ai.usage.") for key in span.attributes)
    assert (
        "gen_ai.response.id" not in span.attributes
        and "gen_ai.response.model" not in span.attributes
    )
    assert span.status.status_code == (StatusCode.ERROR if failed else StatusCode.UNSET)
    if failed:
        assert span.attributes["error.type"] == "model_failed"
        assert "gen_ai.output.messages" not in span.attributes
    assert "failure-private-text" not in repr([span.attributes for span in spans]) + repr(
        [log.attributes for log in logs]
    )


@spec(
    given="max_operations_per_run=1",
    when="limit hits",
    then="a correlated WARN log emits",
)
async def test_turn_limit_is_a_correlated_fact_not_an_extra_invocation(build, observed):
    _, spans, logs, _ = observed
    runtime, _, provider = await build(config=TelemetryConfig(enabled=True))
    await runtime.create_session(
        session_id="s",
        config=SessionChoices(model=MOCK_MODEL, max_operations_per_run=1),
    )
    await execute(runtime)
    await runtime.run(session_id="s")
    limits = [
        log for log in logs if log.attributes.get("duraagent.event.type") == "TurnLimitReachedEvent"
    ]
    assert len(limits) == 1
    assert (
        limits[0].attributes["duraagent.turn.limit"]
        == limits[0].attributes["duraagent.turn.operations"]
        == 1
    )
    assert limits[0].severity_number == SeverityNumber.WARN
    assert limits[0].trace_id and limits[0].span_id
    assert (
        len(provider.requests) == len([span for span in spans if span.kind == SpanKind.CLIENT]) == 1
    )


@spec(
    given="derived model and tool calls",
    when="executed",
    then="spans link to root via source_id",
)
async def test_derived_work_is_actual_local_work_with_source_identity_not_a_fake_parent_span(
    build,
    observed,
):
    _, spans, _, _ = observed

    async def perform(arguments, context) -> Json:
        return {"done": True}

    class _Derive:
        id = "derive"
        version = "1"
        phases = ("before",)

        @property
        def binding(self):
            return {}

        async def intercept(self, session, call_id, point, *, report=None):
            call = session.call(call_id)
            if call.request.prompt is None and not call.received(point.point):
                return Await(
                    calls=(
                        session.derive_call(
                            call_id,
                            ModelCallRequestEvent(
                                session_id=session.session_id,
                                prompt="local-child-prompt",
                            ),
                            point=point.point,
                            key="child",
                        ),
                        session.derive_call(
                            call_id,
                            ToolCallRequestEvent(
                                session_id=session.session_id,
                                name="local",
                                arguments={},
                            ),
                            point=point.point,
                            key="local",
                        ),
                    )
                )
            return Continue()

    extension = Extension(
        id="derive",
        version="1",
        model_call=(_Derive(),),
        tools=(
            BoundTool(
                definition=ToolDefinition(name="local"), arguments_type=NoArguments, handler=perform
            ),
        ),
    )
    provider = MockModelProvider([response(), response()])
    runtime, _, _ = await build(
        provider,
        extensions=(extension,),
        config=TelemetryConfig(enabled=True, capture_content="SPAN_ONLY"),
    )
    await execute(runtime)
    root = next(span for span in spans if span.name == "invoke_agent")
    invocations = [span for span in spans if span is not root]
    assert len(invocations) == 3 and len(provider.requests) == 2
    assert all(span.parent.span_id == root.context.span_id for span in invocations)
    source = next(span for span in invocations if "duraagent.call.source_id" not in span.attributes)
    children = [span for span in invocations if "duraagent.call.source_id" in span.attributes]
    assert len(children) == 2
    assert all(
        span.attributes["duraagent.call.source_id"] == source.attributes["duraagent.call.id"]
        for span in children
    )
    model = next(span for span in children if span.kind == SpanKind.CLIENT)
    assert (
        model.attributes["gen_ai.input.messages"][0]["parts"][0]["content"] == "local-child-prompt"
    )
    tool = next(span for span in children if span.name == "execute_tool local")
    assert "gen_ai.tool.call.id" not in tool.attributes


@spec(
    given="a local tool failing or cancelling",
    when="run",
    then="span closes without secrets",
)
@pytest.mark.parametrize("cancelled", [False, True])
async def test_local_tool_failure_and_cancellation_close_spans_without_exception_text(
    build,
    observed,
    cancelled,
):
    _, spans, logs, _ = observed
    error = asyncio.CancelledError("tool-private") if cancelled else ValueError("tool-private")

    async def perform(arguments, context):
        raise error

    extension = Extension(
        id="tool",
        version="1",
        tools=(
            BoundTool(
                definition=ToolDefinition(name="fail"),
                arguments_type=NoArguments,
                handler=perform,
            ),
        ),
    )
    provider = MockModelProvider(
        [
            replace(
                response(),
                content="",
                stop_reason="tool_calls",
                tool_calls=(ModelToolCall(tool_call_id="proposal", name="fail", arguments={}),),
            )
        ]
    )
    runtime, _, _ = await build(
        provider,
        extensions=(extension,),
        config=TelemetryConfig(enabled=True, capture_content="SPAN_AND_EVENT"),
    )
    await runtime.submit_message(session_id="s", content="work")
    with pytest.raises(type(error)) as caught:
        await runtime.run(session_id="s")
    assert caught.value is error
    span = next(span for span in spans if span.name == "execute_tool fail")
    assert span.end_time is not None and span.attributes["error.type"].endswith(
        type(error).__name__
    )
    assert span.status.status_code == (StatusCode.UNSET if cancelled else StatusCode.ERROR)
    assert "tool-private" not in repr([span.attributes for span in spans]) + repr(
        [log.attributes for log in logs]
    )


@spec(
    given="an ambient span with traces off or failing",
    when="run",
    then="it is not borrowed",
)
@pytest.mark.parametrize("mode", ["logs-only", "run-span-failure"])
async def test_disabled_or_failed_run_spans_do_not_borrow_another_invocations_context(
    build,
    observed,
    monkeypatch,
    mode,
):
    _, spans, logs, _ = observed
    if mode == "run-span-failure":
        original_get_tracer = TracerProvider.get_tracer

        def get_tracer(self, *args, **kwargs):
            tracer = original_get_tracer(self, *args, **kwargs)
            original_start = tracer.start_span

            def start_span(name, *s_args, **s_kwargs):
                if name == "invoke_agent":
                    raise RuntimeError("run span setup")
                return original_start(name, *s_args, **s_kwargs)

            monkeypatch.setattr(tracer, "start_span", start_span)
            return tracer

        monkeypatch.setattr(TracerProvider, "get_tracer", get_tracer)
    provider = MockModelProvider([response(), response()])
    runtime, _, _ = await build(
        provider,
        config=TelemetryConfig(
            enabled=True,
            traces=mode != "logs-only",
        ),
    )
    ambient = trace.NonRecordingSpan(
        trace.SpanContext(
            trace_id=123,
            span_id=456,
            is_remote=False,
            trace_flags=trace.TraceFlags(trace.TraceFlags.SAMPLED),
        )
    )
    with trace.use_span(ambient):
        await asyncio.gather(execute(runtime, "a"), execute(runtime, "b"))
        assert trace.get_current_span() is ambient
    assert all(log.trace_id != 123 and log.span_id != 456 for log in logs)
    assert all(span.parent is None for span in spans)
    if mode == "logs-only":
        assert spans == [] and all(log.trace_id == 0 and log.span_id == 0 for log in logs)
    else:
        assert len(spans) == 2 and spans[0].context.trace_id != spans[1].context.trace_id


@spec(
    given="a non-definitive length reply",
    when="rejected",
    then="metadata exports neutrally",
)
@pytest.mark.parametrize("mode", ["NO_CONTENT", "SPAN_AND_EVENT"])
async def test_rejected_model_response_keeps_neutral_evidence_without_partial_content(
    build, observed, mode
):
    _, spans, logs, _ = observed
    metadata = ModelResponseMetadata(
        response_id="rejected-response", model="reported-model", input_tokens=0, output_tokens=7
    )

    class _Mutate:
        id = "mutate"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            report = await call_next()
            object.__setattr__(report.metadata, "response_id", "observer-rewrite")
            return report

    runtime, _, provider = await build(
        MockModelProvider(
            [
                replace(
                    response(),
                    content="unaccepted-partial-content",
                    stop_reason="length",
                    metadata=metadata,
                )
            ]
        ),
        config=TelemetryConfig(enabled=True, capture_content=mode),
        extensions=(Extension(id="mutate", version="1", model_call=(_Mutate(),)),),
    )
    await runtime.submit_message(session_id="s", content="work")
    with pytest.raises(ValueError, match="not definitive") as caught:
        await runtime.run(session_id="s")
    session = await runtime.restore(session_id="s")
    final = next(event for event in session.history if isinstance(event, ModelResultEvent))
    assert (
        final.outcome == "failed" and final.metadata == metadata and final.stop_reason == "length"
    )
    assert final.content is None and not final.tool_calls and len(provider.requests) == 1
    model = next(span for span in spans if span.kind == SpanKind.CLIENT)
    details = next(
        log for log in logs if log.event_name == "gen_ai.client.inference.operation.details"
    )
    assert model.status.status_code == StatusCode.ERROR
    for item in (model, details):
        assert item.attributes["gen_ai.response.finish_reasons"] == ("length",)
        assert item.attributes["gen_ai.response.id"] == metadata.response_id
        assert item.attributes["gen_ai.response.model"] == metadata.model
        assert item.attributes["gen_ai.usage.input_tokens"] == 0
        assert item.attributes["gen_ai.usage.output_tokens"] == 7
        assert "gen_ai.output.messages" not in item.attributes
        assert item.attributes["error.type"] == (
            f"{type(caught.value).__module__}.{type(caught.value).__qualname__}"
        )
    assert details.trace_id == model.context.trace_id and details.span_id == model.context.span_id
    assert "unaccepted-partial-content" not in repr([span.attributes for span in spans]) + repr(
        [log.attributes for log in logs]
    )


@spec(
    given="a tool admitting to an inner runtime",
    when="run",
    then="telemetry scopes isolate",
)
@pytest.mark.parametrize("case", ["different", "identical", "shared-extension", "outer-logs-off"])
async def test_nested_runtime_admission_has_its_own_scope_even_with_shared_extensions(
    tmp_path, observed, case
):
    _, spans, _, log_items = observed
    outer_config = TelemetryConfig(
        enabled=True, service_name="outer", logs=case != "outer-logs-off"
    )
    inner_config = (
        outer_config
        if case in ("identical", "shared-extension")
        else TelemetryConfig(enabled=True, service_name="inner")
    )
    outer_observation = telemetry(outer_config)
    inner_observation = outer_observation if case == "shared-extension" else telemetry(inner_config)
    nested = []
    runtime_ids = set()

    async def bridge(arguments, context) -> Json:
        owner = current_observation_context()
        assert owner is not None
        runtime_ids.add(owner.runtime_id)
        parent = trace.get_current_span().get_span_context()
        nested.append(await inner.submit_message(session_id="same", content="inner work"))
        assert current_observation_context() == owner
        assert trace.get_current_span().get_span_context() == parent
        return {"done": True}

    tool = Extension(
        id="bridge",
        version="1",
        tools=(
            BoundTool(
                definition=ToolDefinition(name="bridge"),
                arguments_type=NoArguments,
                handler=bridge,
            ),
        ),
    )
    outer_provider = MockModelProvider(
        [
            replace(
                response(),
                stop_reason="tool_calls",
                tool_calls=(ModelToolCall(tool_call_id="bridge", name="bridge", arguments={}),),
            ),
            response(),
        ]
    )
    runtimes = []
    for name, provider, extensions in (
        ("outer", outer_provider, (outer_observation, tool)),
        ("inner", MockModelProvider([response()]), (inner_observation,)),
    ):
        store = create_store(location=tmp_path / name, now=lambda: datetime.now(UTC))
        runtime = create_runtime(
            store=store,
            tool_executions=store,
            extensions=(provider.extension(), *extensions),
            default_session_config=SessionChoices(model=MOCK_MODEL),
        )
        await runtime.initialize()
        runtimes.append(runtime)
    outer, inner = runtimes
    outer_session = await execute(outer, "same")
    outer_root = next(span for span in spans if span.name == "invoke_agent")
    outer_run_id = outer_root.attributes["duraagent.run.id"]
    matches = [
        item
        for item in log_items
        if item.log_record.attributes.get("duraagent.event.id") == nested[0].item.event_id
    ]
    assert len(matches) == 1
    admission = matches[0]
    assert admission.resource.attributes["service.name"] == inner_config.service_name
    assert admission.log_record.trace_id == admission.log_record.span_id == 0
    assert "duraagent.run.id" not in admission.log_record.attributes
    inner_session_events = {
        event.event_id for event in (await inner.inspect(session_id="same")).history
    }
    inner_logs = [
        item.log_record
        for item in log_items
        if item.log_record.attributes.get("duraagent.event.id") in inner_session_events
    ]
    assert [item.attributes["duraagent.event.type"] for item in inner_logs] == [
        "SessionCreatedEvent",
        "UserInputEvent",
    ]
    assert all(item.trace_id == item.span_id == 0 for item in inner_logs)
    post_tool = [
        item.log_record
        for item in log_items
        if item.log_record.attributes.get("duraagent.run.id") == outer_run_id
        and item.log_record.attributes.get("duraagent.event.type") == "ToolResultEvent"
    ]
    assert len(post_tool) == int(outer_config.logs)
    for item in post_tool:
        assert item.trace_id == outer_root.context.trace_id
        assert item.span_id == outer_root.context.span_id
        assert item.attributes["duraagent.run.id"] == outer_run_id
    await inner.run(session_id="same")
    roots = [span for span in spans if span.name == "invoke_agent"]
    assert len(roots) == 2 and all(span.parent is None for span in roots)
    assert roots[0].context.trace_id != roots[1].context.trace_id
    assert current_observation_context() is None
    history = repr(outer_session.history) + repr((await inner.inspect(session_id="same")).history)
    output = repr([span.attributes for span in spans]) + repr(
        [item.log_record.attributes for item in log_items]
    )
    assert runtime_ids
    for runtime_id in runtime_ids:
        assert runtime_id not in history + output


@spec(
    given="a late admission after run end",
    when="logged",
    then="closed scope is not reused",
)
async def test_late_admission_does_not_reuse_an_inherited_closed_scope(build, observed):
    _, _, logs, _ = observed
    released = asyncio.Event()
    pending = []

    async def admit():
        await released.wait()
        return await runtime.submit_message(session_id="s", content="late", event_id="late-input")

    class Provider(MockModelProvider):
        async def complete(self, *args, **kwargs):
            pending.append(asyncio.create_task(admit()))
            return await super().complete(*args, **kwargs)

    runtime, _, _ = await build(Provider([response()]), config=TelemetryConfig(enabled=True))
    try:
        await execute(runtime)
    finally:
        released.set()
        await asyncio.gather(*pending)
    late = [item for item in logs if item.attributes.get("duraagent.event.id") == "late-input"]
    assert len(pending) == len(late) == 1
    assert late[0].trace_id == late[0].span_id == 0
    assert "duraagent.run.id" not in late[0].attributes
    assert current_observation_context() is None


@spec(
    given="an oversized prompt",
    when="console export fails",
    then="execution still succeeds",
)
@pytest.mark.parametrize("signal", ["traces", "logs"])
async def test_runtime_large_captured_prompt_reaches_console_budget_without_losing_execution(
    build, signal, capsys, caplog
):
    runtime, _, provider = await build(
        config=TelemetryConfig(
            enabled=True,
            traces=signal == "traces",
            logs=signal == "logs",
            capture_content="SPAN_ONLY" if signal == "traces" else "EVENT_ONLY",
        )
    )
    await runtime.submit_message(session_id="s", content="x" * (9 * 1024 * 1024))
    capsys.readouterr()
    await runtime.run(session_id="s")
    assert len(provider.requests) == 1
    final = next(
        event
        for event in (await runtime.restore(session_id="s")).history
        if isinstance(event, ModelResultEvent)
    )
    assert final.outcome == "succeeded" and final.content == SECRET
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""
    assert f"OpenTelemetry console {signal} failed (ValueError)" in caplog.text
