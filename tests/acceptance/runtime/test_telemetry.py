"""Actual local OTLP, optional execution bindings and external wait/recovery behavior."""

import asyncio
import json
from dataclasses import dataclass, replace
from time import monotonic

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
    ExportLogsServiceResponse,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)

from duraagent.harness.codec import decode_event
from duraagent.harness.domain import (
    ModelResponseMetadata,
    ModelResultEvent,
    ModelToolCall,
    ToolCallRequestEvent,
    ToolResultEvent,
)
from duraagent.harness.extensions.api import (
    BoundTool,
    Extension,
    ExtensionRegistry,
    ToolDefinition,
)
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.extensions.builtin.telemetry import TelemetryConfig, register, telemetry
from duraagent.harness.runtime import ModelResponse, SessionAlreadyExistsError, SessionBindingError
from duraagent.harness.testing import MockModelProvider
from duraagent.services.application.runtime import RuntimeEndpoint

pytestmark = pytest.mark.acceptance


@pytest.fixture
async def collector(monkeypatch):
    requests = []
    behavior = {"status": 200, "delay": 0, "partial": False}

    async def receive(request):
        data = await request.read()
        message = (
            ExportTraceServiceRequest.FromString(data)
            if request.path == "/v1/traces"
            else ExportLogsServiceRequest.FromString(data)
        )
        requests.append((request.path, dict(request.headers), data, message))
        await asyncio.sleep(behavior["delay"])
        if behavior["status"] != 200:
            return web.Response(status=behavior["status"], text="collector-private-error")
        response = (
            ExportTraceServiceResponse()
            if request.path == "/v1/traces"
            else ExportLogsServiceResponse()
        )
        if behavior["partial"]:
            response.partial_success.error_message = "collector-private-error"
        encoded = response.SerializeToString()
        stream = web.StreamResponse(headers={"Content-Type": "application/x-protobuf"})
        await stream.prepare(request)
        for byte in encoded:
            await stream.write(bytes([byte]))
            await asyncio.sleep(0)
        await stream.write_eof()
        return stream

    app = web.Application()
    app.router.add_post("/v1/{signal:traces|logs}", receive)
    for signal in ("TRACES", "LOGS"):
        monkeypatch.delenv(f"OTEL_EXPORTER_OTLP_{signal}_ENDPOINT", raising=False)
        monkeypatch.delenv(f"OTEL_EXPORTER_OTLP_{signal}_HEADERS", raising=False)
    async with TestServer(app, host="127.0.0.1") as server:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", str(server.make_url("/")).rstrip("/"))
        monkeypatch.setenv(
            "OTEL_EXPORTER_OTLP_HEADERS", "Authorization=Bearer%20test-only-otlp-secret"
        )
        yield requests, behavior


def spans(requests):
    return [
        span
        for path, _, _, message in requests
        if path == "/v1/traces"
        for resource in message.resource_spans
        for scope in resource.scope_spans
        for span in scope.spans
    ]


def logs(requests):
    return [
        log
        for path, _, _, message in requests
        if path == "/v1/logs"
        for resource in message.resource_logs
        for scope in resource.scope_logs
        for log in scope.log_records
    ]


def attributes(item):
    return {attribute.key: attribute.value for attribute in item.attributes}


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.requirement("RUN-008", "EXT-006", "TEL-001", "TEL-002")
@pytest.mark.builtin("GenAI telemetry")
@pytest.mark.diagram("harness/runtime/session-access.sequence:creation")
async def test_creation_log_exports_only_identity_once_and_never_configuration_payloads(
    make_runtime, collector, enabled
):
    """Given telemetry, when creating and replaying, then export one payload-free fact."""
    requests, _ = collector
    runtime, store = await make_runtime(
        MockModelProvider([]),
        extensions=(
            telemetry(TelemetryConfig(enabled=enabled, exporter="otlp_http", traces=False)),
        ),
    )
    await runtime.create_session(session_id="s", metadata={"private": "metadata-not-for-export"})
    before = len(requests)
    await runtime.create_session(session_id="s")
    with pytest.raises(SessionAlreadyExistsError):
        await runtime.create_session(session_id="s", exist_ok=False)
    await runtime.restore(session_id="s")
    await RuntimeEndpoint(runtime).history(session_id="s")
    assert len(requests) == before
    recorded = logs(requests)
    assert len(recorded) == int(enabled) and not spans(requests)
    if enabled:
        entry = (await store.read_history(session_id="s"))[0]
        attrs = attributes(recorded[0])
        assert set(attrs) == {
            "duraagent.session.id",
            "duraagent.event.id",
            "duraagent.event.type",
            "duraagent.event.index",
            "gen_ai.conversation.id",
        }
        assert attrs["duraagent.event.id"].string_value == entry.event.event_id
        assert attrs["duraagent.event.type"].string_value == "SessionCreatedEvent"
        assert attrs["duraagent.event.index"].int_value == entry.index
        assert recorded[0].time_unix_nano == int(entry.recorded_at.timestamp() * 1_000_000_000)
        assert not any(recorded[0].trace_id) and not any(recorded[0].span_id)
        assert all(b"metadata-not-for-export" not in data for _, _, data, _ in requests)


@pytest.mark.parametrize("mode", ["NO_CONTENT", "SPAN_ONLY", "EVENT_ONLY", "SPAN_AND_EVENT"])
@pytest.mark.requirement("TEL-001", "TEL-002")
@pytest.mark.builtin("GenAI telemetry", "Content capture")
@pytest.mark.diagram(
    "extensions/builtin/telemetry.sequence:invocation",
    "extensions/builtin/telemetry.sequence:export",
)
async def test_real_sdk_otlp_payloads_are_decodable_correlated_and_content_gated(
    make_runtime, collector, mode
):
    """Given local OTLP, when a model runs, then export correlated protobuf without credentials."""
    requests, _ = collector
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="t",
                call_id="t",
                content="private-result",
                stop_reason="stop",
                metadata=ModelResponseMetadata(
                    response_id="upstream-id",
                    model="reported-model",
                    input_tokens=0,
                    output_tokens=7,
                ),
            )
        ]
    )
    extension = telemetry(TelemetryConfig(enabled=True, exporter="otlp_http", capture_content=mode))
    runtime, _ = await make_runtime(provider, extensions=(extension,))
    await runtime.submit_message(session_id="s", content="private-prompt")
    await runtime.run(session_id="s")
    recorded_spans, recorded_logs = spans(requests), logs(requests)
    root = next(span for span in recorded_spans if span.name == "invoke_agent")
    model = next(span for span in recorded_spans if span.name == "chat model")
    assert len(recorded_spans) == 2 and model.parent_span_id == root.span_id
    assert model.trace_id == root.trace_id and len(model.trace_id) == 16
    attrs = attributes(model)
    assert attrs["gen_ai.usage.input_tokens"].int_value == 0
    assert attrs["gen_ai.usage.output_tokens"].int_value == 7
    assert attrs["gen_ai.response.model"].string_value == "reported-model"
    details = next(
        log
        for log in recorded_logs
        if log.event_name == "gen_ai.client.inference.operation.details"
    )
    assert details.trace_id == model.trace_id and details.span_id == model.span_id
    assert details.severity_number == 5
    assert ("gen_ai.input.messages" in attrs) == (mode in ("SPAN_ONLY", "SPAN_AND_EVENT"))
    assert ("gen_ai.input.messages" in attributes(details)) == (
        mode in ("EVENT_ONLY", "SPAN_AND_EVENT")
    )
    if "gen_ai.input.messages" in attrs:
        message = attrs["gen_ai.input.messages"].array_value.values[0]
        assert message.WhichOneof("value") == "kvlist_value"
    if mode == "NO_CONTENT":
        assert all(
            b"private-prompt" not in payload and b"private-result" not in payload
            for _, _, payload, _ in requests
        )
    assert all(
        headers["Authorization"] == "Bearer test-only-otlp-secret" for _, headers, _, _ in requests
    )
    assert all(b"test-only-otlp-secret" not in payload for _, _, payload, _ in requests)
    history = await RuntimeEndpoint(runtime).history(session_id="s")
    assert "test-only-otlp-secret" not in json.dumps(history)
    results = [decode_event(json.dumps(item["event"])) for item in history]
    final = next(event for event in results if isinstance(event, ModelResultEvent))
    assert final.metadata == ModelResponseMetadata(
        response_id="upstream-id",
        model="reported-model",
        input_tokens=0,
        output_tokens=7,
    )
    before = len(requests)
    await runtime.restore(session_id="s")
    await RuntimeEndpoint(runtime).history(session_id="s")
    assert len(requests) == before


@pytest.mark.parametrize("fault", ["http", "partial", "timeout"])
@pytest.mark.requirement("TEL-001")
async def test_collector_faults_are_bounded_diagnostic_and_do_not_change_committed_work(
    make_runtime, collector, fault, caplog
):
    """Given collector failure, when exporting, then bound latency and retain the result."""
    requests, behavior = collector
    behavior.update(
        {
            "http": {"status": 503},
            "partial": {"partial": True},
            "timeout": {"delay": 0.2},
        }[fault]
    )
    config = TelemetryConfig(enabled=True, exporter="otlp_http", export_timeout=0.05)
    provider = MockModelProvider([ModelResponse(session_id="t", call_id="t", content="done")])
    runtime, _ = await make_runtime(provider, extensions=(telemetry(config),))
    before = monotonic()
    await runtime.submit_message(session_id="s", content="work")
    await runtime.run(session_id="s")
    assert monotonic() - before < 1
    session = await runtime.restore(session_id="s")
    assert len(provider.requests) == 1 and requests
    assert (
        next(event for event in session.history if isinstance(event, ModelResultEvent)).content
        == "done"
    )
    assert "OpenTelemetry" in caplog.text
    assert "collector-private-error" not in caplog.text


@pytest.mark.requirement("TEL-001")
async def test_external_approval_wait_and_restart_do_not_create_tool_effect_spans(
    make_runtime, collector
):
    """Given external inquiry, when stopped and resumed, then trace only the actual local effect."""
    requests, _ = collector
    effects = []

    @dataclass(frozen=True)
    class NoArguments:
        pass

    async def perform(arguments, **kwargs):
        effects.append(kwargs["call_id"])
        return {"done": True}

    tool = Extension(
        id="work",
        version="1",
        tools=(
            BoundTool(
                definition=ToolDefinition(name="work"),
                arguments_type=NoArguments,
                handler=perform,
            ),
        ),
    )
    observation = telemetry(TelemetryConfig(enabled=True, exporter="otlp_http"))
    extensions = (tool, builtin(require_approval=("work",)), observation)
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="t",
                call_id="t",
                content="",
                tool_calls=(ModelToolCall(tool_call_id="suggestion", name="work", arguments={}),),
            )
        ]
    )
    runtime, store = await make_runtime(provider, extensions=extensions)
    await runtime.submit_message(session_id="s", content="work")
    await runtime.run(session_id="s")
    waiting = await runtime.restore(session_id="s")
    inquiry = next(
        call
        for call in waiting.calls.values()
        if isinstance(call.request, ToolCallRequestEvent) and call.request.name == "inquire"
    )
    assert effects == [] and not any(
        span.name.startswith("execute_tool") for span in spans(requests)
    )
    assert any("duraagent.call.waiting_source_id" in attributes(log) for log in logs(requests))
    before = len(logs(requests))
    await runtime.inspect(session_id="s")
    assert len(logs(requests)) == before
    await runtime.close()
    resumed_provider = MockModelProvider(
        [ModelResponse(session_id="t", call_id="t", content="done")]
    )
    resumed, _ = await make_runtime(resumed_provider, store=store, extensions=extensions)
    await resumed.submit_tool_result(
        session_id="s", call_id=inquiry.request.call_id, result={"answer": True}
    )
    await resumed.run(session_id="s")
    executed = [span for span in spans(requests) if span.name.startswith("execute_tool")]
    assert len(executed) == 1 and executed[0].name == "execute_tool work"
    assert len(effects) == 1
    previous = len(executed)
    await resumed.run(session_id="s")
    assert (
        len([span for span in spans(requests) if span.name.startswith("execute_tool")]) == previous
    )
    assert len(effects) == 1
    without_telemetry, _ = await make_runtime(
        resumed_provider, store=store, extensions=extensions[:-1]
    )
    await without_telemetry.restore(session_id="s")
    incompatible, _ = await make_runtime(
        resumed_provider, store=store, extensions=(tool, builtin())
    )
    with pytest.raises(SessionBindingError):
        await incompatible.restore(session_id="s")


@pytest.mark.requirement("TEL-001")
async def test_optional_settings_change_or_addition_does_not_weaken_required_bindings(
    make_runtime, collector
):
    """Given accepted execution requirements, when observation changes, then it remains optional."""
    provider = MockModelProvider([])
    runtime, store = await make_runtime(provider, extensions=(builtin(),))
    await runtime.create_session(session_id="s")
    updated, _ = await make_runtime(
        provider,
        store=store,
        extensions=(
            builtin(),
            telemetry(TelemetryConfig(enabled=True, exporter="otlp_http")),
        ),
    )
    await updated.restore(session_id="s")
    other, _ = await make_runtime(
        MockModelProvider([], provider_id="other"), store=store, extensions=(builtin(),)
    )
    with pytest.raises(SessionBindingError):
        await other.restore(session_id="s")


@pytest.mark.parametrize(
    "config",
    [
        {"enabled": 1},
        {"traces": "yes"},
        {"export_timeout": True},
        {"export_timeout": 0},
        {"export_timeout": 31},
        {"capture_content": "yes"},
        {"headers": {"Authorization": "private-token"}},
        {"endpoint": "https://secret@example.com"},
    ],
)
@pytest.mark.requirement("TEL-001", "TEL-002")
def test_typed_telemetry_config_rejects_credentials_and_invalid_values(config):
    """Given invalid observation configuration, when resolved, then reject before construction."""
    registry = ExtensionRegistry()
    spec = register(registry)
    with pytest.raises(ValueError) as caught:
        registry.configure(replace(spec, config=config))
    assert "private-token" not in str(caught.value)


@pytest.mark.requirement("TEL-001", "MOD-004")
@pytest.mark.parametrize("kind", ["model", "tool"])
async def test_staged_results_recover_without_repeating_invocation_telemetry(
    make_runtime,
    make_store,
    store_proxy,
    collector,
    kind,
):
    """Given a durable report, when commitment fails, then recover without another effect."""
    requests, _ = collector
    effects = []

    @dataclass(frozen=True)
    class Arguments:
        pass

    async def perform(arguments, **kwargs):
        effects.append(kwargs["call_id"])
        return {"done": True}

    tool = Extension(
        id="tool",
        version="1",
        tools=(
            BoundTool(
                definition=ToolDefinition(name="work"),
                arguments_type=Arguments,
                handler=perform,
            ),
        ),
    )
    target = ModelResultEvent if kind == "model" else ToolResultEvent

    class Interrupted(store_proxy):
        async def append(self, **kwargs):
            if any(isinstance(event, target) for event in kwargs["events"]):
                raise OSError("interrupted final commitment")
            return await super().append(**kwargs)

    store = make_store()
    metadata = ModelResponseMetadata(response_id="actual", model="actual-model", input_tokens=4)
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="t",
                call_id="t",
                content="" if kind == "tool" else "done",
                metadata=metadata,
                tool_calls=(ModelToolCall(tool_call_id="proposal", name="work", arguments={}),)
                if kind == "tool"
                else (),
            ),
            ModelResponse(session_id="t", call_id="t", content="done"),
        ]
    )
    extensions = (tool, telemetry(TelemetryConfig(enabled=True, exporter="otlp_http")))
    runtime, _ = await make_runtime(provider, store=Interrupted(store), extensions=extensions)
    await runtime.submit_message(session_id="s", content="work")
    with pytest.raises(OSError):
        await runtime.run(session_id="s")
    await runtime.close()
    previous = [span for span in spans(requests) if span.name != "invoke_agent"]
    resumed, _ = await make_runtime(provider, store=store, extensions=extensions)
    await resumed.run(session_id="s")
    session = await resumed.restore(session_id="s")
    actual = [span for span in spans(requests) if span.name != "invoke_agent"]
    assert len(actual) == len(previous) + (1 if kind == "tool" else 0)
    assert len(effects) == (1 if kind == "tool" else 0)
    assert len(provider.requests) == (2 if kind == "tool" else 1)
    assert (
        next(event for event in session.history if isinstance(event, ModelResultEvent)).metadata
        == metadata
    )
    committed = [log for log in logs(requests) if log.event_name == "duraagent.event.committed"]
    identities = [attributes(log)["duraagent.event.id"].string_value for log in committed]
    assert len(identities) == len(set(identities))


@pytest.mark.requirement("TEL-001")
async def test_cancellation_during_http_export_propagates_without_reexecuting_committed_work(
    make_runtime,
    collector,
):
    """Given blocked export, when cancelled, then stop HTTP and retain the committed result."""
    requests, behavior = collector
    provider = MockModelProvider([ModelResponse(session_id="t", call_id="t", content="done")])
    runtime, _ = await make_runtime(
        provider, extensions=(telemetry(TelemetryConfig(enabled=True, exporter="otlp_http")),)
    )
    await runtime.submit_message(session_id="s", content="work")
    behavior["delay"] = 0.2
    task = asyncio.create_task(runtime.run(session_id="s"))
    try:
        async with asyncio.timeout(2):
            while not spans(requests):
                await asyncio.sleep(0.005)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert len(provider.requests) == 1
    history = (await runtime.restore(session_id="s")).history
    assert any(isinstance(event, ModelResultEvent) for event in history)
