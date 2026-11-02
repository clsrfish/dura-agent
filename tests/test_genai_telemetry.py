import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest
from execution_helpers import model_call_request, model_result, submit_confirmation
from pydantic import ValidationError
from tool_arguments import EmptyArguments

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.execution import ModelRequest
from dura_agent.core.profile import ResourceDocument
from dura_agent.core.session import AgentSessionConfig
from dura_agent.core.session.events import (
    ModelCallAwaitingEvent,
    ModelCallFinishedEvent,
    ToolCallDispatchedEvent,
)
from dura_agent.core.session.models import ModelSettings
from dura_agent.core.tools.contracts import ToolCall
from dura_agent.extensions import Extension
from dura_agent.extensions.builtin.hitl import (
    ApprovalConfig,
    HitlConfig,
    InputConfig,
    hitl_extension,
)
from dura_agent.extensions.builtin.tools import builtin_tools_extension
from dura_agent.runtime._async import best_effort, business_deadline
from dura_agent.runtime.contracts import CallContext
from dura_agent.runtime.pipeline import compose_pipeline
from dura_agent.runtime.tools import BoundTool, ToolExecutionError
from dura_agent.runtime.tools.function import FunctionTool

try:
    from opentelemetry import trace
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.trace import SpanKind, StatusCode

    from dura_agent.extensions.builtin.opentelemetry import (
        OpenTelemetryConfig,
        opentelemetry_extension,
    )
except ModuleNotFoundError as exc:
    if exc.name is None or not exc.name.startswith("opentelemetry"):
        raise
    pytest.skip("install the telemetry extra", allow_module_level=True)


KEY = {"session_id": "session"}


@pytest.fixture
def telemetry() -> Iterator:
    exporter = InMemorySpanExporter()
    tracer = TracerProvider()
    tracer.add_span_processor(SimpleSpanProcessor(exporter))
    reader = InMemoryMetricReader()
    meter = MeterProvider(metric_readers=[reader])
    extension = opentelemetry_extension(
        OpenTelemetryConfig(provider_name="openai", request_model="gpt-test", agent_name="worker"),
        tracer_provider=tracer,
        meter_provider=meter,
    )
    yield extension, exporter, reader, tracer, meter
    tracer.shutdown()
    meter.shutdown()


class Provider:
    def __init__(self, *responses: ModelCallFinishedEvent) -> None:
        self.responses = iter(responses)

    async def complete(self, context: CallContext) -> ModelCallFinishedEvent:
        return next(self.responses).model_copy(
            update={
                "session_id": context.session_id,
                "operation_id": context.operation.operation_id,
            }
        )


def metrics_by_name(reader):
    data = reader.get_metrics_data()
    return {
        metric.name: metric
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }


def genai_spans(exporter):
    return [
        span for span in exporter.get_finished_spans() if "gen_ai.operation.name" in span.attributes
    ]


async def test_genai_names_kinds_parenting_usage_and_durable_response_metadata(
    telemetry, tmp_path: Path
) -> None:
    extension, exporter, reader, tracer, _ = telemetry

    class NestedProvider(Provider):
        async def complete(self, context: CallContext):
            with tracer.get_tracer("transport").start_as_current_span("transport"):
                await asyncio.sleep(0.001)
                return await super().complete(context)

    provider = NestedProvider(
        model_result(
            content="PRIVATE reasoning",
            input_tokens=13,
            output_tokens=7,
            response_id="response-1",
            response_model="gpt-test-actual",
            stop_reason="tool_calls",
            tool_calls=(
                ToolCall(tool_call_id="call", name="echo", arguments={"text": "PRIVATE argument"}),
            ),
        ),
        model_result(content="PRIVATE reply", input_tokens=0, output_tokens=0),
    )
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(builtin_tools_extension(enabled=("echo",)), extension),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="PRIVATE message")
    with tracer.get_tracer("application").start_as_current_span("caller") as caller:
        assert await runtime.run(**KEY) is None
        assert trace.get_current_span() is caller

    spans = genai_spans(exporter)
    assert [span.name for span in spans] == [
        "chat gpt-test",
        "execute_tool echo",
        "chat gpt-test",
        "invoke_agent worker",
    ]
    first, tool, second, agent = spans
    assert "dura_agent.run.state" not in agent.attributes
    assert first.kind == second.kind == SpanKind.CLIENT
    assert tool.kind == agent.kind == SpanKind.INTERNAL
    assert agent.parent == caller.get_span_context()
    assert all(span.parent == agent.context for span in (first, tool, second))
    transport = [span for span in exporter.get_finished_spans() if span.name == "transport"]
    assert [span.parent for span in transport] == [first.context, second.context]
    assert first.attributes["gen_ai.provider.name"] == "openai"
    assert first.attributes["gen_ai.request.model"] == "gpt-test"
    assert first.attributes["gen_ai.response.model"] == "gpt-test-actual"
    assert first.attributes["gen_ai.response.id"] == "response-1"
    assert first.attributes["gen_ai.response.finish_reasons"] == ("tool_calls",)
    assert first.attributes["gen_ai.usage.input_tokens"] == 13
    assert first.attributes["gen_ai.usage.output_tokens"] == 7
    assert second.attributes["gen_ai.usage.input_tokens"] == 0
    assert tool.attributes["gen_ai.tool.call.id"] == "call"
    assert "gen_ai.provider.name" not in tool.attributes
    assert all(span.attributes["gen_ai.conversation.id"] == "session" for span in spans)
    assert all(span.start_time < span.end_time for span in spans)
    assert all(span.status.status_code == StatusCode.UNSET for span in spans)
    assert all("PRIVATE" not in span.to_json() and not span.events for span in spans)
    reasoning = [
        item.event
        for item in await runtime.history(**KEY)
        if isinstance(item.event, ModelCallFinishedEvent)
    ]
    assert reasoning[0].response_model == "gpt-test-actual"
    assert reasoning[0].response_id == "response-1"
    assert reasoning[0].input_tokens == 13

    metrics = metrics_by_name(reader)
    assert "gen_ai.client.token.usage" not in metrics
    assert metrics["gen_ai.client.operation.duration"].unit == "s"
    durations = metrics["gen_ai.client.operation.duration"].data.data_points
    assert sum(point.count for point in durations) == 2
    assert sum(point.sum for point in durations) == pytest.approx(
        sum((span.end_time - span.start_time) / 1e9 for span in (first, second))
    )
    assert durations[0].explicit_bounds == tuple(0.01 * 2**index for index in range(14))
    for direction, count in (("input", 13), ("output", 7)):
        counter = metrics[f"gen_ai.client.inference.usage.{direction}_tokens"]
        assert counter.unit == "{token}"
        assert sum(point.value for point in counter.data.data_points) == count
        assert all(
            point.attributes["gen_ai.token.modality"] == "unknown"
            for point in counter.data.data_points
        )
        histogram = metrics[f"gen_ai.client.inference.operation.{direction}_tokens"]
        assert sum(point.count for point in histogram.data.data_points) == 2
        assert all(
            "gen_ai.token.modality" not in point.attributes for point in histogram.data.data_points
        )
    assert metrics["gen_ai.invoke_agent.inference_calls"].data.data_points[0].sum == 2
    assert metrics["gen_ai.invoke_agent.tool_calls"].data.data_points[0].sum == 1
    for metric in metrics.values():
        for point in metric.data.data_points:
            assert not set(point.attributes).intersection(
                {
                    "gen_ai.conversation.id",
                    "dura_agent.operation.id",
                    "dura_agent.run.id",
                    "gen_ai.tool.call.id",
                    "gen_ai.response.id",
                }
            )


async def test_session_model_identity_overrides_static_telemetry_labels(telemetry, tmp_path):
    extension, exporter, reader, _, _ = telemetry
    settings = ModelSettings(
        provider="anthropic",
        name="session-model",
        reasoning_effort="high",
        context_window_tokens=64000,
    )

    class SessionProvider:
        async def complete(self, context: CallContext) -> ModelCallFinishedEvent:
            request = context.model_request
            assert request is not None
            assert request.model == settings
            return ModelCallFinishedEvent(
                session_id=context.session_id,
                operation_id=context.operation.operation_id,
                content="PRIVATE result",
                input_tokens=3,
                output_tokens=1,
                response_model="resolved-model",
            )

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=SessionProvider(),
        extensions=(extension,),
        default_session_config=AgentSessionConfig(max_operations_per_run=8, model=settings),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="PRIVATE message")
    await runtime.run(**KEY)
    model_span = next(span for span in genai_spans(exporter) if span.kind == SpanKind.CLIENT)
    assert model_span.name == "chat session-model"
    assert model_span.attributes["gen_ai.provider.name"] == "anthropic"
    assert model_span.attributes["gen_ai.request.model"] == "session-model"
    assert model_span.attributes["gen_ai.response.model"] == "resolved-model"
    assert model_span.attributes["dura_agent.model.reasoning_effort"] == "high"
    assert model_span.attributes["dura_agent.model.context_window_tokens"] == 64000
    assert "gen_ai.request.max_tokens" not in model_span.attributes
    assert all("PRIVATE" not in span.to_json() for span in genai_spans(exporter))
    for name, metric in metrics_by_name(reader).items():
        if name.startswith("gen_ai.client."):
            for point in metric.data.data_points:
                assert point.attributes["gen_ai.provider.name"] == "anthropic"
                assert point.attributes["gen_ai.request.model"] == "session-model"
                assert "dura_agent.model.context_window_tokens" not in point.attributes


async def test_unknown_usage_and_model_identity_are_not_invented(telemetry, tmp_path: Path) -> None:
    _, exporter, reader, tracer, meter = telemetry
    extension = opentelemetry_extension(
        OpenTelemetryConfig(provider_name="custom"),
        tracer_provider=tracer,
        meter_provider=meter,
    )
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(model_result(content="done")),
        extensions=(extension,),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    model, agent = genai_spans(exporter)
    assert model.name == "chat" and agent.name == "invoke_agent"
    assert "gen_ai.request.model" not in model.attributes
    assert "gen_ai.response.model" not in model.attributes
    assert "gen_ai.usage.input_tokens" not in model.attributes
    assert not any("tokens" in name for name in metrics_by_name(reader))
    before = exporter.get_finished_spans()
    await runtime.restore(**KEY)
    assert exporter.get_finished_spans() == before


@pytest.mark.parametrize("phase", ["before", "success", "failure", "cancel"])
async def test_genai_cleanup_after_pipeline_side_effect_deadline_preserves_ambient_context(
    telemetry, phase: str
) -> None:
    extension, exporter, _, tracer, _ = telemetry
    owner = extension.model_call.wrappers[0]
    context = CallContext(
        operation=model_call_request(session_id="session"),
        session_id="session",
        model_request=ModelRequest(),
    )

    async def delayed(context, call_next):
        try:
            if phase == "before":
                async with best_effort("delayed instrumentation"):
                    await asyncio.sleep(10)
            return await call_next(context)
        finally:
            if phase != "before":
                async with best_effort("delayed instrumentation"):
                    await asyncio.sleep(10)

    async def terminal(context) -> ModelCallFinishedEvent:
        if phase == "failure":
            raise LookupError("provider failure")
        if phase == "cancel":
            raise asyncio.CancelledError
        with tracer.get_tracer("transport").start_as_current_span("transport"):
            await asyncio.sleep(0)
        return ModelCallFinishedEvent(
            session_id="session",
            operation_id=context.operation.operation_id,
            content="done",
        )

    pipeline = compose_pipeline(terminal, (owner, delayed))
    with tracer.get_tracer("application").start_as_current_span("caller") as caller:
        async with business_deadline(0.02):
            if phase in ("failure", "cancel"):
                with pytest.raises(LookupError if phase == "failure" else asyncio.CancelledError):
                    await pipeline(context)
            else:
                assert (await pipeline(context)).content == "done"
        assert trace.get_current_span() is caller
    assert owner._active == {}
    model = genai_spans(exporter)[0]
    assert model.end_time
    assert model.parent == caller.get_span_context()
    if phase == "success":
        transport = next(span for span in exporter.get_finished_spans() if span.name == "transport")
        assert transport.parent == model.context


@pytest.mark.parametrize("input_tool", [False, True])
async def test_hitl_closes_spans_and_restart_does_not_replay(
    telemetry, tmp_path: Path, input_tool: bool
) -> None:
    extension, exporter, reader, tracer, meter = telemetry
    hitl = hitl_extension(
        HitlConfig(input=InputConfig())
        if input_tool
        else HitlConfig(approval=ApprovalConfig(approval_tools=("echo",)))
    )
    tool = "ask_user" if input_tool else "echo"
    arguments = {"prompt": "PRIVATE question"} if input_tool else {"text": "PRIVATE text"}
    first_store = SqliteRuntimeStore(tmp_path / "runtime.db")
    first = create_runtime(
        store=first_store,
        tool_executions=first_store,
        provider=Provider(
            model_result(
                content="",
                tool_calls=(ToolCall(tool_call_id="call", name=tool, arguments=arguments),),
            )
        ),
        extensions=(builtin_tools_extension(enabled=("echo",)), hitl, extension),
    )
    await first.initialize()
    await first.submit_message(**KEY, content="Run")
    await first.run(**KEY)
    assert (await first.restore(**KEY)).active_call.pending_dispatch is not None
    spans = genai_spans(exporter)
    assert all(span.end_time for span in spans)
    assert not any(span.attributes["gen_ai.operation.name"] == "execute_tool" for span in spans)
    assert extension.run[0]._active == {}
    request = next(
        item.event
        for item in await first.history(**KEY)
        if isinstance(item.event, ToolCallDispatchedEvent)
    )
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    restarted_extension = opentelemetry_extension(
        OpenTelemetryConfig(provider_name="openai", request_model="gpt-test", agent_name="worker"),
        tracer_provider=tracer,
        meter_provider=meter,
    )
    restarted = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(model_result(content="PRIVATE done")),
        extensions=(builtin_tools_extension(enabled=("echo",)), hitl, restarted_extension),
    )
    await restarted.restore(**KEY)
    assert genai_spans(exporter) == spans
    if input_tool:
        await restarted.submit_tool_result(
            **KEY,
            tool_call_id="call",
            request_id=request.request.request_id,
            result="PRIVATE reply",
        )
    else:
        await submit_confirmation(
            restarted, **KEY, **dict(request_id=request.request.request_id, approved=True)
        )
    await restarted.run(**KEY)
    assert (await restarted.restore(**KEY)).next_call() is None
    all_spans = genai_spans(exporter)
    agents = [s for s in all_spans if s.attributes["gen_ai.operation.name"] == "invoke_agent"]
    assert len(agents) == 2
    assert agents[0].context.trace_id != agents[1].context.trace_id
    assert restarted_extension.run[0]._active == {}
    assert "PRIVATE" not in repr(reader.get_metrics_data())


async def test_blocked_call_is_observed_in_events_without_a_run_status(telemetry, tmp_path):
    extension, exporter, reader, _, _ = telemetry
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(model_result(content="PRIVATE partial reply", stop_reason="length")),
        extensions=(extension,),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    assert await runtime.run(**KEY) is None
    session = await runtime.restore(**KEY)
    assert session.active_call.blocked
    wait = session.last_event
    assert isinstance(wait, ModelCallAwaitingEvent)
    assert wait.dependencies == (session.active_call.requested.event_id,)
    audits = [
        span
        for span in exporter.get_finished_spans()
        if span.name == "dura_agent.event.model_call_awaiting"
    ]
    assert len(audits) == 1
    assert audits[0].attributes["dura_agent.event.id"] == wait.event_id
    assert audits[0].attributes["dura_agent.event.dependencies"] == wait.dependencies
    assert await runtime.run(**KEY) is None
    assert (await runtime.restore(**KEY)).history == session.history
    spans = genai_spans(exporter)
    assert [span.attributes["gen_ai.operation.name"] for span in spans] == [
        "chat",
        "invoke_agent",
        "invoke_agent",
    ]
    assert all(span.end_time is not None for span in spans)
    assert all("dura_agent.run.state" not in span.attributes for span in spans)
    assert all("error.type" not in span.attributes for span in spans)
    assert all(span.status.status_code == StatusCode.UNSET for span in spans)
    assert all("PRIVATE" not in span.to_json() for span in exporter.get_finished_spans())
    assert extension.run[0]._active == {}
    metrics = metrics_by_name(reader)
    assert (
        sum(point.count for point in metrics["gen_ai.invoke_agent.duration"].data.data_points) == 2
    )
    assert (
        sum(point.count for point in metrics["gen_ai.client.operation.duration"].data.data_points)
        == 1
    )


@pytest.mark.parametrize("cancel", [False, True])
async def test_failures_and_cancellation_end_spans_without_payloads(
    telemetry, tmp_path: Path, cancel: bool
) -> None:
    extension, exporter, reader, _, _ = telemetry
    entered = asyncio.Event()

    class FailingProvider:
        async def complete(self, context: CallContext):
            entered.set()
            if cancel:
                await asyncio.Event().wait()
            raise ValueError("PRIVATE error contents")

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=FailingProvider(),
        extensions=(extension,),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    task = asyncio.create_task(runtime.run(**KEY))
    await entered.wait()
    if cancel:
        task.cancel()
    with pytest.raises(asyncio.CancelledError if cancel else ValueError):
        await task
    model, agent = genai_spans(exporter)
    assert all(span.end_time is not None for span in (model, agent))
    for span in (model, agent):
        assert "PRIVATE" not in span.to_json()
        assert span.events == ()
        if cancel:
            assert span.attributes["dura_agent.cancelled"]
            assert span.status.status_code == StatusCode.UNSET
        else:
            assert span.status.status_code == StatusCode.ERROR
            assert span.attributes["error.type"] == "builtins.ValueError"
            assert span.status.description is None
    assert extension.run[0]._active == {}
    assert "gen_ai.client.operation.duration" in metrics_by_name(reader)


async def test_tool_failures_are_error_spans_not_success(telemetry, tmp_path: Path) -> None:
    extension, exporter, _, _, _ = telemetry

    def fail(arguments):
        raise ToolExecutionError("PRIVATE tool failure")

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(
            model_result(
                content="", tool_calls=(ToolCall(tool_call_id="call", name="fail", arguments={}),)
            ),
            model_result(content="Handled"),
        ),
        extensions=(
            extension,
            Extension(
                id="tools",
                version="1",
                tools=(
                    BoundTool.from_tool(
                        FunctionTool(
                            name="fail",
                            description="",
                            arguments_type=EmptyArguments,
                            function=fail,
                        )
                    ),
                ),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    tool = next(s for s in genai_spans(exporter) if s.name == "execute_tool fail")
    assert tool.status.status_code == StatusCode.ERROR
    assert tool.attributes["error.type"] == "tool_failed"
    assert "PRIVATE" not in tool.to_json()


async def test_skill_loaders_use_genai_refinements_without_resource_contents(
    telemetry, tmp_path: Path
) -> None:
    extension, exporter, _, _, _ = telemetry
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(
            model_result(
                content="",
                tool_calls=(
                    ToolCall(tool_call_id="load", name="load_skill", arguments={"name": "writer"}),
                    ToolCall(
                        tool_call_id="read",
                        name="load_skill_resource",
                        arguments={"name": "writer", "path": "references/guide.md"},
                    ),
                ),
            ),
            model_result(content="Done"),
        ),
        extensions=(
            extension,
            builtin_tools_extension(
                skills=(
                    ResourceDocument(
                        name="writer",
                        relative_path="writer/SKILL.md",
                        content="PRIVATE instructions",
                        resources={"references/guide.md": "PRIVATE resource"},
                    ),
                )
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    tools = [
        s for s in genai_spans(exporter) if s.attributes["gen_ai.operation.name"] == "execute_tool"
    ]
    assert [s.name for s in tools] == [
        "execute_tool load_skill writer",
        "execute_tool load_skill_resource writer references/guide.md",
    ]
    assert tools[1].attributes["gen_ai.skill.resource.name"] == "references/guide.md"
    assert all(s.attributes["gen_ai.skill.name"] == "writer" for s in tools)
    assert all("PRIVATE" not in s.to_json() for s in tools)


@pytest.mark.parametrize("failure", ["trace", "metric"])
async def test_telemetry_failure_does_not_change_execution_or_leak_state(
    telemetry, tmp_path: Path, monkeypatch, failure: str
) -> None:
    extension, exporter, reader, _, _ = telemetry
    middleware = extension.run[0]

    def fail(*args, **kwargs):
        raise RuntimeError("export failure")

    if failure == "trace":
        monkeypatch.setattr(middleware._tracer, "start_span", fail)
    else:
        monkeypatch.setattr(middleware._durations["model"], "record", fail)
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(model_result(content="done", input_tokens=10, output_tokens=4)),
        extensions=(extension,),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    assert not middleware._active
    assert "gen_ai.client.inference.usage.input_tokens" in metrics_by_name(reader)
    if failure == "trace":
        assert genai_spans(exporter) == []
    else:
        assert len(genai_spans(exporter)) == 2


async def test_shared_middleware_keeps_concurrent_sessions_and_ambient_contexts_separate(
    telemetry, tmp_path: Path
) -> None:
    extension, exporter, _, tracer, _ = telemetry
    ready = asyncio.Event()
    count = 0

    class ConcurrentProvider:
        async def complete(self, context: CallContext):
            nonlocal count
            count += 1
            if count == 2:
                ready.set()
            await ready.wait()
            with tracer.get_tracer("transport").start_as_current_span("transport"):
                await asyncio.sleep(0)
            return ModelCallFinishedEvent(
                session_id=context.session_id,
                operation_id=context.operation.operation_id,
                content="done",
            )

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=ConcurrentProvider(),
        extensions=(extension,),
    )
    await runtime.initialize()
    for name in ("one", "two"):
        await runtime.submit_message(session_id=name, content="Run")

    async def invoke(name: str) -> None:
        with tracer.get_tracer("caller").start_as_current_span(name) as caller:
            await runtime.run(session_id=name)
            assert trace.get_current_span() is caller

    await asyncio.gather(invoke("one"), invoke("two"))
    spans = genai_spans(exporter)
    for name in ("one", "two"):
        session_spans = [s for s in spans if s.attributes["gen_ai.conversation.id"] == name]
        model, agent = session_spans
        caller = next(s for s in exporter.get_finished_spans() if s.name == name)
        assert model.parent == agent.context
        assert agent.parent == caller.context
    assert extension.run[0]._active == {}
    assert not trace.get_current_span().get_span_context().is_valid


async def test_timeout_closes_cancelled_model_span_and_marks_run_error(
    telemetry, tmp_path: Path
) -> None:
    extension, exporter, _, _, _ = telemetry
    entered = asyncio.Event()

    class SlowProvider:
        async def complete(self, context: CallContext):
            entered.set()
            await asyncio.Event().wait()

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=SlowProvider(),
        extensions=(extension,),
        operation_timeout_seconds=0.03,
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    with pytest.raises(TimeoutError):
        await runtime.run(**KEY)
    assert entered.is_set()
    model, agent = genai_spans(exporter)
    assert model.attributes["dura_agent.cancelled"]
    assert agent.status.status_code == StatusCode.ERROR
    assert agent.attributes["error.type"] == "builtins.TimeoutError"
    assert extension.run[0]._active == {}


async def test_tool_cancellation_closes_both_tool_and_run(telemetry, tmp_path: Path) -> None:
    extension, exporter, _, _, _ = telemetry
    entered = asyncio.Event()

    async def wait(arguments):
        entered.set()
        await asyncio.Event().wait()

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(
            model_result(
                content="", tool_calls=(ToolCall(tool_call_id="call", name="wait", arguments={}),)
            )
        ),
        extensions=(
            extension,
            Extension(
                id="tool",
                version="1",
                tools=(
                    BoundTool.from_tool(
                        FunctionTool(
                            name="wait",
                            description="",
                            arguments_type=EmptyArguments,
                            function=wait,
                        )
                    ),
                ),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    task = asyncio.create_task(runtime.run(**KEY))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    _, tool, agent = genai_spans(exporter)
    assert tool.attributes["dura_agent.cancelled"] and agent.attributes["dura_agent.cancelled"]
    assert extension.run[0]._active == {}


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"provider_name": ""},
        {"provider_name": " "},
        {"provider_name": "openai", "model_operation": "wrong"},
    ],
)
def test_genai_configuration_requires_truthful_provider_metadata(config) -> None:
    with pytest.raises(ValidationError):
        OpenTelemetryConfig.model_validate(config)


@pytest.mark.parametrize("field", ["input_tokens", "output_tokens"])
def test_missing_usage_is_distinct_from_zero_and_negative_usage_is_invalid(field) -> None:
    assert getattr(model_result(content=""), field) is None
    assert getattr(model_result(content="", **{field: 0}), field) == 0
    with pytest.raises(ValidationError):
        model_result(content="", **{field: -1})
