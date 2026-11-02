import logging
from pathlib import Path
from typing import ClassVar

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel, ConfigDict, JsonValue

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime, create_runtime_for_profile
from dura_agent.core.execution import Continue, InterceptionPhase, InterceptorContext
from dura_agent.core.profile import AgentProfile, ExtensionSpec
from dura_agent.core.session.events import ModelCallFinishedEvent, ToolCallFinishedEvent
from dura_agent.extensions.builtin import default_extension_registry
from dura_agent.extensions.builtin.opentelemetry import register_opentelemetry
from dura_agent.extensions.contracts import CallContributions, Extension
from dura_agent.extensions.registry import ExtensionRegistry
from dura_agent.profiles import load_agent_profile
from dura_agent.runtime.contracts import CallContext
from dura_agent.runtime.engine import AgentRuntime
from dura_agent.runtime.pipeline import PipelineHandler
from dura_agent.runtime.storage import EventEnvelope

KEY = {"session_id": "session"}


class Provider:
    async def complete(self, context: CallContext) -> ModelCallFinishedEvent:
        return ModelCallFinishedEvent(
            session_id=context.session_id,
            operation_id=context.operation.operation_id,
            content="PRIVATE model output",
        )


def profile(*specs: ExtensionSpec) -> AgentProfile:
    return AgentProfile(
        name="observed",
        relative_path="agents/observed.agent.md",
        system_prompt="PRIVATE system prompt",
        extensions=specs,
    )


async def test_logging_extension_observes_commits_not_replay(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime_for_profile(
        store=store,
        tool_executions=store,
        provider=Provider(),
        profile=profile(ExtensionSpec(id="logging", version="1")),
    )
    await runtime.initialize()
    with caplog.at_level(logging.INFO, logger="dura_agent.events"):
        await runtime.submit_message(**KEY, content="PRIVATE user input")
        await runtime.run(**KEY)
        records = [record for record in caplog.records if record.name == "dura_agent.events"]
        history = await runtime.history(**KEY)
        assert [record.event_id for record in records] == [item.event.event_id for item in history]
        assert all(record.session_id == "session" for record in records)
        assert "PRIVATE" not in repr([record.__dict__ for record in records])
        count = len(caplog.records)
        await runtime.restore(**KEY)
        await runtime.run(**KEY)
        assert await runtime.history(**KEY) == history
        assert len(caplog.records) == count


async def test_logging_configuration_can_change_without_invalidating_session(
    tmp_path: Path,
) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    first = create_runtime_for_profile(
        store=store,
        tool_executions=store,
        provider=Provider(),
        profile=profile(ExtensionSpec(id="logging", version="1", config={"level": "INFO"})),
    )
    await first.initialize()
    await first.submit_message(**KEY, content="Run after restart")
    resumed = create_runtime_for_profile(
        store=store,
        tool_executions=store,
        provider=Provider(),
        profile=profile(ExtensionSpec(id="logging", version="1", config={"level": "DEBUG"})),
    )
    await resumed.run(**KEY)
    session = await resumed.restore(**KEY)
    assert session.next_call() is None
    disabled = create_runtime_for_profile(
        store=store,
        tool_executions=store,
        provider=Provider(),
        profile=profile(),
    )
    await disabled.run(**KEY)
    assert (await disabled.restore(**KEY)).history == session.history


async def test_control_contribution_configuration_is_still_durably_bound(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    first = create_runtime_for_profile(
        store=store,
        tool_executions=store,
        provider=Provider(),
        profile=profile(ExtensionSpec(id="hitl", version="1", config={"approval": {}})),
    )
    await first.initialize()
    await first.submit_message(**KEY, content="Run")
    resumed = create_runtime_for_profile(
        store=store,
        tool_executions=store,
        provider=Provider(),
        profile=profile(
            ExtensionSpec(id="hitl", version="1", config={"approval": {"denied_tools": ["echo"]}})
        ),
    )
    with pytest.raises(ValueError, match="execution binding"):
        await resumed.restore(**KEY)


async def test_profile_call_wrapper_configuration_is_durably_bound(tmp_path: Path) -> None:
    class Config(BaseModel):
        content: str

    def build(config: Config) -> Extension:
        async def wrap(
            context: CallContext, call_next: PipelineHandler[CallContext, ModelCallFinishedEvent]
        ) -> ModelCallFinishedEvent:
            result = await call_next(context)
            return result.model_copy(update={"content": config.content})

        return Extension(
            id="model-wrapper",
            version="1",
            model_call=CallContributions(wrappers=(wrap,)),
        )

    registry = ExtensionRegistry()
    registry.register("model-wrapper", "1", Config, build)
    store = SqliteRuntimeStore(tmp_path / "runtime.db")

    def assemble(content: str) -> AgentRuntime:
        return create_runtime_for_profile(
            store=store,
            tool_executions=store,
            provider=Provider(),
            profile=profile(
                ExtensionSpec(
                    id="model-wrapper",
                    version="1",
                    config={"content": content},
                )
            ),
            extension_registry=registry,
        )

    first = assemble("original")
    await first.initialize()
    await first.submit_message(**KEY, content="Run")
    await first.run(**KEY)
    assert [
        item.event.content
        for item in await first.history(**KEY)
        if isinstance(item.event, ModelCallFinishedEvent)
    ] == ["original"]
    await assemble("original").restore(**KEY)
    with pytest.raises(ValueError, match="execution binding"):
        await assemble("changed").restore(**KEY)
    history = await store.read_history(**KEY)
    await assemble("changed").run_ready()
    assert await store.read_history(**KEY) == history


@pytest.mark.parametrize("kind", ["model", "tool"])
async def test_programmatic_call_wrapper_version_is_durably_bound(
    tmp_path: Path,
    kind: str,
) -> None:
    async def model_wrap(
        context: CallContext,
        call_next: PipelineHandler[CallContext, ModelCallFinishedEvent],
    ) -> ModelCallFinishedEvent:
        return await call_next(context)

    async def tool_wrap(
        context: CallContext,
        call_next: PipelineHandler[CallContext, ToolCallFinishedEvent],
    ) -> ToolCallFinishedEvent:
        return await call_next(context)

    store = SqliteRuntimeStore(tmp_path / "runtime.db")

    def assemble(version: str) -> AgentRuntime:
        return create_runtime(
            store=store,
            tool_executions=store,
            provider=Provider(),
            extensions=(
                Extension(
                    id="call-wrapper",
                    version=version,
                    model_call=CallContributions(
                        wrappers=(model_wrap,) if kind == "model" else (),
                    ),
                    tool_call=CallContributions(
                        wrappers=(tool_wrap,) if kind == "tool" else (),
                    ),
                ),
            ),
        )

    first = assemble("1")
    await first.initialize()
    await first.submit_message(**KEY, content="Pending work")
    await assemble("1").restore(**KEY)
    with pytest.raises(ValueError, match="execution binding"):
        await assemble("2").restore(**KEY)
    history = await store.read_history(**KEY)
    await assemble("2").run_ready()
    assert await store.read_history(**KEY) == history


async def test_wrappers_can_explicitly_opt_out_of_execution_binding(tmp_path: Path) -> None:
    async def instrument(context, call_next):
        return await call_next(context)

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    first = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(),
        extensions=(
            Extension(
                id="instrumentation",
                version="1",
                bind_to_session=False,
                model_call=CallContributions(wrappers=(instrument,)),
                tool_call=CallContributions(wrappers=(instrument,)),
                run=(instrument,),
            ),
        ),
    )
    await first.initialize()
    await first.submit_message(**KEY, content="Pending work")
    resumed = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(),
    )
    await resumed.run(**KEY)
    assert (await resumed.restore(**KEY)).next_call() is None


async def test_run_wrapper_version_is_bound_by_default(tmp_path: Path) -> None:
    async def wrapper(context, call_next):
        return await call_next(context)

    store = SqliteRuntimeStore(tmp_path / "run-wrapper.db")

    def assemble(version):
        return create_runtime(
            store=store,
            tool_executions=store,
            provider=Provider(),
            extensions=(Extension(id="run", version=version, run=(wrapper,)),),
        )

    first = assemble("1")
    await first.initialize()
    await first.submit_message(**KEY, content="Run after restart")
    assert (await first.restore(**KEY)).binding.extensions[0].points == ("run",)
    await assemble("1").restore(**KEY)
    with pytest.raises(ValueError, match="execution binding"):
        await assemble("2").restore(**KEY)
    history = await store.read_history(**KEY)
    await assemble("2").run_ready()
    assert await store.read_history(**KEY) == history


async def test_custom_extension_uses_same_registry_and_pipeline_contract(tmp_path: Path) -> None:
    class Config(BaseModel):
        model_config = ConfigDict(extra="forbid")
        fail: bool = False

    observed: list[str] = []

    def build(config: Config) -> Extension:
        async def publish(envelope: EventEnvelope, call_next) -> None:
            if config.fail:
                raise RuntimeError("extension failed")
            observed.append(envelope.event.event_id)
            await call_next(envelope)

        return Extension(id="custom", version="1", event_commit=(publish,))

    registry = ExtensionRegistry()
    registry.register("custom", "1", Config, build)
    with pytest.raises(ValueError):
        registry.resolve(ExtensionSpec(id="custom", version="1", config={"fail": "yes"}))
    assert registry.resolve(ExtensionSpec(id="custom", version="1")).event_commit
    with pytest.raises(ValueError, match="duplicate"):
        registry.resolve_all(
            (
                ExtensionSpec(id="custom", version="1"),
                ExtensionSpec(id="custom", version="1"),
            )
        )
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime_for_profile(
        store=store,
        tool_executions=store,
        provider=Provider(),
        profile=profile(ExtensionSpec(id="custom", version="1")),
        extension_registry=registry,
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    assert observed == [item.event.event_id for item in await runtime.history(**KEY)]


async def test_programmatic_extension_failure_is_isolated(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def broken(envelope: EventEnvelope, call_next) -> None:
        raise RuntimeError("custom exporter unavailable")

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(),
        extensions=(
            Extension(
                id="broken",
                version="1",
                event_commit=(broken,),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    assert (await runtime.restore(**KEY)).next_call() is None
    assert "committed event pipeline failed" in caplog.text


async def test_opentelemetry_is_selected_through_profile_extension(tmp_path: Path) -> None:
    registry = default_extension_registry()
    with pytest.raises(ValueError, match="requires a tracer or meter"):
        register_opentelemetry(registry)
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    register_opentelemetry(registry, tracer_provider=provider)
    try:
        store = SqliteRuntimeStore(tmp_path / "runtime.db")
        runtime = create_runtime_for_profile(
            store=store,
            tool_executions=store,
            provider=Provider(),
            profile=profile(
                ExtensionSpec(
                    id="opentelemetry",
                    version="1",
                    config={"causal_cache_size": 8, "provider_name": "test_provider"},
                )
            ),
            extension_registry=registry,
        )
        await runtime.initialize()
        await runtime.submit_message(**KEY, content="PRIVATE input")
        await runtime.run(**KEY)
        spans = exporter.get_finished_spans()
        history = await runtime.history(**KEY)
        assert {
            span.attributes["dura_agent.event.id"]
            for span in spans
            if "dura_agent.event.type" in span.attributes
        } == {item.event.event_id for item in history}
        assert {"invoke_agent", "chat"} <= {
            span.attributes.get("gen_ai.operation.name") for span in spans
        }
        agent_span = next(span for span in spans if span.name == "invoke_agent observed")
        assert agent_span.attributes["gen_ai.agent.name"] == "observed"
        assert "PRIVATE" not in repr([span.attributes for span in spans])
    finally:
        provider.shutdown()


def test_profile_parses_generic_extension_declarations(tmp_path: Path) -> None:
    agents = tmp_path / ".agents" / "agents"
    agents.mkdir(parents=True)
    (agents / "observed.agent.md").write_text(
        "---\nextensions:\n"
        "  - id: logging\n    version: '1'\n    config: {level: DEBUG}\n"
        "---\nBe helpful.\n",
        encoding="utf-8",
    )
    loaded = load_agent_profile(tmp_path, "observed")
    assert loaded.extensions == (
        ExtensionSpec(id="logging", version="1", config={"level": "DEBUG"}),
    )
    assert "extensions" not in loaded.metadata
    assert not hasattr(loaded, "interceptors")


async def test_profile_control_contributions_precede_caller_extensions(tmp_path: Path) -> None:
    trace: list[str] = []

    class EmptyConfig(BaseModel):
        pass

    class Control:
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

        version = "1"

        def __init__(self, id: str) -> None:
            self.id = id

        @property
        def binding(self) -> dict[str, JsonValue]:
            return {}

        async def intercept(self, context: InterceptorContext) -> Continue:
            trace.append(self.id)
            return Continue()

    registry = ExtensionRegistry()
    registry.register(
        "profile",
        "1",
        EmptyConfig,
        lambda config: Extension(
            id="profile",
            version="1",
            model_call=CallContributions(interceptors=(Control("profile"),)),
        ),
    )
    configured = profile(ExtensionSpec(id="profile", version="1"))
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime_for_profile(
        store=store,
        tool_executions=store,
        provider=Provider(),
        profile=configured,
        extension_registry=registry,
        extensions=(
            Extension(
                id="caller",
                version="1",
                model_call=CallContributions(interceptors=(Control("caller"),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    assert trace == ["profile", "caller"]
