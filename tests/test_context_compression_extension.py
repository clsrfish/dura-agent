from pathlib import Path

import pytest
from test_event_runtime import KEY, Provider

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.events import OperationCompletedEvent, ReasoningEvent
from dura_agent.core.runs import RunState
from dura_agent.extensions.builtin import default_extension_registry
from dura_agent.extensions.builtin.context_compression import (
    ContextCompressionConfig,
    ContextCompressionWrapper,
    context_compression_extension,
)
from dura_agent.extensions.spec import ExtensionSpec


def test_context_compression_scaffold_has_typed_factory_and_model_wrapper() -> None:
    extension = context_compression_extension(ContextCompressionConfig())
    registered = default_extension_registry().resolve(
        ExtensionSpec(id="context_compression", version="1", config={})
    )
    assert registered == extension
    assert (extension.id, extension.version) == ("context_compression", "1")
    assert len(extension.model_call.control_wrappers) == 1
    assert isinstance(extension.model_call.control_wrappers[0], ContextCompressionWrapper)
    assert extension.model_call.interceptors == ()
    assert extension.model_call.observers == ()
    assert extension.tool_call.interceptors == ()
    assert extension.tool_call.control_wrappers == ()
    assert extension.tool_call.observers == ()
    assert extension.tools == ()
    assert extension.run.observers == ()
    assert extension.event_commit.observers == ()


def test_context_compression_scaffold_rejects_unimplemented_configuration() -> None:
    with pytest.raises(ValueError, match="unknown extension config"):
        default_extension_registry().resolve(
            ExtensionSpec(id="context_compression", version="1", config={"max_tokens": 100})
        )
    with pytest.raises(ValueError, match="Extra inputs"):
        ContextCompressionConfig.model_validate({"max_tokens": 100})


async def test_context_compression_scaffold_fails_without_calling_provider(
    tmp_path: Path,
) -> None:
    database = tmp_path / "runtime.db"
    provider = Provider()

    def assemble():
        store = SqliteRuntimeStore(database)
        return create_runtime(
            repository=store,
            tool_executions=store,
            provider=provider,
            extensions=(context_compression_extension(ContextCompressionConfig()),),
        )

    runtime = assemble()
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    with pytest.raises(NotImplementedError, match="context compression is not implemented"):
        await runtime.run(**KEY)
    assert provider.requests == []
    events = [item.event for item in await runtime.history(**KEY)]
    failures = [event for event in events if isinstance(event, OperationCompletedEvent)]
    assert len(failures) == 1
    assert failures[0].outcome == "failed"
    assert "NotImplementedError" in failures[0].error
    assert not any(isinstance(event, ReasoningEvent) for event in events)
    resumed = assemble()
    assert (await resumed.run(**KEY)).state == RunState.BLOCKED
    assert await resumed.run_ready() == []
    assert provider.requests == []
