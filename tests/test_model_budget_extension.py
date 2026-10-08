from pathlib import Path

import pytest
from test_event_runtime import KEY, Provider

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.events import (
    InterceptionFailedEvent,
    InterceptionPassedEvent,
    OperationStartedEvent,
)
from dura_agent.core.runs import RunState
from dura_agent.extensions.builtin import default_extension_registry
from dura_agent.extensions.builtin.model_budget import (
    ModelBudgetConfig,
    ModelBudgetInterceptor,
    model_budget_extension,
)
from dura_agent.extensions.spec import ExtensionSpec


def test_model_budget_scaffold_has_typed_factory_and_model_hook() -> None:
    extension = model_budget_extension(ModelBudgetConfig())
    registered = default_extension_registry().resolve(
        ExtensionSpec(id="model_budget", version="1", config={})
    )
    assert registered == extension
    assert (extension.id, extension.version) == ("model_budget", "1")
    assert len(extension.model_call.interceptors) == 1
    interceptor = extension.model_call.interceptors[0]
    assert isinstance(interceptor, ModelBudgetInterceptor)
    assert (interceptor.id, interceptor.version, interceptor.binding) == ("model_budget", "1", {})
    assert extension.tool_call.interceptors == ()
    assert extension.model_call.control_wrappers == ()
    assert extension.model_call.observers == ()
    assert extension.tools == ()
    assert extension.run.observers == ()
    assert extension.event_commit.observers == ()


def test_model_budget_scaffold_does_not_accept_unimplemented_configuration() -> None:
    with pytest.raises(ValueError, match="unknown extension config"):
        default_extension_registry().resolve(
            ExtensionSpec(id="model_budget", version="1", config={"limit": 100})
        )
    with pytest.raises(ValueError, match="Extra inputs"):
        ModelBudgetConfig.model_validate({"limit": 100})


async def test_model_budget_scaffold_fails_explicitly_without_calling_provider(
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
            extensions=(model_budget_extension(ModelBudgetConfig()),),
        )

    runtime = assemble()
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    with pytest.raises(NotImplementedError, match="budget enforcement is not implemented"):
        await runtime.run(**KEY)
    assert provider.requests == []
    events = [item.event for item in await runtime.history(**KEY)]
    failures = [event for event in events if isinstance(event, InterceptionFailedEvent)]
    assert len(failures) == 1
    assert "NotImplementedError" in failures[0].error
    assert not any(
        isinstance(event, InterceptionPassedEvent | OperationStartedEvent) for event in events
    )
    resumed = assemble()
    assert (await resumed.run(**KEY)).state == RunState.BLOCKED
    assert await resumed.run_ready() == []
    assert provider.requests == []
