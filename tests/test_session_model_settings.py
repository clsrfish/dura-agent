import sqlite3
from pathlib import Path
from typing import ClassVar

import pytest
from execution_helpers import (
    confirmation_operation,
    confirmation_tool,
    submit_confirmation,
    wait_for_child,
)
from pydantic import ValidationError

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime, create_runtime_for_profile
from dura_agent.core.execution import Continue, InterceptionPhase, ModelRequest
from dura_agent.core.profile import AgentProfile
from dura_agent.core.session import AgentSessionConfig
from dura_agent.core.session.events import (
    CallAwaitingEvent,
    ModelCallFinishedEvent,
    ToolCallDispatchedEvent,
)
from dura_agent.core.session.models import ModelSettings
from dura_agent.extensions import Extension
from dura_agent.extensions.contracts import CallContributions
from dura_agent.profiles import load_agent_profile
from dura_agent.runtime.contracts import CallContext


class Provider:
    def __init__(self):
        self.requests: list[ModelRequest] = []

    async def complete(self, context: CallContext) -> ModelCallFinishedEvent:
        request = context.model_request
        assert request is not None
        self.requests.append(request)
        return ModelCallFinishedEvent(
            session_id=context.session_id,
            operation_id=context.operation.operation_id,
            content="done",
            response_model=request.model.name if request.model else None,
        )


def test_profile_and_execution_reuse_session_model_settings_schema():
    for contract in (AgentProfile, AgentSessionConfig, ModelRequest):
        assert contract.model_fields["model"].annotation == ModelSettings | None


async def test_sessions_store_independent_settings_and_metadata_and_restore_original_defaults(
    tmp_path,
):
    database = tmp_path / "runtime.db"
    store = SqliteRuntimeStore(database)
    provider = Provider()
    original = ModelSettings(
        name="reasoning-model",
        provider="openai",
        reasoning_effort="high",
        context_window_tokens=128000,
    )
    other = ModelSettings(name="fast-model", reasoning_effort="low", context_window_tokens=32000)
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        default_session_config=AgentSessionConfig(max_operations_per_run=8, model=original),
    )
    await runtime.initialize()
    await runtime.create_session(
        session_id="one",
        metadata={"title": "Research", "labels": ["internal"]},
    )
    await runtime.create_session(
        session_id="two",
        config=AgentSessionConfig(max_operations_per_run=4, model=other),
        metadata={"title": "Quick response"},
    )
    resumed = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        default_session_config=AgentSessionConfig(
            max_operations_per_run=32,
            model=ModelSettings(name="new-default"),
        ),
    )
    for name, settings, limit in (("one", original, 8), ("two", other, 4)):
        key = {"session_id": name}
        session = await resumed.restore(**key)
        assert session.config.model == settings
        assert session.config.max_operations_per_run == limit
        assert session.metadata["title"]
        await resumed.submit_message(**key, content="run")
        await resumed.run(**key)
        assert (await resumed.restore(**key)).next_call() is None
        assert provider.requests[-1].model == settings
    with sqlite3.connect(database) as connection:
        assert connection.execute(
            "SELECT json_extract(config_json, '$.model.context_window_tokens') "
            "FROM agent_sessions WHERE session_id = 'one'"
        ).fetchone() == (128000,)
    with pytest.raises(ValueError, match="different configuration"):
        await resumed.create_session(
            session_id="one",
            config=AgentSessionConfig(max_operations_per_run=8, model=other),
        )


async def test_model_settings_are_checked_before_approval_and_reused_after_restart(
    tmp_path,
):
    settings = ModelSettings(
        name="model-a", provider="openai", reasoning_effort="high", context_window_tokens=64000
    )
    observations = []
    finalizations = []

    class Gate:
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before", "after")

        id = "gate"
        version = "1"

        @property
        def binding(self):
            return {}

        async def intercept(self, context):
            if context.phase == "after":
                finalizations.append(context.model_request)
                return Continue()
            observations.append(context.model_request)
            assert context.model_request.model == settings
            if context.child("confirmation"):
                return Continue()
            return wait_for_child(key="confirmation", operation=confirmation_operation("Proceed?"))

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    provider = Provider()
    extension = Extension(
        id="gate",
        version="1",
        tools=(confirmation_tool(),),
        model_call=CallContributions(
            interceptors=(Gate(),),
        ),
    )

    def assemble(default):
        return create_runtime(
            store=store,
            tool_executions=store,
            provider=provider,
            extensions=(extension,),
            default_session_config=AgentSessionConfig(max_operations_per_run=8, model=default),
        )

    key = {"session_id": "session"}
    runtime = assemble(settings)
    await runtime.initialize()
    await runtime.submit_message(**key, content="run")
    await runtime.run(**key)
    assert not provider.requests
    requested = next(
        item.event
        for item in await runtime.history(**key)
        if isinstance(item.event, ToolCallDispatchedEvent)
    )
    resumed = assemble(ModelSettings(name="different-default"))
    await submit_confirmation(
        resumed, **key, **dict(request_id=requested.request.request_id, approved=True)
    )
    await resumed.run(**key)
    assert (await resumed.restore(**key)).next_call() is None
    assert provider.requests == [observations[0]]
    assert observations[0] == observations[1]
    assert finalizations == provider.requests
    waiting = next(
        item.event
        for item in await runtime.history(**key)
        if isinstance(item.event, CallAwaitingEvent) and item.event.input_fingerprint is not None
    )
    assert waiting.input_fingerprint == provider.requests[0].fingerprint
    assert provider.requests[0].events[0].content == "run"
    assert (
        provider.requests[0].fingerprint
        != provider.requests[0]
        .model_copy(update={"model": settings.model_copy(update={"reasoning_effort": "low"})})
        .fingerprint
    )


async def test_interceptor_cannot_silently_change_session_model(tmp_path):
    class Reroute:
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

        id = "reroute"
        version = "1"

        @property
        def binding(self):
            return {}

        async def intercept(self, context):
            object.__setattr__(context.model_request, "model", ModelSettings(name="other"))
            return Continue()

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    provider = Provider()
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        default_session_config=AgentSessionConfig(
            max_operations_per_run=8, model=ModelSettings(name="chosen")
        ),
        extensions=(
            Extension(
                id="reroute",
                version="1",
                model_call=CallContributions(interceptors=(Reroute(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="run")
    with pytest.raises(ValueError, match="cannot mutate a model request"):
        await runtime.run(session_id="session")
    assert not provider.requests


async def test_profile_model_settings_are_shared_typed_config_and_bound(tmp_path: Path):
    agents = tmp_path / ".agents" / "agents"
    agents.mkdir(parents=True)
    (agents / "worker.agent.md").write_text(
        "---\nmodel:\n  name: deployment\n  provider: azure.ai.openai\n"
        "  reasoning_effort: high\n  context_window_tokens: 64000\n"
        "metadata:\n  team: research\n---\nBe precise.\n"
    )
    profile = load_agent_profile(tmp_path, "worker")
    assert isinstance(profile.model, ModelSettings)
    assert profile.model.context_window_tokens == 64000
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    provider = Provider()

    def assemble(selected):
        return create_runtime_for_profile(
            store=store,
            tool_executions=store,
            provider=provider,
            profile=selected,
        )

    runtime = assemble(profile)
    await runtime.initialize()
    key = {"session_id": "session"}
    await runtime.submit_message(**key, content="run")
    assert (await runtime.restore(**key)).config.model == profile.model
    assert (await runtime.restore(**key)).metadata["team"] == "research"
    changed = profile.model_copy(
        update={"model": profile.model.model_copy(update={"context_window_tokens": 32000})}
    )
    with pytest.raises(ValueError, match="execution binding"):
        await assemble(changed).restore(**key)
    await assemble(changed).run_ready()
    assert not provider.requests
    await runtime.run(**key)
    assert (await runtime.restore(**key)).next_call() is None
    assert provider.requests[0].model == profile.model


@pytest.mark.parametrize(
    "changes",
    [
        {"name": ""},
        {"name": " "},
        {"provider": " "},
        {"reasoning_effort": ""},
        {"context_window_tokens": 0},
        {"context_window_tokens": -1},
        {"context_window_tokens": True},
        {"context_window_tokens": "64000"},
        {"unknown": "value"},
    ],
)
def test_model_settings_reject_invalid_configuration(changes):
    with pytest.raises(ValidationError):
        ModelSettings.model_validate({"name": "model", **changes})


def test_unknown_settings_are_not_invented_and_reasoning_levels_remain_extensible():
    assert AgentSessionConfig(max_operations_per_run=8).model is None
    model = ModelSettings(name="custom", reasoning_effort="provider-specific-level")
    assert model.context_window_tokens is None
    assert model.provider is None
    with pytest.raises(ValidationError, match="frozen"):
        model.name = "changed"
