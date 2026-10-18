from pathlib import Path
from typing import ClassVar

import pytest
from pydantic import BaseModel, JsonValue
from tool_arguments import EmptyArguments

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime_for_profile
from dura_agent.core.approval import ApprovalResponse
from dura_agent.core.events import ApprovalRequestedEvent, ToolCallFinishedEvent
from dura_agent.core.execution import Continue, InterceptionPhase, InterceptorContext
from dura_agent.core.model import ModelMessage, ModelRequest, ModelResponse, ModelSettings
from dura_agent.core.profile import AgentProfile, ExtensionSpec, ResourceDocument
from dura_agent.core.session.models import RunState
from dura_agent.core.storage import EventEnvelope
from dura_agent.core.tools import BoundTool, ToolDefinition
from dura_agent.core.tools.contracts import ToolCall
from dura_agent.core.tools.function import FunctionTool
from dura_agent.extensions.builtin import default_extension_registry
from dura_agent.extensions.builtin.tools.skills import SkillCatalog
from dura_agent.extensions.contracts import CallContributions, Extension
from dura_agent.profiles import load_agent_profile

KEY = {"session_id": "session"}


class EmptyConfig(BaseModel):
    pass


class Provider:
    def __init__(self, *responses: ModelResponse) -> None:
        self.responses = iter(responses)
        self.tools: list[tuple[ToolDefinition, ...]] = []
        self.messages: list[tuple[ModelMessage, ...]] = []

    async def complete(self, request: ModelRequest) -> ModelResponse:
        messages = request.messages
        tools = request.tools
        self.messages.append(tuple(messages))
        self.tools.append(tuple(tools))
        return next(self.responses)


class Probe:
    phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

    id = "probe"
    version = "1"

    def __init__(self, trace: list[str]) -> None:
        self.trace = trace

    @property
    def binding(self) -> dict[str, JsonValue]:
        return {}

    async def intercept(self, context: InterceptorContext) -> Continue:
        if context.operation.kind == "tool":
            self.trace.append(context.operation.name)
        return Continue()


def _profile() -> AgentProfile:
    return AgentProfile(
        name="worker",
        relative_path="agents/worker.agent.md",
        system_prompt="Do work.",
        builtin_tools=("echo",),
    )


async def test_programmatic_profile_persists_configuration_and_replays_without_source_files(
    tmp_path,
):
    profile = AgentProfile(
        name="memory",
        system_prompt="Be precise.",
        model=ModelSettings(name="model", reasoning_effort="high", context_window_tokens=32000),
        skills=(ResourceDocument(name="writer", content="Write clearly."),),
        metadata={"team": "research"},
    )
    assert profile.relative_path is None
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    provider = Provider(ModelResponse(content="Done"))
    runtime = create_runtime_for_profile(
        store=store, tool_executions=store, provider=provider, profile=profile
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Hello")
    assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    assert {tool.name for tool in provider.tools[0]} == {"load_skill", "load_skill_resource"}
    restored_profile = AgentProfile.model_validate_json(profile.model_dump_json())
    resumed = create_runtime_for_profile(
        store=store, tool_executions=store, provider=Provider(), profile=restored_profile
    )
    session = await resumed.restore(**KEY)
    assert session.record.config.model == profile.model
    assert session.record.config.system_prompt == profile.system_prompt
    assert session.metadata["team"] == "research"
    assert session.record.binding.profile_name == "memory"
    assert all(
        EventEnvelope.model_validate_json(item.model_dump_json()) == item
        for item in session.history
    )
    assert (await resumed.run(**KEY)).state == RunState.IDLE
    assert not (tmp_path / ".agents").exists()


def _skill_profile(root: Path) -> AgentProfile:
    skill = root / ".agents" / "skills" / "writer"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: writer\ndescription: Write helpful text\n---\nPrivate instructions."
    )
    (skill / "template.txt").write_text("Pinned template")
    agents = root / ".agents" / "agents"
    agents.mkdir()
    (agents / "worker.agent.md").write_text("---\nskills: [writer]\n---\nDo work.")
    return load_agent_profile(root, "worker")


@pytest.mark.parametrize("restart", [False, True])
async def test_profile_skill_discovery_loading_and_durable_snapshot(
    tmp_path: Path, restart: bool
) -> None:
    profile = _skill_profile(tmp_path)
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    provider = Provider(
        ModelResponse(
            content="",
            tool_calls=(
                ToolCall(tool_call_id="load", name="load_skill", arguments={"name": "writer"}),
            ),
        ),
        ModelResponse(
            content="",
            tool_calls=(
                ToolCall(
                    tool_call_id="resource",
                    name="load_skill_resource",
                    arguments={"name": "writer", "path": "template.txt"},
                ),
            ),
        ),
        ModelResponse(content="Done"),
    )
    runtime = create_runtime_for_profile(
        store=store,
        provider=provider,
        tool_executions=store,
        profile=profile,
        default_max_operations_per_run=3 if restart else 32,
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Write")
    (tmp_path / ".agents" / "skills" / "writer" / "template.txt").write_text("Changed template")
    first = await runtime.run(**KEY)
    if restart:
        assert first.state == RunState.OPERATION_LIMIT
        restarted_store = SqliteRuntimeStore(tmp_path / "runtime.db")
        runtime = create_runtime_for_profile(
            store=restarted_store,
            provider=provider,
            tool_executions=restarted_store,
            profile=profile,
            default_max_operations_per_run=3,
        )
        assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    else:
        assert first.state == RunState.COMPLETED
    definition = provider.tools[0][0]
    assert definition.name == "load_skill"
    assert definition.version == "1"
    assert [tool.name for tool in provider.tools[0]] == ["load_skill", "load_skill_resource"]
    assert "Write helpful text" in definition.description
    assert "Private instructions." not in definition.description
    assert "Pinned template" not in definition.description
    assert all("Private instructions." not in str(message) for message in provider.messages[0])
    history = await runtime.history(**KEY)
    finished = next(item.event for item in history if isinstance(item.event, ToolCallFinishedEvent))
    assert finished.outcome == "succeeded"
    assert finished.result == (
        SkillCatalog.from_resources(profile.skills).get("writer").to_tool_result()
    )
    assert isinstance(finished.result, dict)
    assert finished.result["resources"] == ["template.txt"]
    assert all("Pinned template" not in str(message) for message in provider.messages[1])
    resource = next(
        item.event
        for item in history
        if isinstance(item.event, ToolCallFinishedEvent) and item.event.tool_call_id == "resource"
    )
    assert resource.outcome == "succeeded"
    assert resource.result == {
        "name": "writer",
        "version": SkillCatalog.from_resources(profile.skills).get("writer").version,
        "path": "template.txt",
        "content": "Pinned template",
    }
    assert any("Pinned template" in str(message) for message in provider.messages[2])
    record = await store.read_session(**KEY)
    assert record is not None
    assert "agent.skills" not in record.metadata
    assert record.binding.config == record.config
    assert [item.model_dump(mode="json") for item in record.binding.interceptors] == []

    restored_store = SqliteRuntimeStore(tmp_path / "runtime.db")
    restored = create_runtime_for_profile(
        store=restored_store,
        provider=Provider(),
        tool_executions=restored_store,
        profile=profile,
        default_max_operations_per_run=3 if restart else 32,
    )
    await restored.restore(**KEY)
    assert [item.event for item in await restored.history(**KEY)] == [
        item.event for item in history
    ]

    changed = create_runtime_for_profile(
        store=restored_store,
        provider=Provider(),
        tool_executions=restored_store,
        profile=load_agent_profile(tmp_path, "worker"),
    )
    with pytest.raises(ValueError, match="execution binding"):
        await changed.restore(**KEY)


async def test_profile_approval_precedes_next_extension_and_survives_restart(
    tmp_path: Path,
) -> None:
    profile = _profile().model_copy(
        update={
            "extensions": (
                ExtensionSpec(
                    id="hitl",
                    version="1",
                    config={"approval": {"approval_tools": ["echo"], "allowed_actors": ["alice"]}},
                ),
                ExtensionSpec(id="probe", version="1"),
            )
        }
    )
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    trace: list[str] = []
    registry = default_extension_registry()
    registry.register(
        "probe",
        "1",
        EmptyConfig,
        lambda config: Extension(
            id="probe", version="1", tool_call=CallContributions(interceptors=(Probe(trace),))
        ),
    )
    runtime = create_runtime_for_profile(
        store=store,
        tool_executions=store,
        provider=Provider(
            ModelResponse(
                content="",
                tool_calls=(
                    ToolCall(tool_call_id="echo", name="echo", arguments={"text": "approved"}),
                ),
            )
        ),
        profile=profile,
        extension_registry=registry,
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Echo")
    assert (await runtime.run(**KEY)).state == RunState.WAITING
    assert trace == []
    history = await runtime.history(**KEY)
    assert not any(isinstance(item.event, ToolCallFinishedEvent) for item in history)
    requested = next(
        item.event for item in history if isinstance(item.event, ApprovalRequestedEvent)
    )

    restored_store = SqliteRuntimeStore(tmp_path / "runtime.db")
    restored = create_runtime_for_profile(
        store=restored_store,
        tool_executions=restored_store,
        provider=Provider(ModelResponse(content="Done")),
        profile=profile,
        extension_registry=registry,
    )
    await restored.restore(**KEY)
    with pytest.raises(ValueError, match="actor"):
        await restored.submit_approval(
            **KEY,
            response=ApprovalResponse(
                request_id=requested.request.request_id, actor_id="mallory", approved=True
            ),
        )
    response = ApprovalResponse(
        request_id=requested.request.request_id, actor_id="alice", approved=True
    )
    assert (await restored.submit_approval(**KEY, response=response)).created
    assert not (await restored.submit_approval(**KEY, response=response)).created
    assert (await restored.run(**KEY)).state == RunState.COMPLETED
    assert trace == ["echo"]
    finished = [
        item.event
        for item in await restored.history(**KEY)
        if isinstance(item.event, ToolCallFinishedEvent)
    ]
    assert len(finished) == 1
    assert finished[0].result == "approved"


@pytest.mark.parametrize("field", ["description", "version", "input_schema"])
async def test_changed_effective_tool_descriptor_rejects_resume(tmp_path: Path, field: str) -> None:
    class ChangedArguments(EmptyArguments):
        new: str

    profile = _profile()
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    definition = ToolDefinition(
        name="custom", version="1", description="Original", input_schema={"type": "object"}
    )
    runtime = create_runtime_for_profile(
        store=store,
        tool_executions=store,
        provider=Provider(),
        profile=profile,
        extensions=(
            Extension(
                id="test_tools",
                version="1",
                tools=(
                    BoundTool.from_tool(
                        FunctionTool(
                            name=definition.name,
                            description=definition.description,
                            version=definition.version,
                            binding=definition.binding,
                            arguments_type=EmptyArguments,
                            function=lambda arguments: "ok",
                        )
                    ),
                ),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Wait")
    changes: dict[str, JsonValue] = {
        "description": "Changed",
        "version": "2",
        "input_schema": {"type": "object", "properties": {"new": {"type": "string"}}},
    }
    updated = definition.model_copy(update={field: changes[field]})
    resumed = create_runtime_for_profile(
        store=store,
        tool_executions=store,
        provider=Provider(),
        profile=profile,
        extensions=(
            Extension(
                id="test_tools",
                version="1",
                tools=(
                    BoundTool.from_tool(
                        FunctionTool(
                            name=updated.name,
                            description=updated.description,
                            version=updated.version,
                            binding=updated.binding,
                            arguments_type=ChangedArguments
                            if field == "input_schema"
                            else EmptyArguments,
                            function=lambda arguments: "ok",
                        )
                    ),
                ),
            ),
        ),
    )
    with pytest.raises(ValueError, match=r"different .*configuration|execution"):
        await resumed.restore(**KEY)
    assert await resumed.run_ready() == []


async def test_changed_typed_policy_rejects_resume(tmp_path: Path) -> None:
    profile = _profile().model_copy(
        update={"extensions": (ExtensionSpec(id="hitl", version="1", config={"approval": {}}),)}
    )
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime_for_profile(
        store=store, tool_executions=store, provider=Provider(), profile=profile
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Wait")
    changed = profile.model_copy(
        update={
            "extensions": (
                ExtensionSpec(
                    id="hitl", version="1", config={"approval": {"denied_tools": ["echo"]}}
                ),
            )
        }
    )
    resumed = create_runtime_for_profile(
        store=store, tool_executions=store, provider=Provider(), profile=changed
    )
    with pytest.raises(ValueError, match="execution binding"):
        await resumed.restore(**KEY)


async def test_changed_effective_default_budget_rejects_resume(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime_for_profile(
        store=store,
        tool_executions=store,
        provider=Provider(),
        profile=_profile(),
        default_max_operations_per_run=10,
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Wait")
    resumed = create_runtime_for_profile(
        store=store,
        tool_executions=store,
        provider=Provider(),
        profile=_profile(),
        default_max_operations_per_run=20,
    )
    with pytest.raises(ValueError, match=r"different .*configuration|execution"):
        await resumed.restore(**KEY)


async def test_profile_binding_includes_skill_body_and_resources(tmp_path: Path) -> None:
    profile = _profile().model_copy(
        update={
            "skills": (
                ResourceDocument(
                    name="one",
                    relative_path="skills/one.md",
                    content="body",
                    resources={"resource.txt": "original"},
                ),
            )
        }
    )
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime_for_profile(
        store=store, tool_executions=store, provider=Provider(), profile=profile
    )
    await runtime.initialize()
    original = (await runtime.create_session(session_id="original")).binding
    for update in ({"content": "changed"}, {"resources": {"resource.txt": "changed"}}):
        changed = profile.model_copy(
            update={"skills": (profile.skills[0].model_copy(update=update),)}
        )
        runtime = create_runtime_for_profile(
            store=store, tool_executions=store, provider=Provider(), profile=changed
        )
        binding = (await runtime.create_session(session_id=next(iter(update)))).binding
        assert binding != original


@pytest.mark.parametrize("name", ["load_skill", "load_skill_resource"])
def test_skill_tool_collision_is_rejected(tmp_path: Path, name: str) -> None:
    profile = _profile().model_copy(
        update={"skills": (ResourceDocument(name="one", relative_path="one.md", content="body"),)}
    )
    duplicate = BoundTool.from_tool(
        FunctionTool(
            name=name,
            description="conflict",
            arguments_type=EmptyArguments,
            function=lambda arguments: None,
        )
    )
    with pytest.raises(ValueError, match="already registered"):
        store = SqliteRuntimeStore(tmp_path / "runtime.db")
        create_runtime_for_profile(
            store=store,
            provider=Provider(),
            tool_executions=store,
            profile=profile,
            extensions=(Extension(id="duplicate", version="1", tools=(duplicate,)),),
        )


def test_profile_extension_interceptor_ids_cannot_collide(tmp_path: Path) -> None:
    from dura_agent.extensions.builtin.hitl import ApprovalInterceptor

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    profile = _profile().model_copy(
        update={
            "extensions": (
                ExtensionSpec(id="hitl", version="1", config={"approval": {}}),
                ExtensionSpec(id="duplicate", version="1"),
            )
        }
    )
    registry = default_extension_registry()
    registry.register(
        "duplicate",
        "1",
        EmptyConfig,
        lambda config: Extension(
            id="duplicate",
            version="1",
            tool_call=CallContributions(interceptors=(ApprovalInterceptor(),)),
        ),
    )
    with pytest.raises(ValueError, match="unique"):
        create_runtime_for_profile(
            store=store,
            tool_executions=store,
            provider=Provider(),
            profile=profile,
            extension_registry=registry,
        )


async def test_custom_profile_extension_registry_needs_no_new_profile_field(tmp_path: Path) -> None:
    class AuditConfig(BaseModel):
        label: str

    class Audit(Probe):
        id = "audit"

        def __init__(self, config: AuditConfig) -> None:
            super().__init__([])
            self.config = config

        @property
        def binding(self) -> dict[str, JsonValue]:
            return {"label": self.config.label}

    registry = default_extension_registry()
    registry.register(
        "audit",
        "1",
        AuditConfig,
        lambda config: Extension(
            id="audit", version="1", tool_call=CallContributions(interceptors=(Audit(config),))
        ),
    )
    profile = _profile().model_copy(
        update={"extensions": (ExtensionSpec(id="audit", version="1", config={"label": "custom"}),)}
    )
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime_for_profile(
        store=store,
        tool_executions=store,
        provider=Provider(ModelResponse(content="Done")),
        profile=profile,
        extension_registry=registry,
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    record = await store.read_session(**KEY)
    assert record is not None
    assert [item.model_dump(mode="json") for item in record.binding.interceptors] == [
        {
            "hook": "tool_call",
            "id": "audit",
            "version": "1",
            "config": {"label": "custom"},
            "phases": ["before"],
        }
    ]
