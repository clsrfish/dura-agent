from collections.abc import Sequence
from pathlib import Path
from typing import Literal, TypedDict

import pytest
from execution_helpers import confirmation_tool, model_result, submit_confirmation
from pydantic import JsonValue
from tool_arguments import DeployArguments

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime, create_runtime_for_profile
from dura_agent.core.profile import AgentProfile
from dura_agent.core.session import AgentSessionConfig
from dura_agent.core.session.events import (
    ModelCallFinishedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
)
from dura_agent.core.tools import ToolDefinition
from dura_agent.core.tools.contracts import ToolCall
from dura_agent.extensions.builtin.hitl import ApprovalConfig, ApprovalInterceptor
from dura_agent.extensions.contracts import CallContributions, Extension
from dura_agent.runtime.contracts import CallContext, RunContext
from dura_agent.runtime.engine import AgentRuntime
from dura_agent.runtime.tools import BoundTool, ToolRegistry
from dura_agent.runtime.tools.function import FunctionTool, ToolFunction


class SessionKey(TypedDict):
    session_id: str


KEY: SessionKey = {"session_id": "session"}


class Provider:
    def __init__(self, *responses: ModelCallFinishedEvent) -> None:
        self.responses = iter(responses)
        self.calls = 0
        self.tools: list[tuple[ToolDefinition, ...]] = []

    async def complete(self, context: CallContext) -> ModelCallFinishedEvent:
        request = context.model_request
        assert request is not None
        tools = request.tools
        self.calls += 1
        self.tools.append(tuple(tool.model_copy(deep=True) for tool in tools))
        return next(self.responses).model_copy(
            update={
                "session_id": context.session_id,
                "operation_id": context.operation.operation_id,
            }
        )


def definition(*, name: str = "deploy", version: str = "1") -> ToolDefinition:
    return ToolDefinition(
        name=name,
        description="Deploy a service.",
        version=version,
        input_schema=DeployArguments.model_json_schema(),
    )


def deploy_tool(
    definition: ToolDefinition,
    function: ToolFunction[DeployArguments],
    *,
    arguments_type: type[DeployArguments] = DeployArguments,
) -> BoundTool:
    tool = FunctionTool(
        name=definition.name,
        description=definition.description,
        version=definition.version,
        binding=definition.binding,
        arguments_type=arguments_type,
        function=function,
    )
    tool.definition.input_schema.clear()
    tool.definition.input_schema.update(definition.input_schema)
    return BoundTool.from_tool(tool)


def runtime_for(
    store: SqliteRuntimeStore,
    provider: Provider,
    tools: Sequence[BoundTool],
    *,
    profile: bool,
    extensions: Sequence[Extension] = (),
    metadata: dict[str, JsonValue] | None = None,
) -> AgentRuntime:
    extensions = (
        *((Extension(id="test_tools", version="1", tools=tuple(tools)),) if tools else ()),
        *extensions,
    )
    if profile:
        return create_runtime_for_profile(
            store=store,
            provider=provider,
            tool_executions=store,
            profile=AgentProfile(
                name="worker",
                relative_path="agents/worker.agent.md",
                system_prompt="Do work.",
                metadata=metadata or {},
            ),
            extensions=extensions,
        )
    return create_runtime(
        store=store,
        provider=provider,
        tool_executions=store,
        extensions=extensions,
        default_session_metadata=metadata,
    )


@pytest.mark.parametrize("profile", [False, True])
async def test_tool_manifest_is_effective_snapshot_not_user_metadata(
    tmp_path: Path, profile: bool
) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    tool = deploy_tool(definition(), lambda arguments: "done")
    runtime = runtime_for(
        store, Provider(), (tool,), profile=profile, metadata={"runtime.tools": []}
    )
    await runtime.initialize()
    session = await runtime.create_session(
        **KEY,
        config=(
            AgentSessionConfig(max_operations_per_run=32, system_prompt="Do work.")
            if profile
            else AgentSessionConfig(max_operations_per_run=5)
        ),
    )
    assert [tool.model_dump(mode="json") for tool in session.binding.tools] == [
        tool.definition.model_dump(mode="json")
    ]
    creation = await store.read_session_start(**KEY)
    assert creation is not None
    assert [tool.model_dump(mode="json") for tool in creation.binding.tools] == [
        tool.definition.model_dump(mode="json")
    ]


@pytest.mark.parametrize("profile", [False, True])
async def test_same_tools_resume_despite_registration_and_schema_key_order(
    tmp_path: Path, profile: bool
) -> None:
    database = tmp_path / "runtime.db"
    first_store = SqliteRuntimeStore(database)
    original = definition()
    other = definition(name="inspect")
    first = runtime_for(
        first_store,
        Provider(),
        (
            deploy_tool(other, lambda arguments: "inspected"),
            deploy_tool(original, lambda arguments: "deployed"),
        ),
        profile=profile,
    )
    await first.initialize()
    await first.submit_message(**KEY, content="Work")
    restored_store = SqliteRuntimeStore(database)
    reordered = original.model_copy(
        update={"input_schema": dict(reversed(list(original.input_schema.items())))}
    )
    restored = runtime_for(
        restored_store,
        Provider(model_result(content="Done")),
        (
            deploy_tool(reordered, lambda arguments: "deployed"),
            deploy_tool(other, lambda arguments: "inspected"),
        ),
        profile=profile,
    )

    await restored.restore(**KEY)
    await restored.run(**KEY)
    assert (await restored.restore(**KEY)).next_call() is None


@pytest.mark.parametrize("profile", [False, True])
@pytest.mark.parametrize("change", ["version", "schema", "name", "description", "removed"])
async def test_changed_tool_definitions_reject_restore_and_ready_work(
    tmp_path: Path, profile: bool, change: str
) -> None:
    class RestrictedArguments(DeployArguments):
        region: Literal["us"]

    database = tmp_path / "runtime.db"
    first_store = SqliteRuntimeStore(database)
    original = definition()
    first = runtime_for(
        first_store,
        Provider(),
        (deploy_tool(original, lambda arguments: "v1"),),
        profile=profile,
    )
    await first.initialize()
    await first.submit_message(**KEY, content="Deploy")
    changes: dict[str, dict[str, object]] = {
        "version": {"version": "2"},
        "schema": {"input_schema": RestrictedArguments.model_json_schema()},
        "name": {"name": "deploy_v2"},
        "description": {"description": "Deploy a different service."},
        "removed": {},
    }
    updated = original.model_copy(update=changes[change])
    second_store = SqliteRuntimeStore(database)
    provider = Provider()
    second = runtime_for(
        second_store,
        provider,
        ()
        if change == "removed"
        else (
            deploy_tool(
                updated,
                lambda arguments: "v2",
                arguments_type=RestrictedArguments if change == "schema" else DeployArguments,
            ),
        ),
        profile=profile,
        metadata={"runtime.tools": [original.model_dump(mode="json")]},
    )

    with pytest.raises(ValueError, match="execution binding"):
        await second.restore(**KEY)
    await second.run_ready()
    assert provider.calls == 0


@pytest.mark.parametrize("profile", [False, True])
async def test_approval_for_v1_cannot_execute_v2(tmp_path: Path, profile: bool) -> None:
    database = tmp_path / "runtime.db"
    store = SqliteRuntimeStore(database)
    calls: list[str] = []

    async def invoke_v1(arguments: DeployArguments) -> JsonValue:
        calls.append("v1")
        return "deployed"

    async def invoke_v2(arguments: DeployArguments) -> JsonValue:
        calls.append("v2")
        return "different deployment"

    extension = Extension(
        id="hitl",
        version="1",
        tools=(confirmation_tool(),),
        tool_call=CallContributions(
            interceptors=(ApprovalInterceptor(config=ApprovalConfig(approval_tools=("deploy",))),)
        ),
    )
    original = runtime_for(
        store,
        Provider(
            model_result(
                content="",
                tool_calls=(
                    ToolCall(tool_call_id="deployment", name="deploy", arguments={"region": "us"}),
                ),
            )
        ),
        (deploy_tool(definition(), invoke_v1),),
        profile=profile,
        extensions=(extension,),
    )
    await original.initialize()
    await original.submit_message(**KEY, content="Deploy")
    await original.run(**KEY)
    request = next(
        item.event.request
        for item in await original.history(**KEY)
        if isinstance(item.event, ToolCallDispatchedEvent)
    )
    response = dict(request_id=request.request_id, approved=True)
    second_store = SqliteRuntimeStore(database)
    changed = runtime_for(
        second_store,
        Provider(),
        (deploy_tool(definition(version="2"), invoke_v2),),
        profile=profile,
        extensions=(extension,),
    )
    with pytest.raises(ValueError, match="execution binding"):
        await changed.restore(**KEY)
    with pytest.raises(ValueError, match="execution binding"):
        await submit_confirmation(changed, **KEY, **response)
    await submit_confirmation(original, **KEY, **response)
    with pytest.raises(ValueError, match="execution binding"):
        await changed.run(**KEY)
    await changed.run_ready()
    assert calls == []

    unchanged = runtime_for(
        second_store,
        Provider(model_result(content="Done")),
        (deploy_tool(definition(), invoke_v1),),
        profile=profile,
        extensions=(extension,),
    )
    await unchanged.restore(**KEY)
    await unchanged.run(**KEY)
    assert (await unchanged.restore(**KEY)).next_call() is None
    assert calls == ["v1"]
    assert (
        sum(
            (
                isinstance(item.event, ToolCallFinishedEvent)
                and item.event.tool_call_id == "deployment"
            )
            for item in await unchanged.history(**KEY)
        )
        == 1
    )


@pytest.mark.parametrize("profile", [False, True])
async def test_observation_only_changes_preserve_tool_binding(
    tmp_path: Path, profile: bool
) -> None:
    database = tmp_path / "runtime.db"
    first_store = SqliteRuntimeStore(database)
    observed: list[str] = []

    async def instrument(context: RunContext, call_next):
        observed.append(context.run_id)
        return await call_next(context)

    first = runtime_for(
        first_store,
        Provider(),
        (deploy_tool(definition(), lambda arguments: "done"),),
        profile=profile,
        extensions=(
            Extension(
                id="log",
                version="1",
                bind_to_session=False,
                run=(instrument,),
            ),
        ),
    )
    await first.initialize()
    await first.submit_message(**KEY, content="Work")
    second_store = SqliteRuntimeStore(database)
    second = runtime_for(
        second_store,
        Provider(model_result(content="Done")),
        (deploy_tool(definition(), lambda arguments: "done"),),
        profile=profile,
        extensions=(
            Extension(
                id="log",
                version="2",
                bind_to_session=False,
                run=(instrument,),
            ),
        ),
    )
    await second.restore(**KEY)
    await second.run_ready()
    assert len(observed) == 1 and observed[0]
    session = await second.restore(**KEY)
    assert session.next_call() is None
    assert isinstance(session.last_event, ModelCallFinishedEvent)
    assert session.last_event.content == "Done"


def test_registry_snapshot_freezes_only_its_own_catalog_and_definitions() -> None:
    original = definition()
    source = ToolRegistry((deploy_tool(original, lambda arguments: "done"),))
    snapshot = source.snapshot()
    exposed = snapshot.get("deploy").definition
    exposed.input_schema["required"] = []
    properties = exposed.input_schema["properties"]
    assert isinstance(properties, dict)
    properties["region"] = {"type": "number"}
    source.register(deploy_tool(definition(name="inspect"), lambda arguments: "inspected"))

    assert snapshot.definitions() == (original,)
    assert len(source.definitions()) == 2
    with pytest.raises(ValueError, match="snapshot is frozen"):
        snapshot.register(deploy_tool(definition(name="inspect"), lambda arguments: "inspected"))


async def test_source_registry_additions_and_replacements_do_not_change_runtime_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    calls: list[str] = []

    async def deploy(arguments: DeployArguments) -> JsonValue:
        calls.append("original")
        return "deployed"

    async def replaced(arguments: DeployArguments) -> JsonValue:
        calls.append("replacement")
        return "different deployment"

    original = definition()
    source = ToolRegistry((deploy_tool(original, deploy),))
    provider = Provider(
        model_result(
            content="",
            tool_calls=(
                ToolCall(tool_call_id="deploy", name="deploy", arguments={"region": "us"}),
                ToolCall(tool_call_id="added", name="added", arguments={"region": "us"}),
            ),
        ),
        model_result(content="Done"),
    )
    runtime = create_runtime(
        store=store,
        provider=provider,
        tool_executions=store,
        extensions=(Extension(id="test_tools", version="1", tools=(source.get("deploy"),)),),
    )
    source.register(deploy_tool(definition(name="added"), replaced))
    monkeypatch.setitem(
        source._tools,
        "deploy",
        deploy_tool(definition(version="2"), replaced),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Deploy")
    await runtime.run(**KEY)

    assert provider.tools == [(original,), (original,)]
    assert calls == ["original"]
    finished = [
        item.event
        for item in await runtime.history(**KEY)
        if isinstance(item.event, ToolCallFinishedEvent)
    ]
    assert [(item.outcome, item.result) for item in finished] == [
        ("succeeded", "deployed"),
        ("failed", "tool not found: added"),
    ]
    creation = await store.read_session_start(**KEY)
    assert creation is not None
    assert [tool.model_dump(mode="json") for tool in creation.binding.tools] == [
        original.model_dump(mode="json")
    ]


@pytest.mark.parametrize("profile", [False, True])
async def test_model_cannot_mutate_runtime_tool_schema(tmp_path: Path, profile: bool) -> None:
    class MutatingProvider(Provider):
        async def complete(self, context: CallContext) -> ModelCallFinishedEvent:
            request = context.model_request
            assert request is not None
            tools = request.tools
            response = await super().complete(context)
            tools[0].input_schema["required"] = []
            return response

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    original = definition()
    provider = MutatingProvider(
        model_result(
            content="",
            tool_calls=(
                ToolCall(tool_call_id="deploy", name="deploy", arguments={"region": "us"}),
            ),
        ),
        model_result(content="Done"),
    )
    runtime = runtime_for(
        store,
        provider,
        (deploy_tool(original, lambda arguments: "deployed"),),
        profile=profile,
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Deploy")
    await runtime.run(**KEY)

    assert provider.tools == [(definition(),), (definition(),)]
    assert original == definition()
    finished = next(
        item.event
        for item in await runtime.history(**KEY)
        if isinstance(item.event, ToolCallFinishedEvent)
    )
    assert finished.outcome == "succeeded"
    creation = await store.read_session_start(**KEY)
    assert creation is not None
    assert [tool.model_dump(mode="json") for tool in creation.binding.tools] == [
        original.model_dump(mode="json")
    ]


@pytest.mark.parametrize("profile", [False, True])
@pytest.mark.parametrize("change", ["version", "schema", "name"])
async def test_mutated_tool_definition_cannot_execute_pending_approval(
    tmp_path: Path, profile: bool, change: str
) -> None:
    class MutableTool:
        arguments_type = DeployArguments

        def __init__(self) -> None:
            self.definition = definition()
            self.calls = 0

        async def invoke(self, arguments: DeployArguments) -> JsonValue:
            self.calls += 1
            return "deployed"

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    tool = MutableTool()
    original = tool.definition.model_copy(deep=True)
    provider = Provider(
        model_result(
            content="",
            tool_calls=(
                ToolCall(tool_call_id="deploy", name="deploy", arguments={"region": "us"}),
            ),
        ),
        model_result(content="Done"),
    )
    runtime = runtime_for(
        store,
        provider,
        (BoundTool.from_tool(tool),),
        profile=profile,
        extensions=(
            Extension(
                id="hitl",
                version="1",
                tools=(confirmation_tool(),),
                tool_call=CallContributions(
                    interceptors=(
                        ApprovalInterceptor(config=ApprovalConfig(approval_tools=("deploy",))),
                    )
                ),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Deploy")
    await runtime.run(**KEY)
    request = next(
        item.event.request
        for item in await runtime.history(**KEY)
        if isinstance(item.event, ToolCallDispatchedEvent)
    )
    if change == "schema":
        tool.definition.input_schema["required"] = []
    else:
        tool.definition = tool.definition.model_copy(
            update={"version": "2"} if change == "version" else {"name": "deploy_v2"}
        )
    await submit_confirmation(runtime, **KEY, **dict(request_id=request.request_id, approved=True))
    await runtime.run(**KEY)

    assert tool.calls == 0
    assert provider.tools == [(confirmation_tool().definition, original)] * 2
    finished = next(
        item.event
        for item in await runtime.history(**KEY)
        if isinstance(item.event, ToolCallFinishedEvent) and item.event.tool_call_id == "deploy"
    )
    assert finished.outcome == "failed"
    assert finished.result == "tool definition changed after binding: deploy"
    creation = await store.read_session_start(**KEY)
    assert creation is not None
    assert creation.binding.tools == (confirmation_tool().definition, original)
