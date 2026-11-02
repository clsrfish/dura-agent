from inspect import signature
from pathlib import Path

import pytest
from execution_helpers import model_result
from pydantic import BaseModel, ConfigDict
from test_event_runtime import KEY, Provider
from tool_arguments import EmptyArguments

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime, create_runtime_for_profile
from dura_agent.core.profile import AgentProfile, ExtensionSpec, ResourceDocument
from dura_agent.core.session.events import ModelCallFinishedEvent, ToolCallFinishedEvent
from dura_agent.core.tools import ToolDefinition
from dura_agent.core.tools.contracts import ToolCall
from dura_agent.extensions import Extension
from dura_agent.extensions.builtin import default_extension_registry
from dura_agent.extensions.builtin.tools import builtin_tools_extension
from dura_agent.extensions.builtin.tools.echo import EchoArguments
from dura_agent.runtime.engine import AgentRuntime
from dura_agent.runtime.execution.handler import build_operation_handler
from dura_agent.runtime.tools import BoundTool, ToolCatalog, ToolNotFoundError
from dura_agent.runtime.tools.function import FunctionTool


def test_composition_exposes_one_tool_injection_path() -> None:
    assert "tools" not in signature(create_runtime).parameters
    assert "extra_tools" not in signature(create_runtime_for_profile).parameters


def echo_request(name: str = "echo", arguments=None) -> ModelCallFinishedEvent:
    return model_result(
        content="",
        tool_calls=(
            ToolCall(tool_call_id="call", name=name, arguments=arguments or {"text": "hi"}),
        ),
    )


async def test_builtin_skill_and_echo_use_the_same_tool_contribution(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    extension = builtin_tools_extension(
        enabled=("echo",),
        skills=(
            ResourceDocument(name="writer", relative_path="writer/SKILL.md", content="Write."),
        ),
    )
    assert [tool.definition.name for tool in extension.tools] == [
        "echo",
        "load_skill",
        "load_skill_resource",
    ]
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(
            echo_request("load_skill", {"name": "writer"}), model_result(content="OK")
        ),
        extensions=(extension,),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Write")
    await runtime.run(**KEY)
    event = next(
        item.event
        for item in await runtime.history(**KEY)
        if isinstance(item.event, ToolCallFinishedEvent)
    )
    assert isinstance(event.result, dict) and event.result["content"] == "Write."
    session = await runtime.restore(**KEY)
    assert [(item.id, item.version) for item in session.binding.extensions] == [
        ("builtin_tools", "1")
    ]


async def test_builtin_tools_can_be_selected_through_typed_extension_spec(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime_for_profile(
        store=store,
        tool_executions=store,
        provider=Provider(echo_request(), model_result(content="Done")),
        profile=AgentProfile(
            name="worker",
            relative_path="worker.agent.md",
            system_prompt="Work",
            extensions=(
                ExtensionSpec(id="builtin_tools", version="1", config={"enabled": ["echo"]}),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="echo")
    await runtime.run(**KEY)
    session = await runtime.restore(**KEY)
    assert session.next_call() is None
    assert isinstance(session.last_event, ModelCallFinishedEvent)
    assert session.last_event.outcome == "succeeded"


async def test_resource_tool_from_declarative_extension_persists_missing_resource_failure(
    tmp_path: Path,
) -> None:
    resource = ResourceDocument(
        name="writer",
        relative_path="writer/SKILL.md",
        content="Write.",
        resources={"template.txt": "Template"},
    )
    extension = default_extension_registry().resolve(
        ExtensionSpec(
            id="builtin_tools",
            version="1",
            config={"skills": [resource.model_dump(mode="json")]},
        )
    )
    assert [tool.definition.name for tool in extension.tools] == [
        "load_skill",
        "load_skill_resource",
    ]
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(
            echo_request("load_skill_resource", {"name": "writer", "path": "missing"}),
            model_result(content="Not found"),
        ),
        extensions=(extension,),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Load")
    await runtime.run(**KEY)
    event = next(
        item.event
        for item in await runtime.history(**KEY)
        if isinstance(item.event, ToolCallFinishedEvent)
    )
    assert event.outcome == "failed"
    assert event.result == "skill resource not found: writer/missing"


async def test_no_tools_are_enabled_implicitly(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(store=store, tool_executions=store, provider=Provider())
    await runtime.initialize()
    record = await runtime.create_session(**KEY)
    assert [tool.model_dump(mode="json") for tool in record.binding.tools] == []
    assert record.binding.extensions == ()
    with pytest.raises(ValueError, match="at least one"):
        builtin_tools_extension()


@pytest.mark.parametrize("separate_extensions", [False, True])
def test_duplicate_contributed_tool_names_fail_before_execution(
    tmp_path: Path, separate_extensions: bool
) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    tool = BoundTool.from_tool(
        FunctionTool(
            name="same", description="", arguments_type=EmptyArguments, function=lambda _: None
        )
    )
    extensions = (
        (
            Extension(id="one", version="1", tools=(tool,)),
            Extension(id="two", version="1", tools=(tool,)),
        )
        if separate_extensions
        else (Extension(id="one", version="1", tools=(tool, tool)),)
    )
    with pytest.raises(ValueError, match="tool already registered"):
        create_runtime(
            store=store, tool_executions=store, provider=Provider(), extensions=extensions
        )


async def test_tool_extension_identity_and_version_are_bound(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    tool = BoundTool.from_tool(
        FunctionTool(
            name="same", description="", arguments_type=EmptyArguments, function=lambda _: None
        )
    )

    def assemble(id, version):
        return create_runtime(
            store=store,
            tool_executions=store,
            provider=Provider(),
            extensions=(Extension(id=id, version=version, tools=(tool,)),),
        )

    runtime = assemble("original", "1")
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Work")
    for changed in (assemble("changed", "1"), assemble("original", "2")):
        with pytest.raises(ValueError, match="execution binding"):
            await changed.restore(**KEY)
        history = await runtime.history(**KEY)
        await changed.run_ready()
        assert await runtime.history(**KEY) == history


async def test_tool_factory_configuration_is_bound_even_with_same_definition(
    tmp_path: Path,
) -> None:
    class Config(BaseModel):
        model_config = ConfigDict(extra="forbid")
        value: str

    registry = default_extension_registry()
    registry.register(
        "configured_tool",
        "1",
        Config,
        lambda config: Extension(
            id="configured_tool",
            version="1",
            tools=(
                BoundTool.from_tool(
                    FunctionTool(
                        name="configured",
                        description="",
                        arguments_type=EmptyArguments,
                        function=lambda _: config.value,
                    )
                ),
            ),
        ),
    )
    store = SqliteRuntimeStore(tmp_path / "runtime.db")

    def assemble(value):
        return create_runtime_for_profile(
            store=store,
            tool_executions=store,
            provider=Provider(),
            extension_registry=registry,
            profile=AgentProfile(
                name="worker",
                relative_path="worker.agent.md",
                system_prompt="Work",
                extensions=(
                    ExtensionSpec(
                        id="configured_tool",
                        version="1",
                        config={"value": value},
                    ),
                ),
            ),
        )

    original = assemble("one")
    await original.initialize()
    await original.submit_message(**KEY, content="Work")
    with pytest.raises(ValueError, match="execution binding"):
        await assemble("two").restore(**KEY)


async def test_execution_accepts_core_catalog_without_concrete_registry(tmp_path: Path) -> None:
    tool = BoundTool.from_tool(
        FunctionTool(
            name="echo", description="", arguments_type=EchoArguments, function=lambda _: "custom"
        )
    )

    class Catalog:
        def definitions(self) -> tuple[ToolDefinition, ...]:
            return (tool.definition,)

        def get(self, name: str) -> BoundTool:
            if name != "echo":
                raise ToolNotFoundError(name)
            return tool

    catalog: ToolCatalog = Catalog()
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = AgentRuntime(
        store=store,
        operation_handler=build_operation_handler(
            provider=Provider(echo_request(), model_result(content="Done")),
            tools=catalog,
            tool_executions=store,
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Echo")
    await runtime.run(**KEY)
    assert any(
        isinstance(item.event, ToolCallFinishedEvent) and item.event.result == "custom"
        for item in await runtime.history(**KEY)
    )
