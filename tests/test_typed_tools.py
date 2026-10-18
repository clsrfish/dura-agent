import copy
import subprocess
import sys
from datetime import date
from enum import StrEnum
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator
from test_event_runtime import KEY, Provider

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.events import OperationRequestedEvent, ToolCallFinishedEvent
from dura_agent.core.model import ModelResponse
from dura_agent.core.session.models import RunState
from dura_agent.core.tools import (
    BoundTool,
    FunctionTool,
    Tool,
    ToolCall,
    ToolDefinition,
    ToolExecutionError,
    ToolRegistry,
)
from dura_agent.core.tools.contracts import ToolDispatch
from dura_agent.extensions import Extension


class Address(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    city: str


class Mode(StrEnum):
    QUICK = "quick"
    FULL = "full"


class Arguments(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    count: int = Field(gt=0)
    address: Address
    mode: Mode = Mode.QUICK
    labels: tuple[str, ...] = ()
    due: date | None = None
    limit: int = Field(default=10, alias="maxItems")


def payload() -> dict[str, JsonValue]:
    return {
        "count": 2,
        "address": {"city": "Shanghai"},
        "mode": "full",
        "labels": ["first", "second"],
        "due": "2026-10-15",
    }


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_typed_callbacks_share_generated_schema_and_json_validation(
    asynchronous: bool,
) -> None:
    received: list[Arguments] = []

    def execute(arguments: Arguments) -> JsonValue:
        received.append(arguments)
        return arguments.count

    async def execute_async(arguments: Arguments) -> JsonValue:
        return execute(arguments)

    typed: Tool[Arguments] = FunctionTool(
        name="typed",
        description="Typed input",
        arguments_type=Arguments,
        function=execute_async if asynchronous else execute,
    )
    bound = BoundTool.from_tool(typed)
    assert bound.definition.input_schema == Arguments.model_json_schema()
    raw = payload()
    original = copy.deepcopy(raw)
    assert await bound.invoke(raw) == 2
    assert raw == original
    assert received == [
        Arguments(
            count=2,
            address=Address(city="Shanghai"),
            mode=Mode.FULL,
            labels=("first", "second"),
            due=date(2026, 10, 15),
        )
    ]
    assert received[0].limit == 10
    assert await typed.invoke(received[0]) == 2


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        {"count": "2", "address": {"city": "Shanghai"}},
        {"count": True, "address": {"city": "Shanghai"}},
        {"count": 0, "address": {"city": "Shanghai"}},
        {"count": 2, "address": {"city": 3}},
        {"count": 2, "address": {"city": "Shanghai", "unknown": True}},
        {"count": 2, "address": {"city": "Shanghai"}, "unknown": True},
        {"count": 2, "address": {"city": "Shanghai"}, "mode": "missing"},
    ],
)
async def test_invalid_arguments_never_enter_tool_body(invalid: dict[str, JsonValue]) -> None:
    calls: list[Arguments] = []
    tool = BoundTool.from_tool(
        FunctionTool(name="typed", description="", arguments_type=Arguments, function=calls.append)
    )
    with pytest.raises(ToolExecutionError, match="invalid typed arguments"):
        await tool.invoke(invalid)
    assert calls == []


async def test_validators_cannot_mutate_raw_event_arguments() -> None:
    class Normalized(BaseModel):
        value: dict[str, str]

        @model_validator(mode="before")
        @classmethod
        def normalize(cls, data: object) -> object:
            assert isinstance(data, dict)
            data["value"]["name"] = data["value"]["name"].strip()
            return data

    tool = BoundTool.from_tool(
        FunctionTool(
            name="normalize",
            description="",
            arguments_type=Normalized,
            function=lambda arguments: arguments.value["name"],
        )
    )
    raw: dict[str, JsonValue] = {"value": {"name": " original "}}
    assert await tool.invoke(raw) == "original"
    assert raw == {"value": {"name": " original "}}


async def test_tool_body_errors_are_not_misreported_as_bad_arguments() -> None:
    def execute(arguments: Arguments) -> JsonValue:
        raise RuntimeError("downstream failure")

    tool = BoundTool.from_tool(
        FunctionTool(name="typed", description="", arguments_type=Arguments, function=execute)
    )
    with pytest.raises(RuntimeError, match="downstream failure"):
        await tool.invoke(payload())


async def test_tool_dispatch_preparation_uses_the_same_typed_boundary() -> None:
    class Prompt(BaseModel):
        text: str

    class Ask:
        arguments_type = Prompt
        definition = ToolDefinition(
            name="ask",
            description="",
            input_schema=Prompt.model_json_schema(),
        )

        async def prepare(self, arguments: Prompt) -> ToolDispatch:
            return ToolDispatch(
                arguments={"prompt": arguments.text}, result_schema={"type": "string"}
            )

    tool = Ask()
    request = await BoundTool(
        definition=tool.definition,
        arguments_type=Prompt,
        prepare=tool.prepare,
    ).prepare({"text": "Choose"})
    assert isinstance(request, ToolDispatch)
    assert request.arguments == {"prompt": "Choose"}


def test_binding_rejects_schema_that_disagrees_with_parameter_model() -> None:
    tool = FunctionTool(
        name="typed", description="", arguments_type=Arguments, function=lambda arguments: None
    )
    tool.definition.input_schema["required"] = []
    with pytest.raises(ValueError, match="schema does not match"):
        BoundTool.from_tool(tool)


async def test_binding_rejects_replacing_argument_class_even_with_same_schema() -> None:
    class Replacement(Arguments):
        model_config = ConfigDict(title="Arguments")

    assert Replacement.model_json_schema() == Arguments.model_json_schema()
    tool = FunctionTool(
        name="typed", description="", arguments_type=Arguments, function=lambda arguments: None
    )
    bound = BoundTool.from_tool(tool)
    tool._arguments_type = Replacement
    with pytest.raises(ToolExecutionError, match="definition changed after binding"):
        await bound.invoke(payload())


def test_registry_requires_the_json_binding_not_an_unbound_typed_tool() -> None:
    tool = FunctionTool(
        name="typed", description="", arguments_type=Arguments, function=lambda arguments: None
    )
    with pytest.raises(TypeError, match="BoundTool"):
        ToolRegistry().register(tool)  # type: ignore[arg-type]


async def test_typed_tool_failure_and_success_are_durable_json_facts(tmp_path: Path) -> None:
    calls: list[Arguments] = []

    def execute(arguments: Arguments) -> JsonValue:
        calls.append(arguments)
        return {"city": arguments.address.city, "count": arguments.count}

    tool = BoundTool.from_tool(
        FunctionTool(name="typed", description="", arguments_type=Arguments, function=execute)
    )
    store = SqliteRuntimeStore(tmp_path / "typed.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(
            ModelResponse(
                content="",
                tool_calls=(
                    ToolCall(tool_call_id="invalid", name="typed", arguments={"count": "2"}),
                    ToolCall(tool_call_id="valid", name="typed", arguments=payload()),
                ),
            ),
            ModelResponse(content="Done"),
        ),
        extensions=(Extension(id="tools", version="1", tools=(tool,)),),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Go")
    assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    assert len(calls) == 1 and isinstance(calls[0], Arguments)
    history = await runtime.history(**KEY)
    results = [item.event for item in history if isinstance(item.event, ToolCallFinishedEvent)]
    assert [item.outcome for item in results] == ["failed", "succeeded"]
    assert "invalid typed arguments" in str(results[0].result)
    assert results[1].result == {"city": "Shanghai", "count": 2}
    operation = next(
        item.event.operation
        for item in history
        if isinstance(item.event, OperationRequestedEvent)
        and item.event.operation.operation_id == "valid"
    )
    assert operation.arguments == payload()
    restored = create_runtime(
        store=store,
        tool_executions=store,
        provider=Provider(),
        extensions=(Extension(id="tools", version="1", tools=(tool,)),),
    )
    assert (await restored.run(**KEY)).state == RunState.IDLE
    assert len(calls) == 1


def test_static_types_preserve_argument_model_through_protocol_and_binding(tmp_path: Path) -> None:
    source = """
from pydantic import BaseModel, JsonValue
from dura_agent.core.tools import Tool, BoundTool, FunctionTool, ToolRegistry
from dura_agent.extensions import Extension

class Text(BaseModel):
    text: str

class Count(BaseModel):
    count: int

def echo(arguments: Text) -> JsonValue:
    return arguments.text

def count(arguments: Count) -> JsonValue:
    return arguments.count

typed: Tool[Text] = FunctionTool(
    name="echo", description="", arguments_type=Text, function=echo,
)
other: Tool[Count] = FunctionTool(
    name="count", description="", arguments_type=Count, function=count,
)
tools = (BoundTool.from_tool(typed), BoundTool.from_tool(other))
registry = ToolRegistry(tools)
extension = Extension(id="tools", version="1", tools=tools)

async def invoke() -> None:
    await typed.invoke(Text(text="hello"))
    await registry.get("echo").invoke({"text": "hello"})
"""
    path = tmp_path / "tool_typing.py"
    path.write_text(source)

    def check() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "mypy", "--strict", "--follow-imports=silent", str(path)],
            check=False,
            capture_output=True,
            text=True,
        )

    valid = check()
    assert valid.returncode == 0, valid.stdout + valid.stderr
    path.write_text(
        source
        + """
wrong: Tool[Count] = typed
invalid = FunctionTool(name="bad", description="", arguments_type=Text, function=count)

async def invalid_calls() -> None:
    await typed.invoke({"text": "hello"})
    await typed.invoke(Count(count=1))
"""
    )
    invalid = check()
    assert invalid.returncode == 1, invalid.stdout + invalid.stderr
    assert invalid.stdout.count(": error:") == 4, invalid.stdout
