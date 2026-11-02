from collections.abc import Sequence
from pathlib import Path

import pytest
from execution_helpers import model_result
from pydantic import ValidationError

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import (
    create_runtime,
    create_runtime_for_profile,
)
from dura_agent.core.execution import ModelRequest
from dura_agent.core.profile import AgentProfile, ExtensionSpec
from dura_agent.core.session.events import ModelCallFinishedEvent, ToolCallFinishedEvent
from dura_agent.core.tools.contracts import ToolCall
from dura_agent.extensions.builtin import default_extension_registry
from dura_agent.extensions.contracts import CallContributions, Extension
from dura_agent.runtime.contracts import CallContext, ModelProvider, RunContext
from dura_agent.runtime.pipeline import PipelineHandler


class StubProvider(ModelProvider):
    def __init__(self, responses: Sequence[ModelCallFinishedEvent]) -> None:
        self._responses = list(responses)
        self.requests: list[ModelRequest] = []

    async def complete(self, context: CallContext) -> ModelCallFinishedEvent:
        request = context.model_request
        assert request is not None
        self.requests.append(request)
        if not self._responses:
            raise AssertionError("unexpected model request")
        return self._responses.pop(0).model_copy(
            update={
                "session_id": context.session_id,
                "operation_id": context.operation.operation_id,
            }
        )


async def test_create_runtime_wires_run_pipeline(tmp_path: Path) -> None:
    trace: list[str] = []
    store = SqliteRuntimeStore(tmp_path / "runtime.db")

    async def instrument(context: RunContext, call_next):
        trace.append(context.run_id)
        return await call_next(context)

    runtime = create_runtime(
        store=store,
        provider=StubProvider([model_result(content="done")]),
        tool_executions=store,
        extensions=(Extension(id="run-log", version="1", run=(instrument,)),),
    )
    await runtime.initialize()
    await runtime.submit_message(
        session_id="session-1",
        content="hello",
    )

    assert await runtime.run(session_id="session-1") is None
    assert len(trace) == 1 and trace[0]
    assert (await runtime.restore(session_id="session-1")).next_call() is None


async def test_profile_metadata_is_separate_from_execution_binding(tmp_path: Path) -> None:
    profile = AgentProfile(
        name="assistant",
        relative_path="agents/assistant.agent.md",
        system_prompt="Do work.",
        metadata={"team": "core"},
        max_operations_per_run=7,
    )

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime_for_profile(
        store=store,
        tool_executions=store,
        provider=StubProvider([]),
        profile=profile,
    )
    await runtime.initialize()
    record = await runtime.create_session(session_id="session", metadata={"team": "platform"})
    assert record.metadata == {"team": "platform"}
    assert record.binding.profile_name == "assistant"
    assert record.binding.config == record.config


async def test_create_runtime_for_profile_applies_max_operations_per_run(
    tmp_path: Path,
) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    profile = AgentProfile(
        name="assistant",
        relative_path="agents/assistant.agent.md",
        system_prompt="Do work.",
        metadata={},
        max_operations_per_run=1,
    )
    provider = StubProvider(
        [
            model_result(
                content="first reasoning",
                tool_calls=(
                    ToolCall(tool_call_id="next", name="echo", arguments={"text": "next"}),
                ),
            )
        ]
    )
    runtime = create_runtime_for_profile(
        store=store,
        provider=provider,
        tool_executions=store,
        profile=profile,
        default_max_operations_per_run=10,
    )
    await runtime.initialize()
    await runtime.submit_message(
        session_id="session-1",
        content="hello",
    )

    await runtime.run(session_id="session-1")
    session = await runtime.restore(session_id="session-1")
    assert session.max_operations_per_run == 1
    assert len(session.calls) == 1
    operation = session.next_call()
    assert operation is not None and operation.operation_id == "next"
    assert len(provider.requests) == 1
    assert provider.requests[0].system_prompt == "Do work."


async def test_profile_runtime_rejects_changed_profile_policy(
    tmp_path: Path,
) -> None:
    database = tmp_path / "runtime.db"
    first_store = SqliteRuntimeStore(database)
    first_runtime = create_runtime_for_profile(
        store=first_store,
        provider=StubProvider([]),
        tool_executions=first_store,
        profile=AgentProfile(
            name="assistant",
            relative_path="agents/assistant.agent.md",
            system_prompt="Work.",
            metadata={},
        ),
    )
    await first_runtime.initialize()
    await first_runtime.submit_message(
        session_id="session-1",
        content="hello",
    )

    second_store = SqliteRuntimeStore(database)
    second_runtime = create_runtime_for_profile(
        store=second_store,
        provider=StubProvider([]),
        tool_executions=second_store,
        profile=AgentProfile(
            name="assistant",
            relative_path="agents/assistant.agent.md",
            system_prompt="Work.",
            metadata={},
            extensions=(
                ExtensionSpec(
                    id="hitl", version="1", config={"approval": {"denied_tools": ["shell"]}}
                ),
            ),
        ),
    )
    await second_runtime.initialize()

    with pytest.raises(ValueError, match="execution binding"):
        await second_runtime.restore(
            session_id="session-1",
        )


async def test_user_metadata_cannot_change_execution_binding(tmp_path: Path) -> None:
    profile = AgentProfile(
        name="assistant",
        relative_path="agents/assistant.agent.md",
        system_prompt="Work.",
        metadata={},
    )

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime_for_profile(
        store=store,
        tool_executions=store,
        provider=StubProvider([]),
        profile=profile,
    )
    await runtime.initialize()
    record = await runtime.create_session(
        session_id="session", metadata={"agent.profile_name": "other"}
    )
    assert record.binding.profile_name == "assistant"
    assert record.metadata["agent.profile_name"] == "other"


async def test_create_runtime_for_profile_executes_builtin_echo_tool(
    tmp_path: Path,
) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    profile = AgentProfile(
        name="assistant",
        relative_path="agents/assistant.agent.md",
        system_prompt="Do work.",
        metadata={},
        builtin_tools=("echo",),
        max_operations_per_run=6,
    )
    runtime = create_runtime_for_profile(
        store=store,
        provider=StubProvider(
            [
                model_result(
                    content="",
                    tool_calls=(
                        ToolCall(
                            tool_call_id="tool-1",
                            name="echo",
                            arguments={"text": "pong"},
                        ),
                    ),
                ),
                model_result(content="done"),
            ]
        ),
        tool_executions=store,
        profile=profile,
    )
    await runtime.initialize()
    await runtime.submit_message(
        session_id="session-1",
        content="ping",
    )

    await runtime.run(session_id="session-1")
    history = await runtime.history(session_id="session-1")
    tool_event = next(
        item.event for item in history if isinstance(item.event, ToolCallFinishedEvent)
    )

    assert (
        sum(
            isinstance(item.event, (ModelCallFinishedEvent, ToolCallFinishedEvent))
            for item in history
        )
        == 3
    )
    assert tool_event.outcome == "succeeded"
    assert tool_event.result == "pong"


async def test_create_runtime_for_profile_denies_configured_tool(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    profile = AgentProfile(
        name="assistant",
        relative_path="agents/assistant.agent.md",
        system_prompt="Do work.",
        metadata={},
        builtin_tools=("echo",),
        extensions=(
            ExtensionSpec(id="hitl", version="1", config={"approval": {"denied_tools": ["echo"]}}),
        ),
        max_operations_per_run=6,
    )
    runtime = create_runtime_for_profile(
        store=store,
        provider=StubProvider(
            [
                model_result(
                    content="",
                    tool_calls=(
                        ToolCall(
                            tool_call_id="tool-1",
                            name="echo",
                            arguments={"text": "pong"},
                        ),
                    ),
                ),
                model_result(content="done"),
            ]
        ),
        tool_executions=store,
        profile=profile,
    )
    await runtime.initialize()
    await runtime.submit_message(
        session_id="session-1",
        content="ping",
    )

    await runtime.run(session_id="session-1")
    history = await runtime.history(session_id="session-1")
    tool_event = next(
        item.event for item in history if isinstance(item.event, ToolCallFinishedEvent)
    )

    assert tool_event.outcome == "failed"
    assert tool_event.result == "tool is denied: echo"


async def test_profile_policy_wraps_caller_tool_extensions(
    tmp_path: Path,
) -> None:
    trace: list[str] = []
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    profile = AgentProfile(
        name="assistant",
        relative_path="agents/assistant.agent.md",
        system_prompt="Do work.",
        metadata={},
        builtin_tools=("echo",),
        extensions=(
            ExtensionSpec(id="hitl", version="1", config={"approval": {"denied_tools": ["echo"]}}),
        ),
        max_operations_per_run=6,
    )

    async def instrument(context: CallContext, call_next):
        trace.append(f"started:{context.operation.name}")
        result = await call_next(context)
        trace.append(f"completed:{result.outcome}")
        return result

    async def caller_wrapper(
        context: CallContext,
        call_next: PipelineHandler[CallContext, ToolCallFinishedEvent],
    ) -> ToolCallFinishedEvent:
        trace.append("caller_wrapper")
        return await call_next(context)

    runtime = create_runtime_for_profile(
        store=store,
        provider=StubProvider(
            [
                model_result(
                    content="",
                    tool_calls=(
                        ToolCall(
                            tool_call_id="tool-1",
                            name="echo",
                            arguments={"text": "pong"},
                        ),
                    ),
                ),
                model_result(content="done"),
            ]
        ),
        tool_executions=store,
        profile=profile,
        extensions=(
            Extension(
                id="caller",
                version="1",
                tool_call=CallContributions(
                    wrappers=(instrument, caller_wrapper),
                ),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(
        session_id="session-1",
        content="ping",
    )

    await runtime.run(session_id="session-1")

    assert trace == []
    assert any(
        isinstance(item.event, ToolCallFinishedEvent)
        and item.event.outcome == "failed"
        and item.event.request_id is None
        for item in await runtime.history(session_id="session-1")
    )


async def test_create_runtime_for_profile_enforces_tool_call_budget(
    tmp_path: Path,
) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    profile = AgentProfile(
        name="assistant",
        relative_path="agents/assistant.agent.md",
        system_prompt="Do work.",
        metadata={},
        builtin_tools=("echo",),
        extensions=(ExtensionSpec(id="tool_call_budget", version="1", config={"limit": 0}),),
        max_operations_per_run=6,
    )
    runtime = create_runtime_for_profile(
        store=store,
        provider=StubProvider(
            [
                model_result(
                    content="",
                    tool_calls=(
                        ToolCall(
                            tool_call_id="tool-1",
                            name="echo",
                            arguments={"text": "pong"},
                        ),
                    ),
                ),
                model_result(content="done"),
            ]
        ),
        tool_executions=store,
        profile=profile,
    )
    await runtime.initialize()
    await runtime.submit_message(
        session_id="session-1",
        content="ping",
    )

    await runtime.run(session_id="session-1")
    history = await runtime.history(session_id="session-1")
    tool_event = next(
        item.event for item in history if isinstance(item.event, ToolCallFinishedEvent)
    )

    assert tool_event.outcome == "failed"
    assert tool_event.result == "tool call budget exceeded: limit=0, used=0"


async def test_tool_call_budget_resets_for_each_run(tmp_path: Path) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    profile = AgentProfile(
        name="assistant",
        relative_path="agents/assistant.agent.md",
        system_prompt="Do work.",
        metadata={},
        builtin_tools=("echo",),
        extensions=(ExtensionSpec(id="tool_call_budget", version="1", config={"limit": 1}),),
        max_operations_per_run=6,
    )
    runtime = create_runtime_for_profile(
        store=store,
        provider=StubProvider(
            [
                model_result(
                    content="",
                    tool_calls=(
                        ToolCall(
                            tool_call_id="tool-1",
                            name="echo",
                            arguments={"text": "one"},
                        ),
                    ),
                ),
                model_result(content="first done"),
                model_result(
                    content="",
                    tool_calls=(
                        ToolCall(
                            tool_call_id="tool-2",
                            name="echo",
                            arguments={"text": "two"},
                        ),
                    ),
                ),
                model_result(content="second done"),
            ]
        ),
        tool_executions=store,
        profile=profile,
    )
    await runtime.initialize()

    await runtime.submit_message(
        session_id="session-1",
        content="first",
    )
    await runtime.run(session_id="session-1")
    await runtime.submit_message(
        session_id="session-1",
        content="second",
    )
    await runtime.run(session_id="session-1")

    history = await runtime.history(session_id="session-1")
    tool_events = tuple(
        item.event for item in history if isinstance(item.event, ToolCallFinishedEvent)
    )
    assert [event.outcome for event in tool_events] == [
        "succeeded",
        "succeeded",
    ]


def test_extension_config_rejects_invalid_tool_call_budget() -> None:
    with pytest.raises(ValidationError):
        default_extension_registry().resolve(
            ExtensionSpec(id="tool_call_budget", version="1", config={"limit": -1})
        )


def test_create_runtime_for_profile_rejects_unknown_builtin(
    tmp_path: Path,
) -> None:
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    profile = AgentProfile(
        name="assistant",
        relative_path="agents/assistant.agent.md",
        system_prompt="Do work.",
        metadata={},
        builtin_tools=("missing",),
    )

    with pytest.raises(ValueError, match="unknown built-in tools: missing"):
        create_runtime_for_profile(
            store=store,
            provider=StubProvider([model_result(content="done")]),
            tool_executions=store,
            profile=profile,
        )
