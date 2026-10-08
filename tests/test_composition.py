from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import (
    create_runtime,
    create_runtime_for_profile,
    session_metadata_from_profile,
)
from dura_agent.core.events import InterceptionRejectedEvent, ToolCall, ToolCallFinishedEvent
from dura_agent.core.hooks.call import CallContext
from dura_agent.core.hooks.run import RunContext, RunExtensionPoint, RunObserver
from dura_agent.core.hooks.tool_call import (
    ToolCallExtensionPoint,
    ToolCallHandler,
    ToolCallObserver,
)
from dura_agent.core.messages import ModelMessage, SystemModelMessage
from dura_agent.core.pipeline import LifecycleObserver
from dura_agent.core.ports.model import ModelProvider, ModelResponse
from dura_agent.core.tools import ToolDefinition
from dura_agent.extensions.builtin import default_extension_registry
from dura_agent.extensions.contracts import Extension
from dura_agent.extensions.spec import ExtensionSpec
from dura_agent.profiles import AgentProfile


class StubProvider(ModelProvider):
    def __init__(self, responses: Sequence[ModelResponse]) -> None:
        self._responses = list(responses)
        self.requests: list[list[ModelMessage]] = []

    async def complete(
        self,
        messages: Sequence[ModelMessage],
        tools: Sequence[ToolDefinition],
    ) -> ModelResponse:
        del tools
        self.requests.append(list(messages))
        if not self._responses:
            raise AssertionError("unexpected model request")
        return self._responses.pop(0)


async def test_create_runtime_wires_run_pipeline(tmp_path: Path) -> None:
    trace: list[str] = []
    store = SqliteRuntimeStore(tmp_path / "runtime.db")

    async def started(context: RunContext) -> None:
        trace.append(context.run_id)

    observer: RunObserver = LifecycleObserver(started=started)

    runtime = create_runtime(
        repository=store,
        provider=StubProvider([ModelResponse(content="done")]),
        tool_executions=store,
        extensions=(
            Extension(id="run-log", version="1", run=RunExtensionPoint(observers=(observer,))),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(
        session_id="session-1",
        agent_id="agent-1",
        content="hello",
    )

    outcome = await runtime.run(session_id="session-1", agent_id="agent-1")

    assert trace == [outcome.run_id]


def test_session_metadata_from_profile_merges_overrides() -> None:
    profile = AgentProfile(
        name="assistant",
        relative_path="agents/assistant.agent.md",
        system_prompt="Do work.",
        metadata={"team": "core"},
        max_operations_per_run=7,
    )

    metadata = session_metadata_from_profile(
        profile,
        overrides={"team": "platform"},
    )

    assert set(metadata) == {
        "agent.profile_name",
        "agent.profile_fingerprint",
        "team",
    }
    assert metadata["agent.profile_name"] == "assistant"
    assert metadata["team"] == "platform"
    fingerprint = metadata["agent.profile_fingerprint"]
    assert isinstance(fingerprint, str)
    assert len(fingerprint) == 64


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
    provider = StubProvider([ModelResponse(content="first reasoning")])
    runtime = create_runtime_for_profile(
        repository=store,
        provider=provider,
        tool_executions=store,
        profile=profile,
        default_max_operations_per_run=10,
    )
    await runtime.initialize()
    await runtime.submit_message(
        session_id="session-1",
        agent_id="agent-1",
        content="hello",
    )

    outcome = await runtime.run(session_id="session-1", agent_id="agent-1")

    assert outcome.operations_completed == 1
    assert isinstance(provider.requests[0][0], SystemModelMessage)
    assert provider.requests[0][0].content == "Do work."


async def test_profile_runtime_rejects_changed_profile_policy(
    tmp_path: Path,
) -> None:
    database = tmp_path / "runtime.db"
    first_store = SqliteRuntimeStore(database)
    first_runtime = create_runtime_for_profile(
        repository=first_store,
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
        agent_id="agent-1",
        content="hello",
    )

    second_store = SqliteRuntimeStore(database)
    second_runtime = create_runtime_for_profile(
        repository=second_store,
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

    with pytest.raises(ValueError, match="different profile configuration"):
        await second_runtime.restore(
            session_id="session-1",
            agent_id="agent-1",
        )


def test_profile_binding_metadata_cannot_be_overridden() -> None:
    profile = AgentProfile(
        name="assistant",
        relative_path="agents/assistant.agent.md",
        system_prompt="Work.",
        metadata={},
    )

    with pytest.raises(ValueError, match="cannot be overridden"):
        session_metadata_from_profile(
            profile,
            overrides={"agent.profile_name": "other"},
        )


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
        repository=store,
        provider=StubProvider(
            [
                ModelResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            tool_call_id="tool-1",
                            name="echo",
                            arguments={"text": "pong"},
                        ),
                    ),
                ),
                ModelResponse(content="done"),
            ]
        ),
        tool_executions=store,
        profile=profile,
    )
    await runtime.initialize()
    await runtime.submit_message(
        session_id="session-1",
        agent_id="agent-1",
        content="ping",
    )

    outcome = await runtime.run(session_id="session-1", agent_id="agent-1")
    history = await runtime.history(session_id="session-1", agent_id="agent-1")
    tool_event = next(
        item.event for item in history if isinstance(item.event, ToolCallFinishedEvent)
    )

    assert outcome.operations_completed == 3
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
        repository=store,
        provider=StubProvider(
            [
                ModelResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            tool_call_id="tool-1",
                            name="echo",
                            arguments={"text": "pong"},
                        ),
                    ),
                ),
                ModelResponse(content="done"),
            ]
        ),
        tool_executions=store,
        profile=profile,
    )
    await runtime.initialize()
    await runtime.submit_message(
        session_id="session-1",
        agent_id="agent-1",
        content="ping",
    )

    await runtime.run(session_id="session-1", agent_id="agent-1")
    history = await runtime.history(session_id="session-1", agent_id="agent-1")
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

    async def started(context: CallContext) -> None:
        trace.append(f"started:{context.operation.name}")

    async def completed(
        context: CallContext,
        result: ToolCallFinishedEvent,
    ) -> None:
        del context
        trace.append(f"completed:{result.outcome}")

    async def caller_wrapper(
        context: CallContext,
        call_next: ToolCallHandler,
    ) -> ToolCallFinishedEvent:
        trace.append("caller_wrapper")
        return await call_next(context)

    observer: ToolCallObserver = LifecycleObserver(
        started=started,
        completed=completed,
    )
    runtime = create_runtime_for_profile(
        repository=store,
        provider=StubProvider(
            [
                ModelResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            tool_call_id="tool-1",
                            name="echo",
                            arguments={"text": "pong"},
                        ),
                    ),
                ),
                ModelResponse(content="done"),
            ]
        ),
        tool_executions=store,
        profile=profile,
        extensions=(
            Extension(
                id="caller",
                version="1",
                tool_call=ToolCallExtensionPoint(
                    observers=(observer,),
                    control_wrappers=(caller_wrapper,),
                ),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(
        session_id="session-1",
        agent_id="agent-1",
        content="ping",
    )

    await runtime.run(session_id="session-1", agent_id="agent-1")

    assert trace == []
    assert any(
        isinstance(item.event, InterceptionRejectedEvent)
        for item in await runtime.history(session_id="session-1", agent_id="agent-1")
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
        repository=store,
        provider=StubProvider(
            [
                ModelResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            tool_call_id="tool-1",
                            name="echo",
                            arguments={"text": "pong"},
                        ),
                    ),
                ),
                ModelResponse(content="done"),
            ]
        ),
        tool_executions=store,
        profile=profile,
    )
    await runtime.initialize()
    await runtime.submit_message(
        session_id="session-1",
        agent_id="agent-1",
        content="ping",
    )

    await runtime.run(session_id="session-1", agent_id="agent-1")
    history = await runtime.history(session_id="session-1", agent_id="agent-1")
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
        repository=store,
        provider=StubProvider(
            [
                ModelResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            tool_call_id="tool-1",
                            name="echo",
                            arguments={"text": "one"},
                        ),
                    ),
                ),
                ModelResponse(content="first done"),
                ModelResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            tool_call_id="tool-2",
                            name="echo",
                            arguments={"text": "two"},
                        ),
                    ),
                ),
                ModelResponse(content="second done"),
            ]
        ),
        tool_executions=store,
        profile=profile,
    )
    await runtime.initialize()

    await runtime.submit_message(
        session_id="session-1",
        agent_id="agent-1",
        content="first",
    )
    await runtime.run(session_id="session-1", agent_id="agent-1")
    await runtime.submit_message(
        session_id="session-1",
        agent_id="agent-1",
        content="second",
    )
    await runtime.run(session_id="session-1", agent_id="agent-1")

    history = await runtime.history(session_id="session-1", agent_id="agent-1")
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
            repository=store,
            provider=StubProvider([ModelResponse(content="done")]),
            tool_executions=store,
            profile=profile,
        )
