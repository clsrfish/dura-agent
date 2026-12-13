"""Contract and recovery tests for the builtin context compaction extension."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from duraagent.harness.domain import (
    ContextCompactedEvent,
    ModelCallRequestEvent,
    ModelResponseMetadata,
    ModelSettings,
    ModelToolCall,
    ResumeRequestedEvent,
    SessionChoices,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.extensions.api import (
    BoundTool,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
    Json,
    ToolDefinition,
)
from duraagent.harness.extensions.builtin.compaction import (
    CompactionConfig,
    compaction,
    register,
)
from duraagent.harness.runtime import ModelResponse, SessionBindingError, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from tests._support.spec import spec

pytestmark = pytest.mark.contract


@dataclass(frozen=True)
class EchoArguments:
    text: str


class ScriptedProvider(MockModelProvider):
    """Provider that distinguishes compaction summarization calls from conversation calls."""

    def __init__(self, *, conversation_responses, summary_responses):
        super().__init__([])
        self._conversation_responses = list(conversation_responses)
        self._summary_responses = list(summary_responses)
        self.conversation_inputs = []
        self.summary_inputs = []

    async def complete(self, model_context, *, session_id, call_id):
        self.requests.append(model_context)
        if model_context.prompt is not None:
            self.summary_inputs.append(model_context)
            if not self._summary_responses:
                raise AssertionError("Unexpected compaction summary call")
            next_item = self._summary_responses.pop(0)
            if isinstance(next_item, Exception):
                raise next_item
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content=next_item.content,
                outcome=next_item.outcome,
                error=next_item.error,
                tool_calls=next_item.tool_calls,
                stop_reason=next_item.stop_reason,
                metadata=next_item.metadata,
            )

        self.conversation_inputs.append(model_context)
        if not self._conversation_responses:
            raise AssertionError("Unexpected conversation model call")
        next_item = self._conversation_responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            content=next_item.content,
            outcome=next_item.outcome,
            error=next_item.error,
            tool_calls=next_item.tool_calls,
            stop_reason=next_item.stop_reason,
            metadata=next_item.metadata,
        )


def _model_with_window(window: int) -> ModelSettings:
    return ModelSettings(name=MOCK_MODEL.name, context_window_tokens=window)


@spec(
    given="conversation history approaching context_window_tokens",
    when="compaction runs",
    then="record a durable compaction fact, preserve full history, and project across restarts",
)
async def test_compaction_records_durable_fact_preserves_history_and_projects_across_restart(
    make_runtime,
):
    config = CompactionConfig(trigger_ratio=0.8, keep_recent_events=2, chars_per_token=4)
    ext = compaction(config)
    provider = ScriptedProvider(
        conversation_responses=[
            ModelResponse(
                session_id="t",
                call_id="t",
                content="Answer one",
                metadata=ModelResponseMetadata(input_tokens=40, output_tokens=10),
            ),
            ModelResponse(
                session_id="t",
                call_id="t",
                content="Answer two",
                metadata=ModelResponseMetadata(input_tokens=85, output_tokens=10),
            ),
            ModelResponse(
                session_id="t",
                call_id="t",
                content="Answer three after compaction",
                metadata=ModelResponseMetadata(input_tokens=30, output_tokens=10),
            ),
        ],
        summary_responses=[
            ModelResponse(
                session_id="t",
                call_id="t",
                content="Compacted summary of turn one",
            ),
        ],
    )
    runtime, _ = await make_runtime(
        provider,
        extensions=(ext,),
        config=SessionChoices(
            system_prompt="System instructions",
            model=_model_with_window(100),
        ),
    )

    await runtime.submit_message(session_id="s", content="Turn one message")
    await runtime.run(session_id="s")
    assert len(provider.summary_inputs) == 0

    await runtime.submit_message(session_id="s", content="Turn two message")
    await runtime.run(session_id="s")
    assert len(provider.summary_inputs) == 0

    # Turn 3: previous turn reported 85 + 10 = 95 tokens >= 80 threshold -> triggers compaction.
    await runtime.submit_message(session_id="s", content="Turn three message")
    await runtime.run(session_id="s")

    assert len(provider.summary_inputs) == 1
    assert provider.summary_inputs[0].tools == ()
    assert "Turn one message" in provider.summary_inputs[0].prompt
    assert "Answer one" in provider.summary_inputs[0].prompt

    compacted_input = provider.conversation_inputs[-1]
    assert "System instructions" in compacted_input.system_prompt
    assert "Compacted summary of turn one" in compacted_input.system_prompt
    projected_texts = [
        event.content for event in compacted_input.events if isinstance(event, UserInputEvent)
    ]
    assert "Turn one message" not in projected_texts
    assert "Turn three message" in projected_texts

    # Full raw Session.history is preserved alongside the durable ContextCompactedEvent.
    session = await runtime.restore(session_id="s")
    raw_user_messages = [
        event.content for event in session.history if isinstance(event, UserInputEvent)
    ]
    assert raw_user_messages == ["Turn one message", "Turn two message", "Turn three message"]
    compaction_events = [
        event for event in session.history if isinstance(event, ContextCompactedEvent)
    ]
    assert len(compaction_events) == 1
    assert compaction_events[0].summary == "Compacted summary of turn one"

    # Restart with a fresh runtime: next turn projects deterministically without re-summarizing.
    provider_after_restart = ScriptedProvider(
        conversation_responses=[
            ModelResponse(
                session_id="t",
                call_id="t",
                content="Answer four after restart",
                metadata=ModelResponseMetadata(input_tokens=40, output_tokens=10),
            ),
        ],
        summary_responses=[],
    )
    restarted, _ = await make_runtime(
        provider_after_restart,
        extensions=(compaction(config),),
        config=SessionChoices(
            system_prompt="System instructions",
            model=_model_with_window(100),
        ),
    )
    await restarted.submit_message(session_id="s", content="Turn four message")
    await restarted.run(session_id="s")

    assert len(provider_after_restart.summary_inputs) == 0
    restarted_input = provider_after_restart.conversation_inputs[0]
    assert "Compacted summary of turn one" in restarted_input.system_prompt
    restarted_users = [
        event.content for event in restarted_input.events if isinstance(event, UserInputEvent)
    ]
    assert "Turn one message" not in restarted_users
    assert "Turn four message" in restarted_users


@spec(
    given="history containing ModelResultEvent tool calls and ToolResultEvents",
    when="compaction selects a boundary",
    then="never split a tool call from its tool results",
)
async def test_compaction_preserves_tool_call_and_result_boundaries(make_runtime):

    async def echo(arguments: EchoArguments, context) -> Json:
        return {"echoed": arguments.text + "R" * 100}

    tool_ext = Extension(
        id="tools",
        version="1",
        tools=(
            BoundTool(
                definition=ToolDefinition(
                    name="echo",
                    input_schema={
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                        "required": ["text"],
                        "additionalProperties": False,
                    },
                ),
                arguments_type=EchoArguments,
                handler=echo,
            ),
        ),
    )
    # Use character-estimation fallback (no usage metadata): below threshold before tool call,
    # crosses threshold right after the tool result so the tail is the tool-call group.
    ext = compaction(CompactionConfig(trigger_ratio=0.5, keep_recent_events=2, chars_per_token=4))
    provider = ScriptedProvider(
        conversation_responses=[
            ModelResponse(session_id="t", call_id="t", content="A" * 80),
            ModelResponse(
                session_id="t",
                call_id="t",
                content="",
                tool_calls=(
                    ModelToolCall(tool_call_id="tc-1", name="echo", arguments={"text": "hello"}),
                ),
            ),
            ModelResponse(session_id="t", call_id="t", content="Tool finished"),
        ],
        summary_responses=[
            ModelResponse(session_id="t", call_id="t", content="Summary before tool call"),
        ],
    )
    runtime, _ = await make_runtime(
        provider,
        extensions=(tool_ext, ext),
        config=SessionChoices(model=_model_with_window(80)),
    )

    await runtime.submit_message(session_id="s", content="Initial prompt")
    await runtime.run(session_id="s")
    await runtime.submit_message(session_id="s", content="Call echo tool")
    await runtime.run(session_id="s")

    assert len(provider.summary_inputs) == 1
    assert provider.summary_inputs[0].tools == ()
    post_tool_input = provider.conversation_inputs[-1]
    assert "Summary before tool call" in post_tool_input.system_prompt
    # The entire tool-call group (ModelResult, ToolCallRequest, ToolResult) stays intact.
    assert any(isinstance(event, ToolResultEvent) for event in post_tool_input.events)
    assert all(
        not (isinstance(event, UserInputEvent) and event.content == "Initial prompt")
        for event in post_tool_input.events
    )


@spec(
    given="a Session with an existing compaction summary",
    when="a second compaction triggers",
    then="fold the prior summary incrementally and supersede it in ModelContext projection",
)
async def test_successive_compactions_fold_prior_summary_incrementally(make_runtime):
    ext = compaction(CompactionConfig(trigger_ratio=0.8, keep_recent_events=1, chars_per_token=4))
    provider = ScriptedProvider(
        conversation_responses=[
            ModelResponse(
                session_id="t",
                call_id="t",
                content="Reply 1",
                metadata=ModelResponseMetadata(input_tokens=85, output_tokens=10),
            ),
            ModelResponse(
                session_id="t",
                call_id="t",
                content="Reply 2",
                metadata=ModelResponseMetadata(input_tokens=85, output_tokens=10),
            ),
            ModelResponse(
                session_id="t",
                call_id="t",
                content="Reply 3",
                metadata=ModelResponseMetadata(input_tokens=20, output_tokens=5),
            ),
        ],
        summary_responses=[
            ModelResponse(session_id="t", call_id="t", content="SUMMARY_V1"),
            ModelResponse(session_id="t", call_id="t", content="SUMMARY_V2"),
        ],
    )
    runtime, _ = await make_runtime(
        provider,
        extensions=(ext,),
        config=SessionChoices(model=_model_with_window(100)),
    )

    await runtime.submit_message(session_id="s", content="Msg 1")
    await runtime.run(session_id="s")

    await runtime.submit_message(session_id="s", content="Msg 2")
    await runtime.run(session_id="s")

    await runtime.submit_message(session_id="s", content="Msg 3")
    await runtime.run(session_id="s")

    assert len(provider.summary_inputs) == 2
    # Second compaction prompt folds SUMMARY_V1 together with newly compacted events.
    assert "SUMMARY_V1" in provider.summary_inputs[1].prompt
    assert "Msg 2" in provider.summary_inputs[1].prompt

    # Latest ModelContext receives SUMMARY_V2 (superseding SUMMARY_V1) and only Msg 3.
    final_input = provider.conversation_inputs[-1]
    assert "SUMMARY_V2" in final_input.system_prompt
    assert "SUMMARY_V1" not in final_input.system_prompt
    assert [e.content for e in final_input.events if isinstance(e, UserInputEvent)] == ["Msg 3"]

    session = await runtime.restore(session_id="s")
    compactions = [event for event in session.history if isinstance(event, ContextCompactedEvent)]
    assert [c.summary for c in compactions] == ["SUMMARY_V1", "SUMMARY_V2"]
    assert [e.content for e in session.history if isinstance(e, UserInputEvent)] == [
        "Msg 1",
        "Msg 2",
        "Msg 3",
    ]


@spec(
    given="a crash during a derived compaction summarization call",
    when="the Runtime restarts",
    then="recover cleanly without deriving duplicate summarization",
)
async def test_crash_mid_compaction_recovers_without_duplicate_summarization(make_runtime):
    config = CompactionConfig(trigger_ratio=0.8, keep_recent_events=1, chars_per_token=4)
    first_provider = ScriptedProvider(
        conversation_responses=[
            ModelResponse(
                session_id="t",
                call_id="t",
                content="Reply 1",
                metadata=ModelResponseMetadata(input_tokens=85, output_tokens=10),
            ),
        ],
        summary_responses=[
            ConnectionError("Simulated network outage during compaction"),
        ],
    )
    runtime, _ = await make_runtime(
        first_provider,
        extensions=(compaction(config),),
        config=SessionChoices(model=_model_with_window(100)),
    )

    await runtime.submit_message(session_id="s", content="Msg 1")
    await runtime.run(session_id="s")

    await runtime.submit_message(session_id="s", content="Msg 2")
    with pytest.raises(ConnectionError):
        await runtime.run(session_id="s")

    mid_crash = await runtime.restore(session_id="s")
    derived_requests = [
        event
        for event in mid_crash.history
        if isinstance(event, ModelCallRequestEvent) and event.origin is not None
    ]
    assert len(derived_requests) == 1
    assert not any(isinstance(event, ContextCompactedEvent) for event in mid_crash.history)

    # Restart with a fresh runtime instance, resume, and verify completion.
    resumed_provider = ScriptedProvider(
        conversation_responses=[
            ModelResponse(
                session_id="t",
                call_id="t",
                content="Reply 2 after recovery",
                metadata=ModelResponseMetadata(input_tokens=20, output_tokens=5),
            ),
        ],
        summary_responses=[
            ModelResponse(session_id="t", call_id="t", content="Recovered summary"),
        ],
    )
    resumed, _ = await make_runtime(
        resumed_provider,
        extensions=(compaction(config),),
        config=SessionChoices(model=_model_with_window(100)),
    )
    await resumed.submit_event(ResumeRequestedEvent(session_id="s"))
    await resumed.run(session_id="s")

    finished = await resumed.restore(session_id="s")
    assert finished.quiescent
    # Exactly one derived compaction call was ever created across the crash/restart.
    all_derived = [
        event
        for event in finished.history
        if isinstance(event, ModelCallRequestEvent) and event.origin is not None
    ]
    assert len(all_derived) == 1
    assert len(resumed_provider.summary_inputs) == 1
    assert "Recovered summary" in resumed_provider.conversation_inputs[0].system_prompt
    assert [
        e.content
        for e in resumed_provider.conversation_inputs[0].events
        if isinstance(e, UserInputEvent)
    ] == ["Msg 2"]


@spec(
    given="a persisted compaction binding",
    when="config drifts or ExtensionRegistry supplies per-session config",
    then="reject drift and honor registry wiring",
)
async def test_compaction_binding_rejects_config_change_and_supports_registry(make_store):
    store = make_store()
    registry = ExtensionRegistry()
    register(registry)
    provider = ScriptedProvider(
        conversation_responses=[
            ModelResponse(
                session_id="t",
                call_id="t",
                content="Reply 1",
                metadata=ModelResponseMetadata(input_tokens=90, output_tokens=5),
            ),
            ModelResponse(
                session_id="t",
                call_id="t",
                content="Reply 2",
                metadata=ModelResponseMetadata(input_tokens=20, output_tokens=5),
            ),
        ],
        summary_responses=[
            ModelResponse(session_id="t", call_id="t", content="Registry summary"),
        ],
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(provider.extension(),),
        extension_registry=registry,
        extension_specs=(
            ExtensionSpec(
                id="builtin.compaction",
                version="1",
                config={"trigger_ratio": 0.8, "keep_recent_events": 1},
            ),
        ),
        default_session_config=SessionChoices(model=_model_with_window(100)),
    )
    await runtime.initialize()

    await runtime.submit_message(session_id="s", content="Msg 1")
    await runtime.run(session_id="s")
    await runtime.submit_message(session_id="s", content="Msg 2")
    await runtime.run(session_id="s")
    assert "Registry summary" in provider.conversation_inputs[-1].system_prompt

    # A runtime with different compaction config must fail SessionBinding validation.
    mismatched = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            provider.extension(),
            compaction(CompactionConfig(trigger_ratio=0.5, keep_recent_events=1)),
        ),
        default_session_config=SessionChoices(model=_model_with_window(100)),
    )
    await mismatched.initialize()
    with pytest.raises(SessionBindingError):
        await mismatched.run(session_id="s")


@spec(
    given="a Session with compacted history",
    when="builtin.compaction is uninstalled",
    then="core still projects compacted ModelContext deterministically",
)
async def test_compacted_history_projects_deterministically_after_extension_is_uninstalled(
    make_store,
):
    store = make_store()
    config = CompactionConfig(trigger_ratio=0.8, keep_recent_events=1, chars_per_token=4)
    first_provider = ScriptedProvider(
        conversation_responses=[
            ModelResponse(
                session_id="t",
                call_id="t",
                content="Answer one",
                metadata=ModelResponseMetadata(input_tokens=85, output_tokens=10),
            ),
            ModelResponse(
                session_id="t",
                call_id="t",
                content="Answer two",
                metadata=ModelResponseMetadata(input_tokens=30, output_tokens=10),
            ),
        ],
        summary_responses=[
            ModelResponse(session_id="t", call_id="t", content="Durable summary without extension"),
        ],
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(first_provider.extension(), compaction(config)),
        default_session_config=SessionChoices(
            system_prompt="Base instructions",
            model=_model_with_window(100),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="s", content="Turn one message")
    await runtime.run(session_id="s")
    await runtime.submit_message(session_id="s", content="Turn two message")
    await runtime.run(session_id="s")

    # Simulate uninstalling builtin.compaction by rebinding the Session without it.
    uninstalled_provider = ScriptedProvider(
        conversation_responses=[
            ModelResponse(
                session_id="t",
                call_id="t",
                content="Answer three after uninstall",
                metadata=ModelResponseMetadata(input_tokens=35, output_tokens=10),
            ),
        ],
        summary_responses=[],
    )
    uninstalled_runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(uninstalled_provider.extension(),),
        default_session_config=SessionChoices(
            system_prompt="Base instructions",
            model=_model_with_window(100),
        ),
    )
    await uninstalled_runtime.initialize()
    await uninstalled_runtime.update_session_binding(session_id="s")

    await uninstalled_runtime.submit_message(session_id="s", content="Turn three message")
    await uninstalled_runtime.run(session_id="s")

    projected = uninstalled_provider.conversation_inputs[0]
    assert "Base instructions" in projected.system_prompt
    assert "Durable summary without extension" in projected.system_prompt
    user_texts = [event.content for event in projected.events if isinstance(event, UserInputEvent)]
    assert "Turn one message" not in user_texts
    assert user_texts == ["Turn two message", "Turn three message"]
