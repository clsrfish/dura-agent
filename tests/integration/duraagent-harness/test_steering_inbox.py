"""Contract tests for mid-run user steering and follow-up queuing via Agent Inbox."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import pytest

from duraagent.harness.domain import (
    ModelResultEvent,
    ModelToolCall,
    Session,
    SessionChoices,
    ToolCallRequestEvent,
    ToolResultEvent,
    TurnLimitReachedEvent,
    UserInputEvent,
)
from duraagent.harness.extensions.api import BoundTool, Extension, Json, ToolContext, ToolDefinition
from duraagent.harness.runtime import (
    InputAlreadyConsumedError,
    ModelResponse,
    PendingInputNotFoundError,
)
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from tests._support.spec import spec


@dataclass(frozen=True)
class GateArgs:
    label: str


class GatedSteeringProvider(MockModelProvider):
    """Provider that gates call 1 until released and records every ModelContext event sequence."""

    def __init__(self, responses: list[ModelResponse] | None = None) -> None:
        super().__init__([])
        self.first_started = asyncio.Event()
        self.release_first = asyncio.Event()
        self.recorded_inputs: list[tuple[object, ...]] = []
        self._responses = list(responses or [])
        self.calls = 0

    async def complete(self, model_context, *, session_id: str, call_id: str) -> ModelResponse:
        self.calls += 1
        self.recorded_inputs.append(model_context.events)
        if self.calls == 1:
            self.first_started.set()
            await self.release_first.wait()
        if self._responses:
            template = self._responses.pop(0)
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content=template.content,
                tool_calls=template.tool_calls,
            )
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            content=f"response-{self.calls}",
        )


@spec(
    given="an in-flight model call",
    when="follow-up messages are sent",
    then=(
        "queue them in FIFO order and consume them atomically at the next model step without extra "
        "calls"
    ),
)
async def test_mid_model_followups_queue_consume_atomically_and_preserve_fifo_order(make_runtime):
    provider = GatedSteeringProvider()
    runtime, _ = await make_runtime(provider)
    await runtime.start()
    try:
        await runtime.create_session(session_id="s-steer-model")
        first = await runtime.submit_message(session_id="s-steer-model", content="First turn")
        assert first.created is True
        await asyncio.wait_for(provider.first_started.wait(), timeout=5.0)

        # Submit two follow-ups while the first model call is still executing.
        second = await runtime.submit_message(
            session_id="s-steer-model", content="Steer 1", event_id="m2"
        )
        third = await runtime.submit_message(
            session_id="s-steer-model", content="Steer 2", event_id="m3"
        )
        assert second.created is True and second.disposition == "queued"
        assert third.created is True and third.disposition == "queued"

        # Both follow-ups are visible in pending_inputs before call 1 finishes.
        _, pending = await runtime.inspect_state(session_id="s-steer-model")
        assert [event.event_id for event in pending] == ["m2", "m3"]
        summary = await runtime.summarize_session(session_id="s-steer-model")
        assert summary.execution_state == "running"
        assert summary.pending_input_count == 2

        # Release call 1; call 2 must receive [First turn, response-1, Steer 1, Steer 2] in order.
        provider.release_first.set()
        await runtime.wait_idle(session_id="s-steer-model")

        assert provider.calls == 2
        second_events = provider.recorded_inputs[1]
        assert [type(e) for e in second_events] == [
            UserInputEvent,
            ModelResultEvent,
            UserInputEvent,
            UserInputEvent,
        ]
        assert [e.content for e in second_events if isinstance(e, UserInputEvent)] == [
            "First turn",
            "Steer 1",
            "Steer 2",
        ]

        # Inbox must be empty after consumption and replay must be quiescent.
        session, pending_after = await runtime.inspect_state(session_id="s-steer-model")
        assert pending_after == ()
        assert session.quiescent is True
        assert Session.replay(session.history).quiescent is True
    finally:
        await runtime.close()


@spec(
    given="an in-flight tool call",
    when="a steering follow-up is sent",
    then=(
        "keep it queued until the tool finishes and deliver it after ToolResultEvent in the next "
        "model step"
    ),
)
async def test_mid_tool_steering_delivers_after_tool_result_in_next_model_step(make_runtime):
    tool_started = asyncio.Event()
    release_tool = asyncio.Event()

    async def gated_tool(arguments: GateArgs, context: ToolContext) -> Json:
        tool_started.set()
        await release_tool.wait()
        return {"done": arguments.label}

    tool = BoundTool(
        definition=ToolDefinition(name="gate_tool", description="Blocks until released"),
        arguments_type=GateArgs,
        handler=gated_tool,
    )
    provider = GatedSteeringProvider(
        responses=[
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-1",
                        name="gate_tool",
                        arguments={"label": "work"},
                    ),
                ),
            ),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Steered after tool",
            ),
        ]
    )
    provider.release_first.set()
    runtime, _ = await make_runtime(
        provider,
        extensions=(Extension(id="gate-tools", version="1", tools=(tool,)),),
    )
    await runtime.start()
    try:
        await runtime.create_session(session_id="s-steer-tool")
        await runtime.submit_message(session_id="s-steer-tool", content="Run tool")
        await asyncio.wait_for(tool_started.wait(), timeout=5.0)

        steered = await runtime.submit_message(
            session_id="s-steer-tool", content="Pivot after tool", event_id="m-tool"
        )
        assert steered.disposition == "queued"
        _, pending = await runtime.inspect_state(session_id="s-steer-tool")
        assert [event.event_id for event in pending] == ["m-tool"]

        release_tool.set()
        await runtime.wait_idle(session_id="s-steer-tool")

        assert provider.calls == 2
        second_events = provider.recorded_inputs[1]
        assert [type(e) for e in second_events] == [
            UserInputEvent,
            ModelResultEvent,
            ToolCallRequestEvent,
            ToolResultEvent,
            UserInputEvent,
        ]
        assert [e.content for e in second_events if isinstance(e, UserInputEvent)] == [
            "Run tool",
            "Pivot after tool",
        ]
        _, pending_after = await runtime.inspect_state(session_id="s-steer-tool")
        assert pending_after == ()
    finally:
        await runtime.close()


@spec(
    given="max_operations_per_run exhausted while a follow-up is queued",
    when="TurnLimitReachedEvent is emitted",
    then="preserve the queued follow-up for the next turn",
)
async def test_turn_limit_preserves_queued_followup_for_next_turn(make_runtime):
    provider = GatedSteeringProvider()
    runtime, _ = await make_runtime(provider)
    await runtime.start()
    try:
        await runtime.create_session(
            session_id="s-limit",
            config=SessionChoices(model=MOCK_MODEL, max_operations_per_run=1),
        )
        await runtime.submit_message(session_id="s-limit", content="First turn")
        await asyncio.wait_for(provider.first_started.wait(), timeout=5.0)

        followup = await runtime.submit_message(
            session_id="s-limit", content="Wait for next turn", event_id="m-next"
        )
        assert followup.disposition == "queued"

        provider.release_first.set()
        await runtime.wait_idle(session_id="s-limit")

        # Turn 1 hit max_operations_per_run=1 and committed TurnLimitReachedEvent without
        # consuming 'm-next'. Triggering the next turn consumes 'm-next' cleanly.
        session_after_limit, _ = await runtime.inspect_state(session_id="s-limit")
        assert any(isinstance(e, TurnLimitReachedEvent) for e in session_after_limit.history)

        await runtime.run(session_id="s-limit")
        await runtime.wait_idle(session_id="s-limit")
        _, pending_after = await runtime.inspect_state(session_id="s-limit")
        assert provider.calls == 2
        assert pending_after == ()
        second_events = provider.recorded_inputs[1]
        assert [e.content for e in second_events if isinstance(e, UserInputEvent)] == [
            "First turn",
            "Wait for next turn",
        ]
    finally:
        await runtime.close()


@spec(
    given="unconsumed steering inputs in the Inbox",
    when="amended or deleted before vs after consumption",
    then=(
        "allow pre-consumption edits and reject post-consumption mutations with "
        "InputAlreadyConsumedError"
    ),
)
async def test_pending_inbox_inputs_can_be_updated_and_deleted_before_consumption(make_runtime):
    provider = GatedSteeringProvider()
    runtime, _ = await make_runtime(provider)
    await runtime.start()
    try:
        await runtime.create_session(session_id="s-edit-inbox")
        await runtime.submit_message(session_id="s-edit-inbox", content="First turn", event_id="m1")
        await asyncio.wait_for(provider.first_started.wait(), timeout=5.0)

        await runtime.submit_message(session_id="s-edit-inbox", content="Typo steer", event_id="m2")
        await runtime.submit_message(session_id="s-edit-inbox", content="Cancel me", event_id="m3")

        # Update m2 and delete m3 while call 1 is still in-flight.
        updated = await runtime.update_pending_input(
            session_id="s-edit-inbox", event_id="m2", content="Corrected steer"
        )
        assert isinstance(updated, UserInputEvent)
        assert updated.content == "Corrected steer"

        deleted = await runtime.delete_pending_input(session_id="s-edit-inbox", event_id="m3")
        assert deleted.event_id == "m3"

        # Unknown id fails with PendingInputNotFoundError.
        with pytest.raises(PendingInputNotFoundError):
            await runtime.delete_pending_input(session_id="s-edit-inbox", event_id="m3")

        _, pending = await runtime.inspect_state(session_id="s-edit-inbox")
        assert [e.event_id for e in pending] == ["m2"]

        # Release call 1; call 2 must receive only the updated m2, never m3.
        provider.release_first.set()
        await runtime.wait_idle(session_id="s-edit-inbox")

        assert provider.calls == 2
        second_events = provider.recorded_inputs[1]
        assert [e.content for e in second_events if isinstance(e, UserInputEvent)] == [
            "First turn",
            "Corrected steer",
        ]

        # Once consumed, neither update nor delete is permitted.
        with pytest.raises(InputAlreadyConsumedError):
            await runtime.update_pending_input(
                session_id="s-edit-inbox", event_id="m2", content="Too late"
            )
        with pytest.raises(InputAlreadyConsumedError):
            await runtime.delete_pending_input(session_id="s-edit-inbox", event_id="m2")
    finally:
        await runtime.close()


@spec(
    given="a single queued follow-up during turn 1",
    when="it is deleted before turn 1 ends",
    then="return the Session to idle without triggering an extra model call",
)
async def test_deleting_only_queued_followup_avoids_extra_model_call(make_runtime):
    provider = GatedSteeringProvider()
    runtime, _ = await make_runtime(provider)
    await runtime.start()
    try:
        await runtime.create_session(session_id="s-delete-only")
        await runtime.submit_message(session_id="s-delete-only", content="First turn")
        await asyncio.wait_for(provider.first_started.wait(), timeout=5.0)

        await runtime.submit_message(session_id="s-delete-only", content="Nevermind", event_id="m2")
        await runtime.delete_pending_input(session_id="s-delete-only", event_id="m2")

        provider.release_first.set()
        await runtime.wait_idle(session_id="s-delete-only")

        assert provider.calls == 1
        session, pending = await runtime.inspect_state(session_id="s-delete-only")
        assert pending == ()
        assert session.quiescent is True
    finally:
        await runtime.close()
