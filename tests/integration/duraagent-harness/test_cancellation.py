"""Contract tests for graceful turn and tool-call cancellation in Harness."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from duraagent.harness.domain import (
    ModelResultEvent,
    ModelToolCall,
    Session,
    ToolResultEvent,
    TurnCancelledEvent,
)
from duraagent.harness.extensions.api import BoundTool, Extension, Json, ToolContext, ToolDefinition
from duraagent.harness.runtime import ModelResponse
from duraagent.harness.testing import MockModelProvider
from tests._support.spec import spec


@dataclass(frozen=True)
class SleepArgs:
    label: str


class GatedProvider(MockModelProvider):
    """Model provider that blocks on the first invocation until cancelled or released."""

    def __init__(self, followup_text: str = "Recovered after cancel") -> None:
        super().__init__([])
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.calls = 0
        self._followup_text = followup_text

    async def complete(self, model_context, *, session_id: str, call_id: str) -> ModelResponse:
        self.calls += 1
        if self.calls == 1:
            self.started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                self.cancelled.set()
                raise
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            content=self._followup_text,
        )


@spec(
    given="an in-flight model call",
    when="cancellation is requested",
    then="interrupt the provider, commit TurnCancelledEvent, and keep the Session reusable",
)
async def test_cancel_mid_model_call_records_durable_interrupt_and_allows_next_turn(make_runtime):
    provider = GatedProvider()
    runtime, _ = await make_runtime(provider)
    await runtime.start()
    try:
        await runtime.create_session(session_id="s-model")
        await runtime.submit_message(session_id="s-model", content="Start slow model")
        await asyncio.wait_for(provider.started.wait(), timeout=5.0)

        summary_running = await runtime.summarize_session(session_id="s-model")
        assert summary_running.execution_state == "running"

        result = await runtime.cancel_session(session_id="s-model", reason="User clicked Stop")
        assert result.cancelled is True
        assert result.execution_state == "idle"
        assert result.event_id is not None
        assert provider.cancelled.is_set()

        summary_idle = await runtime.summarize_session(session_id="s-model")
        assert summary_idle.execution_state == "idle"

        session = await runtime.inspect(session_id="s-model")
        assert session.quiescent is True
        cancel_events = [e for e in session.history if isinstance(e, TurnCancelledEvent)]
        assert len(cancel_events) == 1
        assert cancel_events[0].reason == "User clicked Stop"
        assert len(cancel_events[0].cancelled_call_ids) == 1
        failed_models = [
            e for e in session.history if isinstance(e, ModelResultEvent) and e.outcome == "failed"
        ]
        assert len(failed_models) == 1
        assert Session.replay(session.history).quiescent is True

        await runtime.submit_message(session_id="s-model", content="Try again")
        await runtime.wait_idle(session_id="s-model")
        after = await runtime.inspect(session_id="s-model")
        succeeded = [
            e for e in after.history if isinstance(e, ModelResultEvent) and e.outcome == "succeeded"
        ]
        assert len(succeeded) == 1
        assert succeeded[0].content == "Recovered after cancel"
    finally:
        await runtime.close()


@spec(
    given="an in-flight tool call batch",
    when="cancellation is requested",
    then="signal context.cancelled, settle all batch tool calls, and allow subsequent turns",
)
async def test_cancel_mid_tool_call_signals_tool_settles_unaccepted_batch_and_allows_next_turn(
    make_runtime,
):
    tool_started = asyncio.Event()
    tool_saw_cancel = asyncio.Event()

    async def slow_tool(arguments: SleepArgs, context: ToolContext) -> Json:
        tool_started.set()
        try:
            await context.cancelled.wait()
            tool_saw_cancel.set()
            raise asyncio.CancelledError
        except asyncio.CancelledError:
            tool_saw_cancel.set()
            raise

    extension = Extension(
        id="slow-tools",
        version="1",
        tools=(
            BoundTool(
                definition=ToolDefinition(
                    name="slow_op",
                    description="Blocks until cancelled",
                ),
                arguments_type=SleepArgs,
                handler=slow_tool,
            ),
        ),
    )
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-1", name="slow_op", arguments={"label": "first"}
                    ),
                    ModelToolCall(
                        tool_call_id="tc-2", name="slow_op", arguments={"label": "second"}
                    ),
                ),
            ),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Next turn succeeded cleanly",
            ),
        ]
    )
    runtime, _ = await make_runtime(provider, extensions=(extension,))
    await runtime.start()
    try:
        await runtime.create_session(session_id="s-tool")
        await runtime.submit_message(session_id="s-tool", content="Run slow tools")
        await asyncio.wait_for(tool_started.wait(), timeout=5.0)

        result = await runtime.cancel_session(session_id="s-tool", reason="Aborted tool batch")
        assert result.cancelled is True
        assert result.execution_state == "idle"
        assert tool_saw_cancel.is_set()

        session = await runtime.inspect(session_id="s-tool")
        assert session.quiescent is True
        tool_results = [e for e in session.history if isinstance(e, ToolResultEvent)]
        assert len(tool_results) == 2
        assert all(item.outcome == "failed" for item in tool_results)
        cancel_events = [e for e in session.history if isinstance(e, TurnCancelledEvent)]
        assert len(cancel_events) == 1
        assert len(cancel_events[0].cancelled_call_ids) == 2

        await runtime.submit_message(session_id="s-tool", content="Continue after cancel")
        await runtime.wait_idle(session_id="s-tool")
        after = await runtime.inspect(session_id="s-tool")
        final_models = [
            e
            for e in after.history
            if isinstance(e, ModelResultEvent) and e.outcome == "succeeded" and e.content
        ]
        assert final_models[-1].content == "Next turn succeeded cleanly"
    finally:
        await runtime.close()


@spec(
    given="an idle or already-cancelled Session",
    when="cancel is called repeatedly",
    then="treat repeated cancellations as safe no-ops",
)
async def test_cancel_idempotent_on_idle_and_already_cancelled_session(make_runtime):
    provider = GatedProvider()
    runtime, _ = await make_runtime(provider)
    await runtime.start()
    try:
        await runtime.create_session(session_id="s-idle")
        first_idle = await runtime.cancel_session(session_id="s-idle")
        assert first_idle.cancelled is False
        assert first_idle.execution_state == "idle"
        assert first_idle.event_id is None

        await runtime.submit_message(session_id="s-idle", content="Run once")
        await asyncio.wait_for(provider.started.wait(), timeout=5.0)
        first_cancel = await runtime.cancel_session(session_id="s-idle")
        assert first_cancel.cancelled is True
        assert first_cancel.event_id is not None

        repeat_cancel = await runtime.cancel_session(session_id="s-idle")
        assert repeat_cancel.cancelled is False
        assert repeat_cancel.execution_state == "idle"
        assert repeat_cancel.event_id is None

        session = await runtime.inspect(session_id="s-idle")
        cancel_events = [e for e in session.history if isinstance(e, TurnCancelledEvent)]
        assert len(cancel_events) == 1
    finally:
        await runtime.close()
