"""Contract tests for external waiting Tool Call settlement in Harness."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import pytest

from duraagent.harness.domain import (
    ModelResultEvent,
    ModelToolCall,
    ToolCallRequestEvent,
    ToolResultEvent,
    TurnCancelledEvent,
)
from duraagent.harness.extensions.api import BoundTool, Extension, ToolDefinition
from duraagent.harness.runtime import InputRejectedError, ModelResponse
from duraagent.harness.testing import MockModelProvider
from tests._support.spec import spec


@dataclass(frozen=True)
class RemoteExecArgs:
    cmd: str


def _external_tool_extension(name: str = "remote_exec") -> Extension:
    return Extension(
        id="remote-node-test",
        version="1.0.0",
        tools=(
            BoundTool(
                definition=ToolDefinition(
                    name=name,
                    description="Execute a command on a remote execution node",
                ),
                arguments_type=RemoteExecArgs,
                handler=None,
            ),
        ),
    )


async def _wait_for_waiting_call(runtime, session_id: str):
    async with asyncio.timeout(3.0):
        while True:
            summary = await runtime.summarize_session(session_id=session_id)
            if summary.execution_state == "waiting" and summary.waiting_call_count == 1:
                return summary
            await asyncio.sleep(0.02)


@spec(
    given="a Session waiting on an external Tool Call with handler=None",
    when="cancel_session is called before any remote receipt arrives",
    then=(
        "settle the unfinished Tool Call as failed, transition to idle, and allow a subsequent turn"
    ),
)
async def test_cancel_settles_waiting_external_tool_call_and_returns_to_idle(make_runtime):
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="mock",
                call_id="mock",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-remote-1",
                        name="remote_exec",
                        arguments={"cmd": "sleep 999"},
                    ),
                ),
            ),
            ModelResponse(
                session_id="mock",
                call_id="mock",
                content="Recovered cleanly after remote cancel",
            ),
        ]
    )
    runtime, _ = await make_runtime(provider, extensions=(_external_tool_extension(),))
    await runtime.start()
    try:
        await runtime.create_session(session_id="s-ext-cancel")
        await runtime.submit_message(session_id="s-ext-cancel", content="Run remote job")

        summary = await _wait_for_waiting_call(runtime, "s-ext-cancel")
        assert summary.needs_attention is True

        cancelled = await runtime.cancel_session(
            session_id="s-ext-cancel",
            reason="Remote node timed out",
        )
        assert cancelled.cancelled is True
        assert cancelled.execution_state == "idle"
        assert cancelled.event_id is not None

        session = await runtime.inspect(session_id="s-ext-cancel")
        tool_requests = [e for e in session.history if isinstance(e, ToolCallRequestEvent)]
        tool_results = [e for e in session.history if isinstance(e, ToolResultEvent)]
        cancel_events = [e for e in session.history if isinstance(e, TurnCancelledEvent)]
        assert len(tool_requests) == 1
        assert len(tool_results) == 1
        assert tool_results[0].call_id == tool_requests[0].call_id
        assert tool_results[0].outcome == "failed"
        assert tool_results[0].result == "Remote node timed out"
        assert len(cancel_events) == 1

        await runtime.submit_message(session_id="s-ext-cancel", content="Try another task")
        await asyncio.wait_for(runtime.wait_idle(session_id="s-ext-cancel"), timeout=3.0)
        after = await runtime.inspect(session_id="s-ext-cancel")
        final_models = [
            e
            for e in after.history
            if isinstance(e, ModelResultEvent) and e.outcome == "succeeded" and e.content
        ]
        assert final_models[-1].content == "Recovered cleanly after remote cancel"
    finally:
        await runtime.close()


@spec(
    given="an external Tool Call already settled by cancellation",
    when="a late remote receipt arrives via submit_tool_result",
    then=(
        "reject the late receipt with InputRejectedError without corrupting history "
        "or waking the model"
    ),
)
async def test_late_receipt_after_external_tool_cancellation_does_not_wake_model(make_runtime):
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="mock",
                call_id="mock",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-remote-late",
                        name="remote_exec",
                        arguments={"cmd": "slow-task"},
                    ),
                ),
            ),
            ModelResponse(
                session_id="mock",
                call_id="mock",
                content="Should not be invoked by a late receipt",
            ),
        ]
    )
    runtime, _ = await make_runtime(provider, extensions=(_external_tool_extension(),))
    await runtime.start()
    try:
        await runtime.create_session(session_id="s-ext-late")
        await runtime.submit_message(session_id="s-ext-late", content="Start slow remote task")
        await _wait_for_waiting_call(runtime, "s-ext-late")

        session_before = await runtime.inspect(session_id="s-ext-late")
        call_id = next(
            e.call_id for e in session_before.history if isinstance(e, ToolCallRequestEvent)
        )

        cancelled = await runtime.cancel_session(session_id="s-ext-late", reason="Cancelled")
        assert cancelled.cancelled is True

        with pytest.raises(InputRejectedError, match="no unfinished Call"):
            await runtime.submit_tool_result(
                session_id="s-ext-late",
                call_id=call_id,
                outcome="succeeded",
                result={"stdout": "late output"},
            )
        await asyncio.wait_for(runtime.wait_idle(session_id="s-ext-late"), timeout=3.0)

        assert len(provider.requests) == 1
        session_after = await runtime.inspect(session_id="s-ext-late")
        tool_results = [e for e in session_after.history if isinstance(e, ToolResultEvent)]
        assert len(tool_results) == 1
        assert tool_results[0].outcome == "failed"
    finally:
        await runtime.close()


@spec(
    given="a Session waiting on an external Tool Call",
    when="a remote disconnect or timeout failure receipt is submitted via submit_tool_result",
    then="settle the Tool Call as failed and wake the Session so the Model can recover",
)
async def test_failed_external_tool_receipt_wakes_session_for_model_recovery(make_runtime):
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="mock",
                call_id="mock",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-remote-fail",
                        name="remote_exec",
                        arguments={"cmd": "deploy"},
                    ),
                ),
            ),
            ModelResponse(
                session_id="mock",
                call_id="mock",
                content="Remote node disconnected; reported failure to user",
            ),
        ]
    )
    runtime, _ = await make_runtime(provider, extensions=(_external_tool_extension(),))
    await runtime.start()
    try:
        await runtime.create_session(session_id="s-ext-fail")
        await runtime.submit_message(session_id="s-ext-fail", content="Deploy on remote box")
        await _wait_for_waiting_call(runtime, "s-ext-fail")

        session_waiting = await runtime.inspect(session_id="s-ext-fail")
        call_id = next(
            e.call_id for e in session_waiting.history if isinstance(e, ToolCallRequestEvent)
        )

        await runtime.submit_tool_result(
            session_id="s-ext-fail",
            call_id=call_id,
            outcome="failed",
            result={"error": "worker_disconnected", "reason": "heartbeat timeout"},
        )
        await asyncio.wait_for(runtime.wait_idle(session_id="s-ext-fail"), timeout=3.0)

        assert len(provider.requests) == 2
        session_done = await runtime.inspect(session_id="s-ext-fail")
        tool_results = [e for e in session_done.history if isinstance(e, ToolResultEvent)]
        assert len(tool_results) == 1
        assert tool_results[0].outcome == "failed"
        assert tool_results[0].result == {
            "error": "worker_disconnected",
            "reason": "heartbeat timeout",
        }
        final_models = [
            e
            for e in session_done.history
            if isinstance(e, ModelResultEvent) and e.outcome == "succeeded" and e.content
        ]
        assert final_models[-1].content == "Remote node disconnected; reported failure to user"
    finally:
        await runtime.close()
