"""Integration specification for Service-side waiting external Tool Call timeout watchdog."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from duraagent.harness.domain import ModelToolCall, SessionChoices
from duraagent.harness.extensions.api import BoundTool, Extension, ToolDefinition
from duraagent.harness.runtime import ModelResponse, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.application.runtime import RuntimeEndpoint
from duraagent.services.infrastructure.storage import SqliteStore
from tests._support.spec import spec


@dataclass(frozen=True)
class _CmdArgs:
    cmd: str


@dataclass(frozen=True)
class _PromptArgs:
    prompt: str


def _external_tool_extension(name: str, args_type: type) -> Extension:
    return Extension(
        id=f"ext-{name}",
        version="1.0.0",
        tools=(
            BoundTool(
                definition=ToolDefinition(name=name, description=f"External tool {name}."),
                arguments_type=args_type,
                handler=None,
            ),
        ),
    )


@spec(
    given="a Session waiting on an external Tool Call past timeout and another waiting on inquire",
    when="WaitingCallWatchdog sweeps waiting calls",
    then=(
        "settle the timed-out external Tool Call as failed so its Session finishes "
        "while leaving inquire untouched"
    ),
)
async def test_watchdog_settles_timed_out_external_tool_and_skips_inquire(
    tmp_path: Path,
) -> None:
    from duraagent.services.application.watchdog import WaitingCallWatchdog

    clock = [datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)]
    store = SqliteStore(location=tmp_path / "service", now=lambda: clock[0])
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-ext-timeout",
                        name="remote_exec",
                        arguments={"cmd": "sleep 999"},
                    ),
                ),
            ),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-hitl",
                        name="inquire",
                        arguments={"prompt": "Continue?"},
                    ),
                ),
            ),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Recovered after remote timeout",
            ),
        ]
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            provider.extension(),
            _external_tool_extension("remote_exec", _CmdArgs),
            _external_tool_extension("inquire", _PromptArgs),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    await runtime.start()
    endpoint = RuntimeEndpoint(runtime)

    try:
        await endpoint.create(session_id="sess-ext", model="mock/vendor/model")
        await endpoint.create(session_id="sess-hitl", model="mock/vendor/model")
        await endpoint.send(session_id="sess-ext", content="run remote command")
        await endpoint.send(session_id="sess-hitl", content="ask human")

        async def _both_waiting() -> bool:
            summaries = {s["session_id"]: s for s in await endpoint.sessions()}
            return (
                summaries["sess-ext"]["waiting_call_count"] == 1
                and summaries["sess-hitl"]["waiting_call_count"] == 1
            )

        deadline = asyncio.get_running_loop().time() + 5.0
        while not await _both_waiting():
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError("Sessions did not enter waiting state")
            await asyncio.sleep(0.02)

        ext_snapshot = await endpoint.status(session_id="sess-ext")
        awaiting = [c for c in ext_snapshot["calls"] if c["awaiting_external_result"]]
        assert len(awaiting) == 1
        assert awaiting[0]["kind"] == "tool"
        assert all(
            not c["awaiting_external_result"] for c in ext_snapshot["calls"] if c["kind"] != "tool"
        )

        watchdog = WaitingCallWatchdog(
            endpoint=endpoint,
            timeout_seconds=30.0,
            now=lambda: clock[0],
        )

        # Before timeout elapses, nothing is settled.
        assert await watchdog.sweep_once() == 0

        # Advance clock past timeout: remote_exec times out, inquire stays waiting.
        clock[0] = clock[0] + timedelta(seconds=31)
        assert await watchdog.sweep_once() == 1

        # Wait for sess-ext to resume and produce its final assistant response.
        deadline = asyncio.get_running_loop().time() + 5.0
        while True:
            history = await endpoint.history(session_id="sess-ext")
            if any("Recovered after remote timeout" in str(item["event"]) for item in history):
                break
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError("sess-ext did not recover after watchdog timeout")
            await asyncio.sleep(0.02)

        summaries_after = {s["session_id"]: s for s in await endpoint.sessions()}
        assert summaries_after["sess-ext"]["waiting_call_count"] == 0
        assert summaries_after["sess-hitl"]["waiting_call_count"] == 1
    finally:
        await runtime.close()
