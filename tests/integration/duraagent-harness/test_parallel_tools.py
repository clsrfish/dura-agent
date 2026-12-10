import asyncio
from dataclasses import dataclass

import pytest

from duraagent.harness.domain import (
    CallAttemptFailedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelToolCall,
    ResumeRequestedEvent,
    SessionChoices,
    ToolCallRequestEvent,
    ToolResultEvent,
    TurnLimitReachedEvent,
)
from duraagent.harness.extensions.api import BoundTool, Extension, ToolDefinition
from duraagent.harness.runtime import Await, Continue, ModelResponse
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider

pytestmark = pytest.mark.contract


@dataclass(frozen=True)
class KeyArguments:
    key: str


def _key_schema() -> dict[str, object]:
    return {
        "type": "object",
        "properties": {"key": {"type": "string"}},
        "required": ["key"],
        "additionalProperties": False,
    }


def _parallel_tools_extension(handlers: dict[str, object], *, interceptors=()) -> Extension:
    tools = tuple(
        BoundTool(
            definition=ToolDefinition(
                name=name,
                description=f"Tool {name}",
                input_schema=_key_schema(),
            ),
            arguments_type=KeyArguments,
            handler=handler,  # type: ignore[arg-type]
        )
        for name, handler in handlers.items()
    )
    return Extension(
        id="parallel-tools",
        version="1",
        tools=tools,
        tool_call=interceptors,
    )


class _ApprovalGate:
    id = "approval"
    version = "1"
    phases = ("before",)

    @property
    def binding(self):
        return {}

    def __init__(self, target_tool: str):
        self.target_tool = target_tool

    async def intercept(self, session, call_id, point, *, report=None):
        call = session.calls[call_id]
        if call.request.name != self.target_tool:
            return Continue()
        if any(child.finished for child in session.received_calls(call_id, point.point)):
            return Continue()
        inquiry = call.derive(
            ToolCallRequestEvent(
                session_id=session.session_id,
                name="inquire",
                arguments={"key": call.request.arguments["key"]},
            ),
            point=point.point,
            key="approve",
        )
        return Await(calls=(inquiry,))


@pytest.mark.requirement("RUN-014", "MOD-002", "RUN-006")
@pytest.mark.mechanism("TurnState", "ModelInput")
@pytest.mark.diagram(
    "harness/execution/session-execution.activity:selection",
    "harness/execution/session-execution.activity:progress",
    "harness/execution/contracts.class:turn",
)
async def test_sibling_tool_calls_execute_concurrently_and_join_in_deterministic_order(
    make_runtime,
):
    """Given sibling tools from one model result, then overlap them and join in proposal order."""
    both_entered = asyncio.Event()
    entered = 0
    release_first = asyncio.Event()
    completion_order: list[str] = []

    async def work(arguments: KeyArguments, context) -> str:
        nonlocal entered
        entered += 1
        if entered == 2:
            both_entered.set()
        await asyncio.wait_for(both_entered.wait(), timeout=2.0)
        if arguments.key == "first":
            await asyncio.wait_for(release_first.wait(), timeout=2.0)
        else:
            release_first.set()
        completion_order.append(arguments.key)
        return f"done:{arguments.key}"

    provider = MockModelProvider(
        responses=[
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(tool_call_id="tc-1", name="work", arguments={"key": "first"}),
                    ModelToolCall(tool_call_id="tc-2", name="work", arguments={"key": "second"}),
                ),
            ),
            ModelResponse(session_id="template", call_id="template", content="joined"),
        ]
    )
    runtime, _ = await make_runtime(
        provider,
        extensions=(_parallel_tools_extension({"work": work}),),
        config=SessionChoices(max_operations_per_run=8, model=MOCK_MODEL),
    )
    await runtime.submit_message(session_id="session", content="Run both")
    await runtime.run(session_id="session")

    assert completion_order == ["second", "first"]
    assert len(provider.requests) == 2

    second_input = provider.requests[1]
    tool_events = [
        event
        for event in second_input.events
        if isinstance(event, ToolCallRequestEvent | ToolResultEvent)
    ]
    assert len(tool_events) == 4
    assert isinstance(tool_events[0], ToolCallRequestEvent)
    assert tool_events[0].arguments == {"key": "first"}
    assert isinstance(tool_events[1], ToolResultEvent)
    assert tool_events[1].result == "done:first"
    assert isinstance(tool_events[2], ToolCallRequestEvent)
    assert tool_events[2].arguments == {"key": "second"}
    assert isinstance(tool_events[3], ToolResultEvent)
    assert tool_events[3].result == "done:second"

    session = await runtime.restore(session_id="session")
    assert session.quiescent
    model_requests = [e for e in session.history if isinstance(e, ModelCallRequestEvent)]
    assert len(model_requests) == 2


@pytest.mark.requirement("RUN-014", "RUN-004", "RUN-006")
@pytest.mark.mechanism("TurnState")
@pytest.mark.diagram(
    "harness/execution/session-execution.activity:selection",
    "harness/execution/session-execution.activity:progress",
)
async def test_parallel_tool_partial_failure_and_retry_settles_siblings_cleanly(make_runtime):
    """Given one sibling failing retryably, then the other settles and resume retries only it."""
    both_entered = asyncio.Event()
    entered = 0
    invocations: dict[str, int] = {"flaky": 0, "stable": 0}

    async def work(arguments: KeyArguments, context) -> str:
        nonlocal entered
        invocations[arguments.key] += 1
        if invocations["flaky"] == 1 and invocations["stable"] <= 1:
            entered += 1
            if entered == 2:
                both_entered.set()
            await asyncio.wait_for(both_entered.wait(), timeout=2.0)
        if arguments.key == "flaky" and invocations["flaky"] == 1:
            raise ConnectionError("transient network failure")
        return f"ok:{arguments.key}"

    provider = MockModelProvider(
        responses=[
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(tool_call_id="tc-1", name="work", arguments={"key": "flaky"}),
                    ModelToolCall(tool_call_id="tc-2", name="work", arguments={"key": "stable"}),
                ),
            ),
            ModelResponse(session_id="template", call_id="template", content="recovered"),
        ]
    )
    runtime, _ = await make_runtime(
        provider,
        extensions=(_parallel_tools_extension({"work": work}),),
        config=SessionChoices(max_operations_per_run=8, model=MOCK_MODEL),
    )
    await runtime.submit_message(session_id="session", content="Run with retry")

    with pytest.raises(ConnectionError, match="transient network failure"):
        await runtime.run(session_id="session")

    mid = await runtime.restore(session_id="session")
    assert invocations == {"flaky": 1, "stable": 1}
    tool_results = [e for e in mid.history if isinstance(e, ToolResultEvent)]
    assert len(tool_results) == 1 and tool_results[0].result == "ok:stable"
    assert any(isinstance(e, CallAttemptFailedEvent) for e in mid.history)
    assert len([e for e in mid.history if isinstance(e, ModelCallRequestEvent)]) == 1

    await runtime.submit_event(ResumeRequestedEvent(session_id="session"))
    await runtime.run(session_id="session")

    assert invocations == {"flaky": 2, "stable": 1}
    done = await runtime.restore(session_id="session")
    assert done.quiescent
    assert len([e for e in done.history if isinstance(e, ModelCallRequestEvent)]) == 2
    assert [e.result for e in provider.requests[1].events if isinstance(e, ToolResultEvent)] == [
        "ok:flaky",
        "ok:stable",
    ]


@pytest.mark.requirement("RUN-014", "DEP-002", "RUN-006")
@pytest.mark.diagram(
    "harness/execution/session-execution.activity:suspend",
    "harness/execution/session-execution.activity:selection",
)
async def test_parallel_tool_await_on_one_sibling_allows_other_sibling_to_complete(make_runtime):
    """Given one sibling awaiting external approval, then its sibling still completes."""
    invocations: list[str] = []

    async def write_tool(arguments: KeyArguments, context) -> str:
        invocations.append(f"write:{arguments.key}")
        return f"written:{arguments.key}"

    async def read_tool(arguments: KeyArguments, context) -> str:
        invocations.append(f"read:{arguments.key}")
        return f"read:{arguments.key}"

    provider = MockModelProvider(
        responses=[
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(tool_call_id="tc-1", name="write", arguments={"key": "a"}),
                    ModelToolCall(tool_call_id="tc-2", name="read", arguments={"key": "b"}),
                ),
            ),
            ModelResponse(session_id="template", call_id="template", content="all done"),
        ]
    )
    runtime, _ = await make_runtime(
        provider,
        extensions=(
            _parallel_tools_extension(
                {"write": write_tool, "read": read_tool, "inquire": None},
                interceptors=(_ApprovalGate("write"),),
            ),
        ),
        config=SessionChoices(max_operations_per_run=8, model=MOCK_MODEL),
    )
    await runtime.submit_message(session_id="session", content="Write and read")
    await runtime.run(session_id="session")

    mid = await runtime.restore(session_id="session")
    assert invocations == ["read:b"]
    assert not mid.quiescent
    assert len([e for e in mid.history if isinstance(e, ModelCallRequestEvent)]) == 1
    inquiry_call = next(
        call
        for call in mid.calls.values()
        if isinstance(call.request, ToolCallRequestEvent) and call.request.name == "inquire"
    )
    assert not inquiry_call.finished

    await runtime.submit_tool_result(
        session_id="session",
        call_id=inquiry_call.request.call_id,
        result="approved",
    )
    await runtime.run(session_id="session")

    assert invocations == ["read:b", "write:a"]
    done = await runtime.restore(session_id="session")
    assert done.quiescent
    assert len([e for e in done.history if isinstance(e, ModelCallRequestEvent)]) == 2
    assert [e.result for e in provider.requests[1].events if isinstance(e, ToolResultEvent)] == [
        "written:a",
        "read:b",
    ]


@pytest.mark.requirement("RUN-014", "RUN-006", "SES-005")
@pytest.mark.mechanism("TurnState")
@pytest.mark.diagram(
    "harness/execution/session-execution.activity:selection",
    "harness/execution/contracts.class:turn",
)
async def test_parallel_tool_turn_limit_accounting_caps_batch_and_resumes_cleanly(make_runtime):
    """Given more sibling tools than remaining turn budget, then cap and emit turn limit."""
    executed: list[str] = []

    async def work(arguments: KeyArguments, context) -> str:
        executed.append(arguments.key)
        return f"val:{arguments.key}"

    provider = MockModelProvider(
        responses=[
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(tool_call_id="tc-1", name="work", arguments={"key": "one"}),
                    ModelToolCall(tool_call_id="tc-2", name="work", arguments={"key": "two"}),
                    ModelToolCall(tool_call_id="tc-3", name="work", arguments={"key": "three"}),
                ),
            ),
            ModelResponse(session_id="template", call_id="template", content="finished"),
        ]
    )
    runtime, _ = await make_runtime(
        provider,
        extensions=(_parallel_tools_extension({"work": work}),),
        config=SessionChoices(max_operations_per_run=3, model=MOCK_MODEL),
    )
    await runtime.submit_message(session_id="session", content="Run three")
    await runtime.run(session_id="session")

    mid = await runtime.restore(session_id="session")
    assert sorted(executed) == ["one", "two"]
    limits = [e for e in mid.history if isinstance(e, TurnLimitReachedEvent)]
    assert len(limits) == 1
    assert limits[0].operations == 3 and limits[0].limit == 3

    await runtime.submit_event(ResumeRequestedEvent(session_id="session"))
    await runtime.run(session_id="session")

    done = await runtime.restore(session_id="session")
    assert done.quiescent
    assert executed.count("one") == 1
    assert executed.count("two") == 1
    assert executed.count("three") == 1
    assert [e.result for e in provider.requests[1].events if isinstance(e, ToolResultEvent)] == [
        "val:one",
        "val:two",
        "val:three",
    ]


@pytest.mark.requirement("RUN-014", "RUN-004", "EXT-012")
@pytest.mark.mechanism("TurnState")
@pytest.mark.diagram(
    "harness/execution/execution-recovery.activity:completed",
    "harness/execution/session-execution.activity:progress",
)
async def test_parallel_tool_crash_recovery_reexecutes_only_unfinished_sibling(make_runtime):
    """Given crash mid-batch after one sibling commits, then recovery runs only the other."""
    both_started = asyncio.Event()
    started = 0
    fast_committed = asyncio.Event()
    slow_cancelled = asyncio.Event()
    invocations: dict[str, int] = {"fast": 0, "slow": 0}
    crashed_once = False

    async def work(arguments: KeyArguments, context) -> str:
        nonlocal started, crashed_once
        invocations[arguments.key] += 1
        if arguments.key == "fast":
            started += 1
            if started == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=2.0)
            return "fast-result"
        if not crashed_once:
            started += 1
            if started == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=2.0)
            fast_committed.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                if context.cancelled.is_set():
                    slow_cancelled.set()
                crashed_once = True
                raise
        return "slow-result"

    provider = MockModelProvider(
        responses=[
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(tool_call_id="tc-1", name="work", arguments={"key": "fast"}),
                    ModelToolCall(tool_call_id="tc-2", name="work", arguments={"key": "slow"}),
                ),
            ),
            ModelResponse(session_id="template", call_id="template", content="recovered"),
        ]
    )
    runtime, _ = await make_runtime(
        provider,
        extensions=(_parallel_tools_extension({"work": work}),),
        config=SessionChoices(max_operations_per_run=8, model=MOCK_MODEL),
    )
    await runtime.submit_message(session_id="session", content="Crash mid-batch")

    run_task = asyncio.create_task(runtime.run(session_id="session"))
    await asyncio.wait_for(fast_committed.wait(), timeout=2.0)
    # Wait until the fast sibling has durably committed its ToolResultEvent.
    for _ in range(100):
        snapshot = await runtime.restore(session_id="session")
        if any(
            isinstance(e, ToolResultEvent) and e.result == "fast-result" for e in snapshot.history
        ):
            break
        await asyncio.sleep(0.01)
    run_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run_task

    assert slow_cancelled.is_set()
    mid = await runtime.restore(session_id="session")
    assert invocations == {"fast": 1, "slow": 1}
    assert any(isinstance(e, ToolResultEvent) and e.result == "fast-result" for e in mid.history)
    assert not any(
        isinstance(e, ToolResultEvent) and e.result == "slow-result" for e in mid.history
    )
    assert len([e for e in mid.history if isinstance(e, ModelCallRequestEvent)]) == 1

    # Recover on a fresh run: fast is NOT re-executed, slow finishes, and M2 runs once.
    await runtime.run(session_id="session")

    assert invocations == {"fast": 1, "slow": 2}
    done = await runtime.restore(session_id="session")
    assert done.quiescent
    assert len([e for e in done.history if isinstance(e, ModelCallRequestEvent)]) == 2
    model_results = [e for e in done.history if isinstance(e, ModelResultEvent)]
    assert model_results[-1].content == "recovered"
    assert [e.result for e in provider.requests[1].events if isinstance(e, ToolResultEvent)] == [
        "fast-result",
        "slow-result",
    ]


@pytest.mark.requirement("RUN-014", "RUN-004")
@pytest.mark.mechanism("TurnState")
@pytest.mark.diagram("harness/execution/session-execution.activity:progress")
async def test_parallel_tool_batch_error_priority_beats_version_conflict(make_runtime):
    """Given sibling 0 version conflict and sibling 1 error, then raise sibling 1's error."""
    wrapper_entered = asyncio.Event()
    sibling_failed = asyncio.Event()
    proceed_wrapper = asyncio.Event()

    class _DelayingAround:
        id = "delaying"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            if context.request.arguments == {"key": "first"}:
                wrapper_entered.set()
                await asyncio.wait_for(proceed_wrapper.wait(), timeout=2.0)
            return await call_next()

    async def work(arguments: KeyArguments, context) -> str:
        if arguments.key == "second":
            await asyncio.wait_for(wrapper_entered.wait(), timeout=2.0)
            sibling_failed.set()
            raise RuntimeError("real sibling failure")
        return "first-result"

    extension = Extension(
        id="parallel-priority",
        version="1",
        tools=(
            BoundTool(
                definition=ToolDefinition(
                    name="work",
                    description="Tool work",
                    input_schema=_key_schema(),
                ),
                arguments_type=KeyArguments,
                handler=work,
            ),
        ),
        tool_call=(_DelayingAround(),),
    )
    provider = MockModelProvider(
        responses=[
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(tool_call_id="tc-1", name="work", arguments={"key": "first"}),
                    ModelToolCall(tool_call_id="tc-2", name="work", arguments={"key": "second"}),
                ),
            ),
        ]
    )
    runtime, _ = await make_runtime(
        provider,
        extensions=(extension,),
        config=SessionChoices(max_operations_per_run=8, model=MOCK_MODEL),
    )
    await runtime.submit_message(session_id="session", content="Test error priority")

    run_task = asyncio.create_task(runtime.run(session_id="session"))
    await asyncio.wait_for(sibling_failed.wait(), timeout=2.0)
    # Report an external receipt for sibling 0 so its consume() hits ReceiptPendingError ->
    # SessionVersionConflictError while sibling 1 raises RuntimeError.
    snapshot = await runtime.restore(session_id="session")
    first_call = next(
        call
        for call in snapshot.calls.values()
        if isinstance(call.request, ToolCallRequestEvent)
        and call.request.arguments == {"key": "first"}
    )
    await runtime.submit_tool_result(
        session_id="session",
        call_id=first_call.request.call_id,
        result="external-first",
    )
    proceed_wrapper.set()

    with pytest.raises(RuntimeError, match="real sibling failure"):
        await run_task
