"""Integration and crash-recovery tests for builtin.subagents."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import timedelta

import pytest

from duraagent.harness.domain import (
    ExternalInputEvent,
    ModelResultEvent,
    ModelToolCall,
    SessionChoices,
    ToolCallRequestEvent,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.extensions.api import (
    BoundTool,
    Extension,
    ExtensionRegistry,
    ToolContext,
    ToolDefinition,
)
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.extensions.builtin.retry import RetryConfig, retry
from duraagent.harness.extensions.builtin.subagents import (
    SUBAGENT_COMPLETED_EVENT_NAME,
    SUBAGENT_EVENT_SOURCE,
    SUBAGENT_FAILED_EVENT_NAME,
    SubagentsConfig,
    derive_child_session_id,
    register,
    subagents,
)
from duraagent.harness.runtime import ModelContext, ModelResponse, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from tests._support.spec import spec

type CompleteFn = Callable[[ModelContext, str, str], Awaitable[ModelResponse]]


class RoutingProvider(MockModelProvider):
    """Provider dispatching model calls by session_id for multi-session tests."""

    def __init__(self, handler: CompleteFn) -> None:
        super().__init__([])
        self._handler = handler
        self.calls_by_session: dict[str, list[ModelContext]] = {}

    async def complete(
        self, model_context: ModelContext, *, session_id: str, call_id: str
    ) -> ModelResponse:
        self.requests.append(model_context)
        self.calls_by_session.setdefault(session_id, []).append(model_context)
        return await self._handler(model_context, session_id, call_id)


async def _wait_for(
    predicate: Callable[[], Awaitable[bool]],
    *,
    timeout: float = 15.0,
    interval: float = 0.02,
) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if await predicate():
            return
        await asyncio.sleep(interval)
    raise AssertionError("Timed out waiting for condition")


def _external_inputs(session) -> list[ExternalInputEvent]:
    return [event for event in session.history if isinstance(event, ExternalInputEvent)]


def _last_assistant_text(session) -> str | None:
    results = [event for event in session.history if isinstance(event, ModelResultEvent)]
    return results[-1].content if results else None


@spec(
    given="a parent spawning a child",
    when="child finishes",
    then="external input resumes parent",
)
async def test_parent_spawns_child_receives_durable_external_input_and_resumes(make_runtime):

    async def handler(model_context: ModelContext, session_id: str, call_id: str) -> ModelResponse:
        if session_id == "parent-1":
            ext_events = [e for e in model_context.events if isinstance(e, ExternalInputEvent)]
            if ext_events:
                assert len(ext_events) == 1
                payload = ext_events[0].value
                assert isinstance(payload, dict)
                return ModelResponse(
                    session_id=session_id,
                    call_id=call_id,
                    content=f"Final answer from child: {payload['output']}",
                )
            tool_results = [e for e in model_context.events if isinstance(e, ToolResultEvent)]
            if tool_results:
                return ModelResponse(
                    session_id=session_id,
                    call_id=call_id,
                    content="Waiting for child result.",
                )
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content="Spawning researcher.",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-spawn-1",
                        name="spawn_subagent",
                        arguments={"prompt": "Compute 2+2", "name": "math-worker"},
                    ),
                ),
            )
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            content="4",
        )

    provider = RoutingProvider(handler)
    runtime, _ = await make_runtime(
        provider=provider,
        extensions=(subagents(SubagentsConfig(poll_interval_seconds=0.01)),),
    )

    async with runtime:
        await runtime.submit_message(session_id="parent-1", content="Delegate math work")

        async def parent_done() -> bool:
            session = await runtime.inspect(session_id="parent-1")
            return _last_assistant_text(session) == "Final answer from child: 4"

        await _wait_for(parent_done)
        parent = await runtime.inspect(session_id="parent-1")
        externals = _external_inputs(parent)
        assert len(externals) == 1
        assert externals[0].source == SUBAGENT_EVENT_SOURCE
        assert externals[0].name == SUBAGENT_COMPLETED_EVENT_NAME
        assert isinstance(externals[0].value, dict)
        assert externals[0].value["status"] == "completed"
        assert externals[0].value["output"] == "4"
        assert externals[0].value["name"] == "math-worker"
        child_session_id = externals[0].value["child_session_id"]
        assert isinstance(child_session_id, str)
        child = await runtime.inspect(session_id=child_session_id)
        assert child.metadata["mode"] == "background"


@spec(
    given="a child whose provider fails",
    when="it terminates",
    then="failure input wakes parent",
)
async def test_child_failure_delivers_failure_external_input_to_parent(make_runtime):
    parent_turns = 0

    async def handler(model_context: ModelContext, session_id: str, call_id: str) -> ModelResponse:
        nonlocal parent_turns
        if session_id == "parent-fail":
            parent_turns += 1
            if parent_turns == 1:
                return ModelResponse(
                    session_id=session_id,
                    call_id=call_id,
                    content="Spawning worker.",
                    tool_calls=(
                        ModelToolCall(
                            tool_call_id="tc-fail",
                            name="spawn_subagent",
                            arguments={"prompt": "Do risky work"},
                        ),
                    ),
                )
            if parent_turns == 2:
                return ModelResponse(session_id=session_id, call_id=call_id, content="Spawned.")
            ext_events = [e for e in model_context.events if isinstance(e, ExternalInputEvent)]
            assert len(ext_events) == 1
            payload = ext_events[0].value
            assert isinstance(payload, dict)
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content=f"Handled child failure: {payload['error']}",
            )
        raise RuntimeError("child provider exploded")

    provider = RoutingProvider(handler)
    runtime, _ = await make_runtime(
        provider=provider,
        extensions=(subagents(SubagentsConfig(poll_interval_seconds=0.01)),),
    )

    async with runtime:
        await runtime.submit_message(session_id="parent-fail", content="Run risky task")

        async def parent_handled_failure() -> bool:
            session = await runtime.inspect(session_id="parent-fail")
            text = _last_assistant_text(session)
            return text is not None and text.startswith("Handled child failure:")

        await _wait_for(parent_handled_failure)
        parent = await runtime.inspect(session_id="parent-fail")
        externals = _external_inputs(parent)
        assert len(externals) == 1
        assert externals[0].name == SUBAGENT_FAILED_EVENT_NAME
        assert isinstance(externals[0].value, dict)
        assert externals[0].value["status"] == "failed"
        assert "child provider exploded" in str(externals[0].value["error"])


@spec(
    given="two spawn calls in one turn",
    when="both finish",
    then="parent combines outputs",
)
async def test_parallel_spawn_multiple_children_in_single_turn(make_runtime):
    parent_turns = 0

    async def handler(model_context: ModelContext, session_id: str, call_id: str) -> ModelResponse:
        nonlocal parent_turns
        if session_id == "parent-parallel":
            parent_turns += 1
            if parent_turns == 1:
                return ModelResponse(
                    session_id=session_id,
                    call_id=call_id,
                    content="Spawning two children in parallel.",
                    tool_calls=(
                        ModelToolCall(
                            tool_call_id="tc-p1",
                            name="spawn_subagent",
                            arguments={"prompt": "Task A", "name": "worker-a"},
                        ),
                        ModelToolCall(
                            tool_call_id="tc-p2",
                            name="spawn_subagent",
                            arguments={"prompt": "Task B", "name": "worker-b"},
                        ),
                    ),
                )
            ext_events = [e for e in model_context.events if isinstance(e, ExternalInputEvent)]
            if len(ext_events) < 2:
                return ModelResponse(
                    session_id=session_id,
                    call_id=call_id,
                    content=f"Waiting ({len(ext_events)}/2 done).",
                )
            outputs = sorted(
                str(e.value["output"]) for e in ext_events if isinstance(e.value, dict)
            )
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content=f"Combined: {','.join(outputs)}",
            )
        prompt = next(
            (
                e.content
                for e in model_context.events
                if isinstance(e, UserInputEvent | ModelResultEvent)
            ),
            "",
        )
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            content=f"done:{prompt}",
        )

    provider = RoutingProvider(handler)
    runtime, _ = await make_runtime(
        provider=provider,
        extensions=(subagents(SubagentsConfig(poll_interval_seconds=0.01)),),
    )

    async with runtime:
        await runtime.submit_message(session_id="parent-parallel", content="Run A and B")

        async def both_done() -> bool:
            session = await runtime.inspect(session_id="parent-parallel")
            return _last_assistant_text(session) == "Combined: done:Task A,done:Task B"

        await _wait_for(both_done)
        sessions = await runtime.store.list_sessions()
        assert len(sessions) == 3


@spec(
    given="a crash before parent ToolResultEvent",
    when="recovered",
    then="child is not duplicated",
)
async def test_crash_after_child_creation_before_parent_tool_result_does_not_duplicate(
    make_runtime, make_store, store_proxy
):
    store = make_store()
    crash_once = True

    class CrashingStore(store_proxy):
        async def append(self, **kwargs):
            nonlocal crash_once
            events = kwargs["events"]
            if (
                crash_once
                and kwargs["session_id"] == "parent-crash-spawn"
                and any(isinstance(e, ToolResultEvent) for e in events)
            ):
                crash_once = False
                raise RuntimeError("simulated crash before parent ToolResultEvent commit")
            return await self.store.append(**kwargs)

    crashing_store = CrashingStore(store)

    async def handler(model_context: ModelContext, session_id: str, call_id: str) -> ModelResponse:
        if session_id == "parent-crash-spawn":
            ext_events = [e for e in model_context.events if isinstance(e, ExternalInputEvent)]
            if ext_events:
                return ModelResponse(
                    session_id=session_id,
                    call_id=call_id,
                    content=f"Recovered final: {ext_events[0].value['output']}",  # type: ignore[index]
                )
            tool_results = [e for e in model_context.events if isinstance(e, ToolResultEvent)]
            if tool_results:
                return ModelResponse(session_id=session_id, call_id=call_id, content="Waiting.")
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content="Spawning.",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-crash",
                        name="spawn_subagent",
                        arguments={"prompt": "Idempotent work"},
                    ),
                ),
            )
        return ModelResponse(session_id=session_id, call_id=call_id, content="idempotent-ok")

    # First runtime crashes right before committing parent's ToolResultEvent.
    runtime1, _ = await make_runtime(
        store=crashing_store,
        provider=RoutingProvider(handler),
        extensions=(subagents(SubagentsConfig(poll_interval_seconds=0.01)),),
    )
    async with runtime1:
        await runtime1.submit_message(session_id="parent-crash-spawn", content="Start")
        with pytest.raises(RuntimeError, match="simulated crash"):
            await runtime1.wait_idle(session_id="parent-crash-spawn")

    # Child session was created before the crash; parent has no ToolResultEvent yet.
    sessions_after_crash = await store.list_sessions()
    assert len(sessions_after_crash) == 2

    # Second runtime recovers on the same durable store without duplicating the child.
    runtime2, _ = await make_runtime(
        store=store,
        provider=RoutingProvider(handler),
        extensions=(subagents(SubagentsConfig(poll_interval_seconds=0.01)),),
    )
    async with runtime2:
        await runtime2.activate(session_id="parent-crash-spawn")

        async def recovered() -> bool:
            session = await runtime2.inspect(session_id="parent-crash-spawn")
            return _last_assistant_text(session) == "Recovered final: idempotent-ok"

        await _wait_for(recovered)
        sessions_after_recovery = await store.list_sessions()
        assert sessions_after_recovery == sessions_after_crash

        parent = await runtime2.inspect(session_id="parent-crash-spawn")
        spawn_call = next(
            e
            for e in parent.history
            if isinstance(e, ToolCallRequestEvent) and e.name == "spawn_subagent"
        )
        expected_child = derive_child_session_id("parent-crash-spawn", spawn_call.call_id)
        assert expected_child in sessions_after_recovery
        assert len(_external_inputs(parent)) == 1


@spec(
    given="a crash while child runs",
    when="restarted repeatedly",
    then="outcome delivers once",
)
async def test_crash_while_child_running_recovers_and_delivers_once(make_runtime, make_store):
    store = make_store()
    child_started = asyncio.Event()
    block_child = asyncio.Event()

    async def handler_run1(
        model_context: ModelContext, session_id: str, call_id: str
    ) -> ModelResponse:
        if session_id == "parent-mid-crash":
            tool_results = [e for e in model_context.events if isinstance(e, ToolResultEvent)]
            if tool_results:
                return ModelResponse(session_id=session_id, call_id=call_id, content="Spawned.")
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content="Spawning slow child.",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-slow",
                        name="spawn_subagent",
                        arguments={"prompt": "Slow task"},
                    ),
                ),
            )
        child_started.set()
        await block_child.wait()
        return ModelResponse(session_id=session_id, call_id=call_id, content="unreachable")

    runtime1, _ = await make_runtime(
        store=store,
        provider=RoutingProvider(handler_run1),
        extensions=(subagents(SubagentsConfig(poll_interval_seconds=0.01)),),
    )
    async with runtime1:
        await runtime1.submit_message(session_id="parent-mid-crash", content="Go")
        await asyncio.wait_for(child_started.wait(), timeout=5.0)
        await runtime1.wait_idle(session_id="parent-mid-crash")
    # Exiting runtime1 simulates a crash while child is still executing.

    async def handler_run2(
        model_context: ModelContext, session_id: str, call_id: str
    ) -> ModelResponse:
        if session_id == "parent-mid-crash":
            ext_events = [e for e in model_context.events if isinstance(e, ExternalInputEvent)]
            assert len(ext_events) == 1
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content=f"Resumed with: {ext_events[0].value['output']}",  # type: ignore[index]
            )
        return ModelResponse(session_id=session_id, call_id=call_id, content="finished-after-crash")

    runtime2, _ = await make_runtime(
        store=store,
        provider=RoutingProvider(handler_run2),
        extensions=(subagents(SubagentsConfig(poll_interval_seconds=0.01)),),
    )
    async with runtime2:

        async def parent_resumed() -> bool:
            session = await runtime2.inspect(session_id="parent-mid-crash")
            return _last_assistant_text(session) == "Resumed with: finished-after-crash"

        await _wait_for(parent_resumed)
        parent = await runtime2.inspect(session_id="parent-mid-crash")
        assert len(_external_inputs(parent)) == 1

    # Third restart must NOT re-deliver the already delivered outcome.
    runtime3, _ = await make_runtime(
        store=store,
        provider=RoutingProvider(handler_run2),
        extensions=(subagents(SubagentsConfig(poll_interval_seconds=0.01)),),
    )
    async with runtime3:
        await asyncio.sleep(0.1)
        parent_after = await runtime3.inspect(session_id="parent-mid-crash")
        assert len(_external_inputs(parent_after)) == 1


@spec(
    given="max_depth=1 with approval",
    when="child spawns grandchild",
    then="depth limit rejects",
)
async def test_depth_limit_and_tool_approval_synergy(make_runtime):

    async def handler(model_context: ModelContext, session_id: str, call_id: str) -> ModelResponse:
        if session_id == "root-depth":
            ext_events = [e for e in model_context.events if isinstance(e, ExternalInputEvent)]
            if ext_events:
                payload = ext_events[0].value
                assert isinstance(payload, dict)
                return ModelResponse(
                    session_id=session_id,
                    call_id=call_id,
                    content=f"Root saw child {payload['status']}: {payload['output']}",
                )
            tool_results = [e for e in model_context.events if isinstance(e, ToolResultEvent)]
            if tool_results:
                return ModelResponse(session_id=session_id, call_id=call_id, content="Child up.")
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content="Spawn depth 1.",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-d1",
                        name="spawn_subagent",
                        arguments={"prompt": "Try to spawn grandchild"},
                    ),
                ),
            )
        # Child at depth 1 tries to spawn depth 2 (which exceeds max_depth=1).
        tool_results = [e for e in model_context.events if isinstance(e, ToolResultEvent)]
        if tool_results:
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content=f"Grandchild rejected: {tool_results[0].outcome}",
            )
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            content="Trying grandchild.",
            tool_calls=(
                ModelToolCall(
                    tool_call_id="tc-d2",
                    name="spawn_subagent",
                    arguments={"prompt": "Should fail depth check"},
                ),
            ),
        )

    runtime, _ = await make_runtime(
        provider=RoutingProvider(handler),
        extensions=(
            builtin(require_approval=("spawn_subagent",)),
            subagents(SubagentsConfig(max_depth=1, poll_interval_seconds=0.01)),
        ),
    )

    async with runtime:
        await runtime.submit_message(session_id="root-depth", content="Go")

        async def awaiting_approval() -> bool:
            session = await runtime.inspect(session_id="root-depth")
            return any(
                c.request.name == "inquire" and not c.finished
                for c in session.calls.values()
                if isinstance(c.request, ToolCallRequestEvent)
            )

        await _wait_for(awaiting_approval)
        session = await runtime.inspect(session_id="root-depth")
        inquire_call = next(
            c
            for c in session.calls.values()
            if isinstance(c.request, ToolCallRequestEvent)
            and c.request.name == "inquire"
            and not c.finished
        )
        await runtime.submit_tool_result(
            session_id="root-depth",
            call_id=inquire_call.request.call_id,
            result={"answer": True},
        )

        # Child also triggers approval for its attempted grandchild spawn; approve it so the
        # handler executes and enforces max_depth=1.
        async def child_awaiting_approval() -> bool:
            for sid in await runtime.store.list_sessions():
                if sid == "root-depth":
                    continue
                child = await runtime.inspect(session_id=sid)
                if any(
                    c.request.name == "inquire" and not c.finished
                    for c in child.calls.values()
                    if isinstance(c.request, ToolCallRequestEvent)
                ):
                    return True
            return False

        await _wait_for(child_awaiting_approval)
        child_id = next(sid for sid in await runtime.store.list_sessions() if sid != "root-depth")
        child_session = await runtime.inspect(session_id=child_id)
        child_inquire = next(
            c
            for c in child_session.calls.values()
            if isinstance(c.request, ToolCallRequestEvent)
            and c.request.name == "inquire"
            and not c.finished
        )
        await runtime.submit_tool_result(
            session_id=child_id,
            call_id=child_inquire.request.call_id,
            result={"answer": True},
        )

        async def root_finished() -> bool:
            s = await runtime.inspect(session_id="root-depth")
            return (
                _last_assistant_text(s) == "Root saw child completed: Grandchild rejected: failed"
            )

        await _wait_for(root_finished)
        root = await runtime.inspect(session_id="root-depth")
        externals = _external_inputs(root)
        assert len(externals) == 1
        assert externals[0].name == SUBAGENT_COMPLETED_EVENT_NAME
        # Only root + depth-1 child exist; no grandchild was created.
        assert len(await runtime.store.list_sessions()) == 2


@spec(
    given="a watcher via registry extension",
    when="runtime closes",
    then="no tasks leak",
)
async def test_registry_extension_and_close_cleans_up_watchers(make_store):
    child_blocked = asyncio.Event()
    never_release = asyncio.Event()

    async def handler(model_context: ModelContext, session_id: str, call_id: str) -> ModelResponse:
        if session_id == "parent-stop":
            tool_results = [e for e in model_context.events if isinstance(e, ToolResultEvent)]
            if tool_results:
                return ModelResponse(session_id=session_id, call_id=call_id, content="Spawned.")
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content="Spawning.",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-stop",
                        name="spawn_subagent",
                        arguments={"prompt": "Hang forever"},
                    ),
                ),
            )
        child_blocked.set()
        await never_release.wait()
        return ModelResponse(session_id=session_id, call_id=call_id, content="never")

    store = make_store()
    registry = ExtensionRegistry()
    spec = register(registry)
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(RoutingProvider(handler).extension(),),
        extension_specs=(spec,),
        extension_registry=registry,
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()

    before_tasks = set(asyncio.all_tasks())
    async with runtime:
        await runtime.submit_message(session_id="parent-stop", content="Start")
        await asyncio.wait_for(child_blocked.wait(), timeout=5.0)
        await runtime.wait_idle(session_id="parent-stop")

    # Allow cancelled tasks to finalize and verify no watcher/recovery tasks leaked.
    await asyncio.sleep(0)
    remaining = set(asyncio.all_tasks()) - before_tasks
    assert not remaining, f"Leaked background tasks after Runtime.close(): {remaining}"


@spec(
    given="a parent Session with spawned subagents",
    when="extension status and list tools are called",
    then="return each child's status and full child listing",
)
async def test_get_subagent_status_and_list_subagents(make_runtime):
    child_id_seen: list[str] = []

    async def handler(model_context: ModelContext, session_id: str, call_id: str) -> ModelResponse:
        if session_id == "parent-inspect":
            tool_results = [e for e in model_context.events if isinstance(e, ToolResultEvent)]
            ext_events = [e for e in model_context.events if isinstance(e, ExternalInputEvent)]
            if len(tool_results) == 0:
                return ModelResponse(
                    session_id=session_id,
                    call_id=call_id,
                    content="Spawning worker.",
                    tool_calls=(
                        ModelToolCall(
                            tool_call_id="tc-inspect-spawn",
                            name="spawn_subagent",
                            arguments={"prompt": "Say hello", "name": "greeter"},
                        ),
                    ),
                )
            if len(tool_results) == 1:
                spawn_payload = tool_results[0].result
                assert isinstance(spawn_payload, dict)
                child_id_seen.append(str(spawn_payload["child_session_id"]))
                if not ext_events:
                    return ModelResponse(
                        session_id=session_id,
                        call_id=call_id,
                        content="Waiting for greeter.",
                    )
            if len(tool_results) == 1 and ext_events:
                return ModelResponse(
                    session_id=session_id,
                    call_id=call_id,
                    content="Checking status and listing subagents.",
                    tool_calls=(
                        ModelToolCall(
                            tool_call_id="tc-status",
                            name="get_subagent_status",
                            arguments={"child_session_id": child_id_seen[0]},
                        ),
                        ModelToolCall(
                            tool_call_id="tc-list",
                            name="list_subagents",
                            arguments={},
                        ),
                    ),
                )
            status_result = next(
                r.result
                for r in tool_results
                if isinstance(r.result, dict)
                and "child_session_id" in r.result
                and r is not tool_results[0]
            )
            list_result = next(
                r.result
                for r in tool_results
                if isinstance(r.result, dict) and "subagents" in r.result
            )
            assert isinstance(status_result, dict)
            assert isinstance(list_result, dict)
            listed = list_result["subagents"]
            assert isinstance(listed, list)
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content=(
                    f"status={status_result['status']} "
                    f"output={status_result['output']} "
                    f"count={len(listed)}"
                ),
            )
        return ModelResponse(session_id=session_id, call_id=call_id, content="hello-world")

    runtime, _ = await make_runtime(
        provider=RoutingProvider(handler),
        extensions=(subagents(SubagentsConfig(poll_interval_seconds=0.01)),),
    )

    async with runtime:
        await runtime.submit_message(session_id="parent-inspect", content="Spawn and inspect")

        async def done() -> bool:
            session = await runtime.inspect(session_id="parent-inspect")
            return _last_assistant_text(session) == "status=completed output=hello-world count=1"

        await _wait_for(done)


@spec(
    given="a child subagent hitting a transient error recovered via scheduled retry",
    when="the child finishes",
    then="deliver subagent.completed without emitting a premature subagent.failed",
)
async def test_child_transient_error_recovered_via_retry_delivers_completed(
    make_runtime, storage_clock
):
    child_attempts = 0
    first_attempt_failed = asyncio.Event()

    async def handler(model_context: ModelContext, session_id: str, call_id: str) -> ModelResponse:
        nonlocal child_attempts
        if session_id == "parent-retry":
            ext_events = [e for e in model_context.events if isinstance(e, ExternalInputEvent)]
            if ext_events:
                payload = ext_events[0].value
                assert isinstance(payload, dict)
                return ModelResponse(
                    session_id=session_id,
                    call_id=call_id,
                    content=f"Parent got {payload['status']}: {payload['output']}",
                )
            tool_results = [e for e in model_context.events if isinstance(e, ToolResultEvent)]
            if tool_results:
                return ModelResponse(session_id=session_id, call_id=call_id, content="Waiting.")
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content="Spawning flaky child.",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-retry",
                        name="spawn_subagent",
                        arguments={"prompt": "Transient work"},
                    ),
                ),
            )
        child_attempts += 1
        if child_attempts == 1:
            first_attempt_failed.set()
            raise TimeoutError("transient provider timeout")
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            content="recovered-after-retry",
        )

    runtime, _ = await make_runtime(
        provider=RoutingProvider(handler),
        extensions=(
            retry(
                RetryConfig(
                    max_attempts=3,
                    initial_delay_seconds=1.0,
                    max_delay_seconds=5.0,
                )
            ),
            subagents(SubagentsConfig(poll_interval_seconds=0.01)),
        ),
    )

    async with runtime:
        await runtime.submit_message(session_id="parent-retry", content="Run flaky child")
        await asyncio.wait_for(first_attempt_failed.wait(), timeout=5.0)
        await runtime.wait_idle(session_id="parent-retry")
        # Give the watcher several poll cycles while retry is pending; it must NOT emit failed.
        await asyncio.sleep(0.1)
        parent_before_retry = await runtime.inspect(session_id="parent-retry")
        assert _external_inputs(parent_before_retry) == []

        # Advance the storage clock past initial_delay_seconds so Runtime._activate_ready() retries.
        storage_clock.current += timedelta(seconds=2)

        async def done() -> bool:
            session = await runtime.inspect(session_id="parent-retry")
            return _last_assistant_text(session) == "Parent got completed: recovered-after-retry"

        await _wait_for(done)
        parent = await runtime.inspect(session_id="parent-retry")
        externals = _external_inputs(parent)
        assert len(externals) == 1
        assert externals[0].name == SUBAGENT_COMPLETED_EVENT_NAME
        assert child_attempts == 2


@dataclass(frozen=True)
class _FailingToolArgs:
    reason: str


@spec(
    given="a child subagent encountering a recoverable tool error handled by its LLM",
    when="the child finishes",
    then="deliver subagent.completed to the parent",
)
async def test_child_recoverable_tool_error_delivers_completed(make_runtime):

    async def boom_tool(arguments: _FailingToolArgs, context: ToolContext) -> str:
        raise RuntimeError(arguments.reason)

    boom_ext = Extension(
        id="test.boom",
        version="1",
        tools=(
            BoundTool(
                definition=ToolDefinition(
                    name="boom",
                    description="Always fails.",
                    input_schema={
                        "type": "object",
                        "properties": {"reason": {"type": "string"}},
                        "required": ["reason"],
                        "additionalProperties": False,
                    },
                ),
                arguments_type=_FailingToolArgs,
                handler=boom_tool,
            ),
        ),
    )

    async def handler(model_context: ModelContext, session_id: str, call_id: str) -> ModelResponse:
        if session_id == "parent-tool-err":
            ext_events = [e for e in model_context.events if isinstance(e, ExternalInputEvent)]
            if ext_events:
                payload = ext_events[0].value
                assert isinstance(payload, dict)
                return ModelResponse(
                    session_id=session_id,
                    call_id=call_id,
                    content=f"Parent got {payload['status']}: {payload['output']}",
                )
            tool_results = [e for e in model_context.events if isinstance(e, ToolResultEvent)]
            if tool_results:
                return ModelResponse(session_id=session_id, call_id=call_id, content="Waiting.")
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content="Spawning child.",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-tool-err",
                        name="spawn_subagent",
                        arguments={"prompt": "Call boom and recover"},
                    ),
                ),
            )
        tool_results = [e for e in model_context.events if isinstance(e, ToolResultEvent)]
        if tool_results:
            return ModelResponse(
                session_id=session_id,
                call_id=call_id,
                content=f"Recovered from tool {tool_results[0].outcome}",
            )
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            content="Calling boom.",
            tool_calls=(
                ModelToolCall(
                    tool_call_id="tc-boom",
                    name="boom",
                    arguments={"reason": "bad input"},
                ),
            ),
        )

    runtime, _ = await make_runtime(
        provider=RoutingProvider(handler),
        extensions=(
            boom_ext,
            subagents(SubagentsConfig(poll_interval_seconds=0.01)),
        ),
    )

    async with runtime:
        await runtime.submit_message(session_id="parent-tool-err", content="Start")

        async def done() -> bool:
            session = await runtime.inspect(session_id="parent-tool-err")
            return (
                _last_assistant_text(session) == "Parent got completed: Recovered from tool failed"
            )

        await _wait_for(done)
        parent = await runtime.inspect(session_id="parent-tool-err")
        externals = _external_inputs(parent)
        assert len(externals) == 1
        assert externals[0].name == SUBAGENT_COMPLETED_EVENT_NAME
