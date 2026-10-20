import asyncio
from dataclasses import replace

import pytest
from execution_helpers import model_call_request, model_result, tool_call_request, wait_for_child
from pydantic import BaseModel, ConfigDict

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.execution import CallContext, Continue, Reject
from dura_agent.core.session.agent_session import AgentSession
from dura_agent.core.session.events import (
    CallAwaitingEvent,
    CallRequestedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
)
from dura_agent.core.session.models import AgentSessionConfig, ModelSettings
from dura_agent.core.tools import BoundTool, ToolCall, ToolDispatch
from dura_agent.core.tools.function import FunctionTool
from dura_agent.extensions import Extension
from dura_agent.extensions.builtin.hitl import (
    ApprovalConfig,
    HitlConfig,
    InputConfig,
    hitl_extension,
)
from dura_agent.extensions.contracts import CallContributions
from dura_agent.runtime.model_context import project_model_events


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Provider:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    async def complete(self, context: CallContext):
        request = context.model_request
        assert request is not None
        self.requests.append(request)
        return next(self.responses).model_copy(
            update={
                "session_id": context.session_id,
                "operation_id": context.operation.operation_id,
            }
        )


def assemble(store, calls, *responses, extra=(), config=None, provider=None):
    def effect(arguments: Arguments):
        calls.append("effect")
        return "done"

    return create_runtime(
        store=store,
        tool_executions=store,
        provider=provider if provider is not None else Provider(*responses),
        extensions=(
            Extension(
                id="tools",
                version="1",
                tools=(
                    BoundTool.from_tool(
                        FunctionTool(
                            name="effect",
                            description="Perform an effect",
                            arguments_type=Arguments,
                            function=effect,
                        )
                    ),
                ),
            ),
            hitl_extension(
                config or HitlConfig(approval=ApprovalConfig(approval_tools=["effect"]))
            ),
            *extra,
        ),
    )


def call():
    return model_result(
        content="", tool_calls=(ToolCall(tool_call_id="effect", name="effect", arguments={}),)
    )


async def pending(runtime, session_id="session"):
    session = await runtime.restore(session_id=session_id)
    active = session.active_operation
    assert active is not None and active.waiting is not None
    return active.waiting


async def answer(runtime, request, approved=True):
    return await runtime.submit_tool_result(
        session_id=request.session_id,
        request_id=request.request.request_id,
        tool_call_id=request.tool_call_id,
        result={"approved": approved},
    )


@pytest.mark.parametrize("approved", [True, False])
async def test_permission_is_a_child_tool_result_for_the_same_session(tmp_path, approved):
    database = tmp_path / "runtime.db"
    calls = []
    runtime = assemble(SqliteRuntimeStore(database), calls, call())
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    request = await pending(runtime)
    assert request.tool_name == "ask_user" and request.operation_id != "effect"
    session = await runtime.restore(session_id="session")
    child = session.operations[request.operation_id]
    assert child.requested.parent_event_id == session.operations["effect"].requested.event_id
    assert session.parent_request(child.requested) == session.operations["effect"].requested
    assert child.requested.source_id == "hitl.approval"
    assert child.requested.child_key == "permission"
    assert session.operations["effect"].dispatch is None
    assert not calls
    assert not any(event.event_type.startswith("approval_") for event in session.history)
    waiting_index = session.next_event_index
    await runtime.run(session_id="session")
    assert (await runtime.restore(session_id="session")).next_event_index == waiting_index
    with pytest.raises(ValueError, match="active operation"):
        session.apply(
            *(
                ToolCallDispatchedEvent(
                    session_id="session",
                    tool_call_id="effect",
                    tool_name="effect",
                    tool_version="1",
                    operation_fingerprint=session.operations["effect"].requested.fingerprint,
                    request=ToolDispatch(arguments={}),
                ),
            )
        )

    runtime = assemble(SqliteRuntimeStore(database), calls, model_result(content="Done"))
    assert (await answer(runtime, request, approved)).created
    assert not (await answer(runtime, request, approved)).created
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert calls == (["effect"] if approved else [])
    session = await runtime.restore(session_id="session")
    events = project_model_events(session)
    results = [event for event in events if isinstance(event, ToolCallFinishedEvent)]
    assert len(results) == 1 and results[0].tool_call_id == "effect"
    assert results[0].outcome == ("succeeded" if approved else "failed")
    assert session.scheduler.parents == [] and session.scheduler.pending_tools == 0
    child_result = session.operations[request.operation_id].result
    assert child_result.outcome == "succeeded"
    assert child_result.result == {"approved": approved}
    assert not (await answer(runtime, request, approved)).created
    assert not any(event.event_type == "operation_resumed" for event in session.history)
    assert session.extension_events == []
    parent = session.operations["effect"]
    completed_index = next(
        index
        for index, event in enumerate(session.history)
        if event == session.operations[request.operation_id].result
    )
    resumed = AgentSession.from_history(session.history[: completed_index + 1])
    assert resumed.active_operation.requested.operation_id == "effect"
    assert resumed.active_operation.waiting_on is None
    assert resumed.scheduler.parents == []
    if not approved:
        assert parent.dispatch is None
        assert parent.failure is None
        assert parent.tool_result.request_id is None
    assert (
        len([state for state in session.operations.values() if state.requested.parent_event_id])
        == 1
    )
    flow = [
        (event.event_type, event.operation_id)
        for event in session.history
        if (
            isinstance(event, CallRequestedEvent | CallAwaitingEvent)
            and event.operation_id == "effect"
        )
        or (
            isinstance(event, ToolCallDispatchedEvent | ToolCallFinishedEvent)
            and event.operation_id in ("effect", request.operation_id)
        )
    ]
    assert flow == [
        ("tool_call_requested", "effect"),
        ("tool_call_awaiting", "effect"),
        ("tool_call_dispatched", request.operation_id),
        ("tool_call_finished", request.operation_id),
        *([("tool_call_dispatched", "effect")] if approved else []),
        ("tool_call_finished", "effect"),
    ]


async def test_permission_child_cannot_be_replayed_against_changed_parent_input(tmp_path):
    runtime = assemble(SqliteRuntimeStore(tmp_path / "runtime.db"), [], call())
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    changed_history = []
    for event in session.history:
        if isinstance(event, CallRequestedEvent) and event.operation_id == "effect":
            event = event.model_copy(update={"arguments": {"target": "another"}})
        changed_history.append(event)
    with pytest.raises(ValueError, match="different operation input"):
        AgentSession.from_history(changed_history)
    assert session.extension_events == []


@pytest.mark.parametrize(
    "stage",
    [
        "before_child",
        "after_child",
        "before_child_completed",
        "child_completed",
        "parent_dispatched",
    ],
)
async def test_permission_recovers_at_every_continuation_boundary(tmp_path, stage):
    class InterruptedStore(SqliteRuntimeStore):
        interrupted = False

        async def append(self, **kwargs):
            events = kwargs["events"]
            hit = any(
                isinstance(e, CallRequestedEvent) and e.parent_event_id is not None
                if stage in ("before_child", "after_child")
                else isinstance(e, ToolCallFinishedEvent)
                and e.operation_id != "effect"
                and e.operation_id != root_model
                if stage in ("before_child_completed", "child_completed")
                else isinstance(e, ToolCallDispatchedEvent) and e.operation_id == "effect"
                for e in events
            )
            if (
                hit
                and not self.interrupted
                and stage
                in (
                    "before_child",
                    "before_child_completed",
                )
            ):
                self.interrupted = True
                raise asyncio.CancelledError
            result = await super().append(**kwargs)
            if hit and not self.interrupted:
                self.interrupted = True
                raise asyncio.CancelledError
            return result

    root_model = None
    database = tmp_path / "runtime.db"
    store = InterruptedStore(database)
    calls = []
    runtime = assemble(store, calls, call())
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    if stage in ("before_child", "after_child"):
        with pytest.raises(asyncio.CancelledError):
            await runtime.run(session_id="session")
    else:
        # Identify the model attempt before installing the child-completion interruption.
        store.interrupted = True
        await runtime.run(session_id="session")
        session = await runtime.restore(session_id="session")
        root_model = next(
            s.requested.operation_id
            for s in session.operations.values()
            if s.requested.kind == "model"
        )
        store.interrupted = False
        await answer(runtime, await pending(runtime))
        with pytest.raises(asyncio.CancelledError):
            await runtime.run(session_id="session")
    runtime = assemble(SqliteRuntimeStore(database), calls, model_result(content="Done"))
    session = await runtime.restore(session_id="session")
    if stage == "before_child_completed":
        assert (
            session.active_operation.requested.parent_event_id
            == session.operations["effect"].requested.event_id
        )
        assert session.active_operation.result is None
        assert session.active_operation.failure is None
        assert (
            await runtime._store.read_response(
                session_id="session",
                request_id=session.active_operation.waiting.request.request_id,
            )
            is not None
        )
        assert session.operations["effect"].waiting_on is not None
    elif stage == "child_completed":
        assert session.active_operation.requested.operation_id == "effect"
        assert session.active_operation.waiting_on is None
        assert session.scheduler.parents == []
    await runtime._store.rebuild_scheduling_projection()
    await runtime.run_ready()
    active = (await runtime.restore(session_id="session")).active_operation
    if active is not None:
        assert active.waiting is not None
        await answer(runtime, active.waiting)
        await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert calls == ["effect"]
    session = await runtime.restore(session_id="session")
    children = [s for s in session.operations.values() if s.requested.parent_event_id]
    assert len(children) == 1
    assert children[0].finished
    assert session.operations["effect"].waiting_on is None
    await runtime._store.rebuild_scheduling_projection()
    assert not await runtime._store.ready_sessions()


async def test_display_in_parent_does_not_change_request_ownership(tmp_path):
    runtime = assemble(
        SqliteRuntimeStore(tmp_path / "runtime.db"), [], call(), model_result(content="Done")
    )
    await runtime.initialize()
    await runtime.create_session(session_id="parent")
    await runtime.submit_message(session_id="background", content="Work")
    await runtime.run(session_id="background")
    request = await pending(runtime, "background")
    with pytest.raises(LookupError, match="unknown request"):
        await runtime.submit_tool_result(
            session_id="parent",
            request_id=request.request.request_id,
            tool_call_id=request.tool_call_id,
            result={"approved": True},
        )
    await answer(runtime, request)
    await runtime.run(session_id="background")
    assert (await runtime.restore(session_id="background")).next_operation() is None
    assert len(await runtime.history(session_id="parent")) == 1


async def test_consumer_can_derive_and_resume_an_ordinary_child(tmp_path):
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = assemble(
        store, [], call(), model_result(content="Done"), config=HitlConfig(input=InputConfig())
    )
    original = runtime._operation_handler
    received = []

    async def consume(event, context):
        if event.tool_name != "effect":
            return await original.consume_tool_call(event, context)
        child = context.child("question")
        if child is None:
            return wait_for_child(
                key="question",
                operation=tool_call_request(
                    session_id=context.call.session_id,
                    name="ask_user",
                    arguments={"prompt": "What value?"},
                ),
            )
        received.append(child.result.result)
        return ToolCallFinishedEvent(
            session_id=event.session_id,
            tool_call_id=event.tool_call_id,
            request_id=event.request.request_id,
            result=child.result.result,
            outcome="succeeded",
        )

    runtime._operation_handler = replace(original, consume_tool_call=consume)
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    request = await pending(runtime)
    await runtime.submit_tool_result(
        session_id=request.session_id,
        tool_call_id=request.tool_call_id,
        request_id=request.request.request_id,
        result="answer",
    )
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert received == ["answer"]


async def test_nested_and_sequential_dependencies_return_only_to_their_callers(tmp_path):
    steps = []

    class Dependencies:
        id, version, binding, phases = "dependencies", "1", {}, ("before",)

        async def intercept(self, context):
            if context.operation.name == "effect":
                for key in ("first", "second"):
                    child = context.child(key)
                    if child is None:
                        return wait_for_child(
                            key=key,
                            operation=tool_call_request(
                                session_id=context.session_id, name="lookup"
                            ),
                        )
                    assert child.result.result == "found"
                    steps.append(key)
            elif context.operation.name == "lookup" and context.child("input") is None:
                return wait_for_child(
                    key="input",
                    operation=tool_call_request(
                        session_id=context.session_id,
                        name="ask_user",
                        arguments={"prompt": "Lookup key?"},
                    ),
                )
            return Continue()

    lookup = BoundTool.from_tool(
        FunctionTool(
            name="lookup",
            description="Lookup",
            arguments_type=Arguments,
            function=lambda args: "found",
        )
    )
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    calls = []
    runtime = assemble(
        store,
        calls,
        call(),
        model_result(content="Done"),
        config=HitlConfig(input=InputConfig()),
        extra=(
            Extension(
                id="dependencies",
                version="1",
                tools=(lookup,),
                tool_call=CallContributions(interceptors=(Dependencies(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    for _ in range(2):
        await runtime.run(session_id="session")
        session = await runtime.restore(session_id="session")
        assert len(session.scheduler.parents) == 2
        await store.rebuild_scheduling_projection()
        assert not await store.ready_sessions()
        request = await pending(runtime)
        await runtime.submit_tool_result(
            session_id="session",
            tool_call_id=request.tool_call_id,
            request_id=request.request.request_id,
            result="key",
        )
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert calls == ["effect"] and steps == ["first", "first", "second"]
    session = await runtime.restore(session_id="session")
    assert len([s for s in session.operations.values() if s.requested.parent_event_id]) == 4
    assert [
        event.tool_call_id
        for event in project_model_events(session)
        if isinstance(event, ToolCallFinishedEvent)
    ] == ["effect"]


@pytest.mark.parametrize("failure", ["unknown", "settlement"])
async def test_parent_waits_for_child_finished_result(tmp_path, failure):
    class Settlement:
        id, version, binding, phases = "settlement", "1", {}, ("after",)

        async def intercept(self, context):
            if context.parent is not None:
                raise RuntimeError("child settlement unavailable")
            return Continue()

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    calls = []
    runtime = assemble(
        store,
        calls,
        call(),
        model_result(content="Done"),
        extra=(
            Extension(
                id="settlement",
                version="1",
                tool_call=CallContributions(interceptors=(Settlement(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    request = await pending(runtime)
    await runtime.submit_tool_result(
        session_id="session",
        request_id=request.request.request_id,
        tool_call_id=request.tool_call_id,
        outcome="unknown" if failure == "unknown" else "succeeded",
        result={"approved": True},
    )
    if failure == "settlement":
        with pytest.raises(RuntimeError, match="child settlement unavailable"):
            await runtime.run(session_id="session")
    else:
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    assert session.active_operation.blocked and not calls
    assert session.operations["effect"].dispatch is None
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).history == session.history
    assert not any(
        isinstance(event, ToolCallFinishedEvent) for event in project_model_events(session)
    )
    await runtime.resolve_operation(
        session_id="session",
        operation_id=request.operation_id,
        outcome="succeeded",
        result={"approved": True},
    )
    session = await runtime.restore(session_id="session")
    assert session.active_operation.requested.operation_id == "effect"
    assert session.active_operation.waiting_on is None
    assert session.scheduler.pending_tools == 1 and not session.scheduler.model_pending
    finished_index = next(
        index
        for index, event in enumerate(session.history)
        if isinstance(event, ToolCallFinishedEvent) and event.operation_id == request.operation_id
    )
    resolving = AgentSession.from_history(session.history[:finished_index])
    assert resolving.active_operation.requested.operation_id == request.operation_id
    assert resolving.active_operation.blocked
    assert not resolving.active_operation.finished
    assert resolving.operations["effect"].waiting_on is not None
    resolving = resolving.apply(session.history[finished_index])
    assert resolving.active_operation.requested.operation_id == "effect"
    assert resolving.active_operation.waiting_on is None
    assert not any(event.event_type.endswith("_resolved") for event in session.history)
    await store.rebuild_scheduling_projection()
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert calls == ["effect"]


async def test_other_policy_can_reject_a_permission_child(tmp_path):
    class DenyQuestions:
        id, version, binding, phases = "deny_questions", "1", {}, ("before",)

        async def intercept(self, context):
            return (
                Reject(reason="Questions disabled")
                if context.operation.name == "ask_user"
                else Continue()
            )

    calls = []
    runtime = assemble(
        SqliteRuntimeStore(tmp_path / "runtime.db"),
        calls,
        call(),
        model_result(content="Done"),
        extra=(
            Extension(
                id="deny", version="1", tool_call=CallContributions(interceptors=(DenyQuestions(),))
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert not calls
    assert not any(
        isinstance(e.event, ToolCallDispatchedEvent)
        for e in await runtime.history(session_id="session")
    )


async def test_recursive_interceptor_dependency_fails_without_bypassing_policy(tmp_path):
    class Recursive:
        id, version, binding, phases = "recursive", "1", {}, ("before",)

        async def intercept(self, context):
            return wait_for_child(
                key="again",
                operation=tool_call_request(
                    session_id=context.session_id, name="ask_user", arguments={"prompt": "Again?"}
                ),
            )

    effects = []
    runtime = assemble(
        SqliteRuntimeStore(tmp_path / "runtime.db"),
        effects,
        call(),
        model_result(content="Stopped"),
        config=HitlConfig(input=InputConfig()),
        extra=(
            Extension(
                id="recursive",
                version="1",
                tool_call=CallContributions(interceptors=(Recursive(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(ValueError, match="recursive interceptor"):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    parent = session.active_operation
    assert parent.requested.operation_id == "effect"
    assert parent.waiting_on is None and not session.scheduler.parents
    (request,) = parent.children
    child = session.operations[request.operation_id]
    assert child.finished and child.outcome == "failed"
    assert child.dispatch is None
    with pytest.raises(ValueError, match="child call site already exists"):
        await runtime.run(session_id="session")
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).next_operation() is None
    session = await runtime.restore(session_id="session")
    assert session.operations["effect"].outcome == "failed"
    assert not effects
    assert not any(isinstance(event, ToolCallDispatchedEvent) for event in session.history)


@pytest.mark.parametrize("tool_version", ["1", "2"])
@pytest.mark.parametrize("recursive", [False, True])
async def test_nested_creator_identity_is_scoped_by_parent_hook(tmp_path, tool_version, recursive):
    class ToolGate:
        id, version, binding, phases = "shared", tool_version, {}, ("before", "after")

        async def intercept(self, context):
            assert context.source_id == self.id and context.source_version == self.version
            if context.phase == "after":
                return Continue(events=(context.event("completed", None),))
            if context.operation.name != "effect" and not recursive:
                return Continue()
            child = context.child("check")
            if child is None:
                return wait_for_child(
                    key="check",
                    operation=model_call_request(
                        session_id=context.session_id, prompt="Analyze the effect"
                    ),
                )
            assert child.finished and child.result.content == "Analysis"
            return Continue()

    class ModelGate:
        id, version, binding, phases = "shared", "1", {}, ("before", "after")

        async def intercept(self, context):
            assert context.source_id == self.id and context.source_version == self.version
            if context.phase == "after":
                return Continue(events=(context.event("completed", None),))
            if context.parent is None:
                return Continue()
            assert context.parent.operation_id == "effect"
            assert context.parent.kind == "tool" and context.parent.name == "effect"
            assert context.operation.parent_event_id == context.parent.event_id
            child = context.child("check")
            if child is None:
                return wait_for_child(
                    key="check",
                    operation=tool_call_request(
                        session_id=context.session_id,
                        name="ask_user",
                        arguments={"prompt": "Context?"},
                    ),
                )
            assert child.finished and child.result.result == "Context"
            return Continue()

    database = tmp_path / "runtime.db"
    effects = []

    def build(*responses):
        return assemble(
            SqliteRuntimeStore(database),
            effects,
            *responses,
            config=HitlConfig(input=InputConfig()),
            extra=(
                Extension(
                    id="nested",
                    version="1",
                    model_call=CallContributions(interceptors=(ModelGate(),)),
                    tool_call=CallContributions(interceptors=(ToolGate(),)),
                ),
            ),
        )

    runtime = build(call())
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    if recursive:
        with pytest.raises(ValueError, match="recursive interceptor child dependency"):
            await runtime.run(session_id="session")
    else:
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    children = [state for state in session.operations.values() if state.requested.parent_event_id]
    analysis, question = children
    assert [(child.requested.source_id, child.requested.child_key) for child in children] == [
        ("shared", "check"),
        ("shared", "check"),
    ]
    assert analysis.requested.parent_event_id == session.operations["effect"].requested.event_id
    assert question.requested.parent_event_id == analysis.requested.event_id
    assert session.parent_request(question.requested) == analysis.requested
    assert not effects
    if recursive:
        assert question.outcome == "failed" and question.dispatch is None
        assert "recursive interceptor" in question.result.result
        assert session.operations["effect"].dispatch is None
        return

    request = await pending(runtime)
    runtime = build(model_result(content="Analysis"), model_result(content="Done"))
    store = SqliteRuntimeStore(database)
    await store.rebuild_scheduling_projection()
    assert not await store.ready_sessions()
    restored = await runtime.restore(session_id="session")
    assert restored.history == session.history
    await runtime.submit_tool_result(
        session_id="session",
        request_id=request.request.request_id,
        tool_call_id=request.tool_call_id,
        result="Context",
    )
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    assert session.next_operation() is None and effects == ["effect"]
    assert (
        len([state for state in session.operations.values() if state.requested.parent_event_id])
        == 2
    )
    assert all(
        event.source_id == "shared"
        and event.source_version == ("1" if event.hook == "model_call" else tool_version)
        for event in session.extension_events
    )
    assert {event.hook for event in session.extension_events} == {"model_call", "tool_call"}


@pytest.mark.parametrize("phase", ["before", "after"])
async def test_parent_request_context_is_detached_and_cannot_be_mutated(tmp_path, phase):
    class MutateParent:
        id, version, binding, phases = "mutate-parent", "1", {}, (phase,)

        async def intercept(self, context):
            if context.parent is not None:
                context.parent.arguments["tampered"] = True
            return Continue()

    effects = []
    runtime = assemble(
        SqliteRuntimeStore(tmp_path / "runtime.db"),
        effects,
        call(),
        extra=(
            Extension(
                id="mutate-parent",
                version="1",
                tool_call=CallContributions(interceptors=(MutateParent(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    if phase == "after":
        await runtime.run(session_id="session")
        await answer(runtime, await pending(runtime))
    with pytest.raises(ValueError, match="cannot mutate"):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    parent = session.operations["effect"]
    child = session.operations[parent.children[0].operation_id]
    assert parent.requested.arguments == {} and parent.dispatch is None
    assert child.finished if phase == "before" else child.blocked
    assert all(
        event.arguments == {}
        for event in session.history
        if isinstance(event, CallRequestedEvent) and event.operation_id == "effect"
    )
    assert not effects


async def test_completed_child_key_cannot_be_requested_again(tmp_path):
    class Repeated:
        id, version, binding, phases = "repeated", "1", {}, ("before",)

        async def intercept(self, context):
            if context.operation.name != "effect":
                return Continue()
            return wait_for_child(
                key="question",
                operation=tool_call_request(
                    session_id=context.session_id,
                    name="ask_user",
                    arguments={"prompt": "Question?"},
                ),
            )

    runtime = assemble(
        SqliteRuntimeStore(tmp_path / "runtime.db"),
        [],
        call(),
        config=HitlConfig(input=InputConfig()),
        extra=(
            Extension(
                id="repeated", version="1", tool_call=CallContributions(interceptors=(Repeated(),))
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    request = await pending(runtime)
    await runtime.submit_tool_result(
        session_id="session",
        request_id=request.request.request_id,
        tool_call_id=request.tool_call_id,
        result="answer",
    )
    with pytest.raises(ValueError, match="call site already exists"):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    assert len(session.operations["effect"].children) == 1


@pytest.mark.parametrize("child_kind", ["tool", "model"])
async def test_execution_steps_resume_with_explicit_child_results(tmp_path, child_kind):
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    calls = []
    responses = [call()]
    if child_kind == "model":
        responses.append(
            model_result(
                content="child answer",
                tool_calls=(ToolCall(tool_call_id="not-scheduled", name="effect", arguments={}),),
            )
        )
    responses.append(model_result(content="Done"))
    runtime = assemble(store, calls, *responses, config=HitlConfig(input=InputConfig()))
    original = runtime._operation_handler
    observed = []

    async def execute(context):
        if context.call.operation.kind == "tool" and context.call.operation.name == "effect":
            child = context.child("prerequisite")
            if child is None:
                return wait_for_child(
                    key="prerequisite",
                    operation=(
                        model_call_request(
                            session_id=context.call.session_id,
                            prompt="Question?" if child_kind == "tool" else "Independent question",
                        )
                        if child_kind == "model"
                        else tool_call_request(
                            session_id=context.call.session_id,
                            name="ask_user" if child_kind == "tool" else "model",
                            arguments={
                                "prompt": "Question?"
                                if child_kind == "tool"
                                else "Independent question"
                            },
                        )
                    ),
                )
            observed.append(child.result)
        return await original(context)

    runtime._operation_handler = replace(original, execute=execute)
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    if child_kind == "tool":
        request = await pending(runtime)
        await runtime.submit_tool_result(
            session_id="session",
            request_id=request.request.request_id,
            tool_call_id=request.tool_call_id,
            result="answer",
        )
        await runtime.run(session_id="session")
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert calls == ["effect"] and len(observed) == 1
    session = await runtime.restore(session_id="session")
    assert "not-scheduled" not in session.operations
    assert [
        event.tool_call_id
        for event in project_model_events(session)
        if isinstance(event, ToolCallFinishedEvent)
    ] == ["effect"]


@pytest.mark.parametrize("outcome", ["rejected", "failed", "succeeded"])
async def test_model_child_has_a_definitive_outcome_after_rejection_or_resolution(
    tmp_path, outcome
):
    observed = []

    class Analysis:
        id, version, binding, phases = "analysis", "1", {}, ("before",)

        async def intercept(self, context):
            if context.operation.name != "effect":
                return Continue()
            child = context.child("analysis")
            if child is None:
                return wait_for_child(
                    key="analysis",
                    operation=model_call_request(session_id=context.session_id, prompt="Analyze"),
                )
            observed.append(child)
            return Continue() if child.outcome == "succeeded" else Reject(reason="Analysis failed")

    class ModelPolicy:
        id, version, binding, phases = "model_policy", "1", {}, ("before", "after")

        async def intercept(self, context):
            if context.parent is not None:
                if outcome == "rejected":
                    return Reject(reason="Model access denied")
                if context.phase == "after":
                    raise RuntimeError("Model settlement unavailable")
            return Continue()

    responses = [call()]
    if outcome != "rejected":
        responses.append(model_result(content="Provisional analysis"))
    responses.append(model_result(content="Done"))
    calls = []
    runtime = assemble(
        SqliteRuntimeStore(tmp_path / "runtime.db"),
        calls,
        *responses,
        config=HitlConfig(input=InputConfig()),
        extra=(
            Extension(
                id="analysis",
                version="1",
                tool_call=CallContributions(interceptors=(Analysis(),)),
                model_call=CallContributions(interceptors=(ModelPolicy(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    if outcome == "rejected":
        await runtime.run(session_id="session")
    else:
        with pytest.raises(RuntimeError, match="Model settlement unavailable"):
            await runtime.run(session_id="session")
        session = await runtime.restore(session_id="session")
        assert session.active_operation.blocked and not observed and not calls
        await runtime.resolve_operation(
            session_id="session",
            operation_id=session.active_operation.requested.operation_id,
            outcome=outcome,
            result="Provisional analysis" if outcome == "succeeded" else "Recovered analysis",
        )
        await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert len(observed) == 1
    assert observed[0].outcome == ("failed" if outcome == "rejected" else outcome)
    assert calls == (["effect"] if outcome == "succeeded" else [])
    session = await runtime.restore(session_id="session")
    assert all(
        text not in event.model_dump_json()
        for event in project_model_events(session)
        for text in ("Provisional analysis", "Recovered analysis")
    )


async def test_model_child_request_survives_its_own_child_and_restart(tmp_path):
    requests = []

    class Analysis:
        id, version, binding, phases = "analysis", "1", {}, ("before",)

        async def intercept(self, context):
            if context.operation.name == "effect":
                child = context.child("analysis")
                if child is None:
                    return wait_for_child(
                        key="analysis",
                        operation=model_call_request(
                            session_id=context.session_id, prompt="Independent question"
                        ),
                    )
                assert child.result.content == "Independent answer"
            return Continue()

    class Clarification:
        id, version, binding, phases = "clarification", "1", {}, ("before",)

        async def intercept(self, context):
            if context.parent is not None:
                requests.append(context.model_request)
                if context.child("question") is None:
                    return wait_for_child(
                        key="question",
                        operation=tool_call_request(
                            session_id=context.session_id,
                            name="ask_user",
                            arguments={"prompt": "Proceed with analysis?"},
                        ),
                    )
            return Continue()

    extension = Extension(
        id="analysis",
        version="1",
        tool_call=CallContributions(interceptors=(Analysis(),)),
        model_call=CallContributions(interceptors=(Clarification(),)),
    )
    database = tmp_path / "runtime.db"
    calls = []
    runtime = assemble(
        SqliteRuntimeStore(database),
        calls,
        call(),
        config=HitlConfig(input=InputConfig()),
        extra=(extension,),
    )
    await runtime.initialize()
    settings = ModelSettings(name="analysis-model", reasoning_effort="high")
    await runtime.create_session(
        session_id="session",
        config=AgentSessionConfig(
            max_operations_per_run=10, system_prompt="Session instructions", model=settings
        ),
    )
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    request = await pending(runtime)
    provider = Provider(
        model_result(
            content="Independent answer",
            tool_calls=(ToolCall(tool_call_id="ignored", name="effect", arguments={}),),
        ),
        model_result(content="Done"),
    )
    runtime = assemble(
        SqliteRuntimeStore(database),
        calls,
        provider=provider,
        config=HitlConfig(input=InputConfig()),
        extra=(extension,),
    )
    await runtime.submit_tool_result(
        session_id="session",
        request_id=request.request.request_id,
        tool_call_id=request.tool_call_id,
        result="Proceed",
    )
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert calls == ["effect"]
    assert len(requests) == 2
    assert requests[0].fingerprint == requests[1].fingerprint == provider.requests[0].fingerprint
    assert provider.requests[0].prompt == "Independent question"
    assert provider.requests[0].events == ()
    assert provider.requests[0].system_prompt == "Session instructions"
    assert provider.requests[0].model == settings
    assert [tool.name for tool in provider.requests[0].tools] == ["ask_user", "effect"]
    session = await runtime.restore(session_id="session")
    assert "ignored" not in session.operations
    assert len(provider.requests) == 2
    assert [
        event.tool_call_id
        for event in provider.requests[1].events
        if isinstance(event, ToolCallFinishedEvent)
    ] == ["effect"]


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"prompt": None},
    ],
)
async def test_child_model_requires_explicit_provider_neutral_input(tmp_path, arguments):
    class Analysis:
        id, version, binding, phases = "analysis", "1", {}, ("before",)

        async def intercept(self, context):
            if context.operation.name != "effect":
                return Continue()
            child = context.child("analysis")
            if child is None:
                return wait_for_child(
                    key="analysis",
                    operation=model_call_request(
                        session_id=context.session_id, operation_id="analysis", **arguments
                    ),
                )
            assert child.outcome == "failed" and child.result.content is None
            return Reject(reason="Invalid analysis input")

    provider = Provider(call(), model_result(content="Stopped"))
    effects = []
    runtime = assemble(
        SqliteRuntimeStore(tmp_path / "runtime.db"),
        effects,
        provider=provider,
        config=HitlConfig(input=InputConfig()),
        extra=(
            Extension(
                id="analysis", version="1", tool_call=CallContributions(interceptors=(Analysis(),))
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(ValueError, match="prompt"):
        await runtime.run(session_id="session")
    assert len(provider.requests) == 1
    session = await runtime.restore(session_id="session")
    assert session.operations["analysis"].outcome == "failed"
    assert session.active_operation.requested.operation_id == "effect"
    await runtime.run(session_id="session")
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert len(provider.requests) == 2 and not effects
    assert all(request.prompt is None for request in provider.requests)


@pytest.mark.parametrize("kind", ["model", "tool"])
async def test_child_request_cannot_be_reassigned_from_another_session(tmp_path, kind):
    class ForeignChild:
        id, version, binding, phases = "foreign", "1", {}, ("before",)

        async def intercept(self, context):
            if context.operation.name != "effect":
                return Continue()
            child = (
                model_call_request(session_id="foreign", prompt="Analyze", operation_id="child")
                if kind == "model"
                else tool_call_request(session_id="foreign", name="ask_user", operation_id="child")
            )
            return wait_for_child(key="child", operation=child)

    effects = []
    provider = Provider(call())
    runtime = assemble(
        SqliteRuntimeStore(tmp_path / "runtime.db"),
        effects,
        provider=provider,
        config=HitlConfig(input=InputConfig()),
        extra=(
            Extension(
                id="foreign",
                version="1",
                tool_call=CallContributions(interceptors=(ForeignChild(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(ValueError, match="different Session"):
        await runtime.run(session_id="session")
    restored = await runtime.restore(session_id="session")
    assert restored.operations["effect"].outcome == "failed"
    assert "child" not in restored.operations
    assert all(event.session_id == "session" for event in restored.history)
    assert len(provider.requests) == 1 and not effects


async def test_child_input_is_revalidated_before_publication(tmp_path):
    class InvalidChild:
        id, version, binding, phases = "invalid", "1", {}, ("before",)

        async def intercept(self, context):
            child = model_call_request(
                session_id=context.session_id, operation_id="child", prompt="Analyze"
            ).model_copy(update={"prompt": ""})
            return wait_for_child(key="child", operation=child)

    provider = Provider(call())
    effects = []
    runtime = assemble(
        SqliteRuntimeStore(tmp_path / "runtime.db"),
        effects,
        provider=provider,
        config=HitlConfig(input=InputConfig()),
        extra=(
            Extension(
                id="invalid",
                version="1",
                tool_call=CallContributions(interceptors=(InvalidChild(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(ValueError, match="prompt"):
        await runtime.run(session_id="session")
    restored = await runtime.restore(session_id="session")
    assert restored.operations["effect"].outcome == "failed"
    assert "child" not in restored.operations
    assert len(provider.requests) == 1 and not effects


@pytest.mark.parametrize("name", ["unregistered", "ask_user"])
async def test_child_validation_and_consumer_failures_return_to_the_caller(tmp_path, name):
    outcomes = []

    class Prerequisite:
        id, version, binding, phases = "prerequisite", "1", {}, ("before",)

        async def intercept(self, context):
            if context.operation.name != "effect":
                return Continue()
            child = context.child("prerequisite")
            if child is None:
                return wait_for_child(
                    key="prerequisite",
                    operation=tool_call_request(session_id=context.session_id, name=name),
                )
            outcomes.append(child.outcome)
            return Reject(reason="Prerequisite failed")

    calls = []
    runtime = assemble(
        SqliteRuntimeStore(tmp_path / "runtime.db"),
        calls,
        call(),
        model_result(content="Done"),
        config=HitlConfig(input=InputConfig()),
        extra=(
            Extension(
                id="prerequisite",
                version="1",
                tool_call=CallContributions(interceptors=(Prerequisite(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert outcomes == ["failed"] and not calls
    dispatched = [
        e.event.tool_name
        for e in await runtime.history(session_id="session")
        if isinstance(e.event, ToolCallDispatchedEvent)
    ]
    assert dispatched == (["unregistered"] if name == "unregistered" else [])


@pytest.mark.parametrize("kind", ["tool", "model"])
async def test_child_identity_cannot_capture_another_pending_model_tool_call(tmp_path, kind):
    runtime = assemble(
        SqliteRuntimeStore(tmp_path / "runtime.db"),
        [],
        model_result(
            content="",
            tool_calls=(
                ToolCall(tool_call_id="effect", name="effect", arguments={}),
                ToolCall(tool_call_id="reserved", name="effect", arguments={}),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    parent = session.active_operation.requested
    with pytest.raises(ValueError, match="reuses a tool call identity"):
        session.apply(
            *(
                (
                    model_call_request(session_id="session", operation_id="reserved")
                    if kind == "model"
                    else tool_call_request(
                        session_id="session", operation_id="reserved", name="prerequisite"
                    )
                ).model_copy(
                    update={
                        "session_id": "session",
                        "parent_event_id": parent.event_id,
                        "child_key": "prerequisite",
                    }
                ),
            )
        )
    assert "reserved" not in session.operations
