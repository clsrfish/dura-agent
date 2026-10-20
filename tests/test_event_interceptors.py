import asyncio
import sqlite3

import pytest
from execution_helpers import model_result, tool_call_request
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from test_child_operations import Provider, assemble, call, pending

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.core.execution import Continue, OperationRequest, Reject, Wait
from dura_agent.core.session.events import (
    EVENT_ADAPTER,
    CallAwaitingEvent,
    CallRequestedEvent,
    ExtensionEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
)
from dura_agent.core.tools import ToolDispatch
from dura_agent.extensions import CallContributions, Extension
from dura_agent.extensions.builtin.hitl import HitlConfig, InputConfig
from dura_agent.extensions.builtin.tool_budget.interceptor import (
    ToolCallBudgetConfig,
    ToolCallBudgetInterceptor,
)
from dura_agent.runtime.model_context import project_model_events


@pytest.mark.parametrize("name", ["", " ", "\t"])
def test_extension_request_rejects_blank_reply_names(name):
    with pytest.raises(ValidationError):
        ExtensionEvent(
            session_id="session",
            operation_id="call",
            source_id="extension",
            source_version="1",
            hook="tool_call",
            phase="interception",
            name="request",
            value={},
            reply_name=name,
            reply_version=1,
        )


class Allocation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    units: int = Field(strict=True, ge=0)


class AllocationPolicy:
    id, version, binding, phases = "allocation", "1", {}, ("before",)
    target = "effect"

    def __init__(self, checks=None):
        self.checks = checks if checks is not None else []

    async def intercept(self, context):
        target = context.operation.name if context.operation.kind == "tool" else "model"
        if target != self.target:
            return Continue()
        self.checks.append(context.operation.operation_id)
        own = [
            event
            for event in context.events
            if event.source_id == self.id and event.operation_id == context.operation.operation_id
        ]
        if any(event.name == "allocation.reserved" for event in own):
            return Continue()
        request = next((event for event in own if event.name == "allocation.requested"), None)
        if request is None:
            request = context.event(
                "allocation.requested",
                {"units": 1},
                reply_name="allocation.received",
                reply_version=3,
            )
            return Wait(
                dependencies=(request.event_id,),
                events=(request,),
            )
        reply = next((event for event in own if event.in_reply_to == request.event_id), None)
        if reply is None:
            return Wait(dependencies=(request.event_id,))
        answer = Allocation.model_validate(reply.value, strict=True)
        if answer.units == 0:
            return Reject(reason="No allocation", events=(context.event("allocation.denied", {}),))
        return Continue(events=(context.event("allocation.reserved", {"units": answer.units}),))


def runtime_for(store, effects, *responses, policies=None, provider=None):
    policies = policies if policies is not None else (AllocationPolicy(),)
    return assemble(
        store,
        effects,
        *responses,
        provider=provider,
        config=HitlConfig(input=InputConfig()),
        extra=(
            Extension(
                id="allocation",
                version="1",
                tool_call=CallContributions(interceptors=policies),
            ),
        ),
    )


async def request_event(runtime, source="allocation"):
    return next(
        entry.event
        for entry in reversed(await runtime.history(session_id="session"))
        if isinstance(entry.event, ExtensionEvent)
        and entry.event.source_id == source
        and entry.event.name == "allocation.requested"
    )


def reply_to(request, units=1):
    return request.reply("allocation.received", {"units": units}, data_version=3)


@pytest.mark.parametrize("units", [0, 1])
async def test_unknown_extension_protocol_survives_restart_and_drives_the_chain(tmp_path, units):
    database = tmp_path / "runtime.db"
    checks, effects = [], []
    runtime = runtime_for(
        SqliteRuntimeStore(database), effects, call(), policies=(AllocationPolicy(checks),)
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    request = await request_event(runtime)
    assert EVENT_ADAPTER.validate_json(request.model_dump_json()) == request
    assert checks == ["effect"] and not effects
    session = await runtime.restore(session_id="session")
    assert session.active_operation.requested.operation_id == "effect"
    assert session.active_operation.dispatch is None and not session.scheduler.parents
    before = session.next_event_index
    await runtime.run(session_id="session")
    assert (await runtime.restore(session_id="session")).next_event_index == before
    assert checks == ["effect"]
    store = SqliteRuntimeStore(database)
    runtime = runtime_for(
        store, effects, model_result(content="Done"), policies=(AllocationPolicy(checks),)
    )
    await runtime.restore(session_id="session")
    assert checks == ["effect"]
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).history == session.history
    await store.rebuild_scheduling_projection()
    assert not await store.ready_sessions()
    reply = reply_to(request, units)
    assert (await runtime.submit_event(reply)).created
    assert not (await runtime.submit_event(reply_to(request, units))).created
    assert await store.ready_sessions() == ["session"]
    await store.rebuild_scheduling_projection()
    assert await store.ready_sessions() == ["session"]
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert effects == (["effect"] if units else [])
    assert checks == ["effect", "effect"]
    assert not (await runtime.submit_event(reply_to(request, units))).created
    with pytest.raises(ValueError, match="different extension response"):
        await runtime.submit_event(reply_to(request, 1 if units == 0 else 0))
    session = await runtime.restore(session_id="session")
    assert [event.name for event in session.extension_events] == [
        "allocation.requested",
        "allocation.received",
        "allocation.reserved" if units else "allocation.denied",
    ]
    assert [
        event.tool_call_id
        for event in project_model_events(session)
        if isinstance(event, ToolCallFinishedEvent)
    ] == ["effect"]
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).history == session.history


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_id", "another"),
        ("source_version", "2"),
        ("name", "unrelated"),
        ("data_version", 2),
        ("operation_id", "another"),
        ("in_reply_to", "absent"),
        ("causation_id", "unrelated"),
        ("hook", "model_call"),
    ],
)
async def test_extension_reply_identity_and_subscription_are_checked_atomically(
    tmp_path, field, value
):
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = runtime_for(store, [], call())
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    request = await request_event(runtime)
    with pytest.raises((LookupError, ValueError)):
        await runtime.submit_event(reply_to(request).model_copy(update={field: value}))
    history = await runtime.history(session_id="session")
    await runtime.run_ready()
    assert await runtime.history(session_id="session") == history
    assert (await runtime.submit_event(reply_to(request))).created


async def test_extension_reply_goes_to_its_source_session_and_not_the_display_session(tmp_path):
    runtime = runtime_for(SqliteRuntimeStore(tmp_path / "runtime.db"), [], call())
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    request = await request_event(runtime)
    await runtime.create_session(session_id="display")
    with pytest.raises(LookupError, match="unknown extension request"):
        await runtime.submit_event(reply_to(request).model_copy(update={"session_id": "display"}))
    with pytest.raises(ValueError, match="already committed"):
        await runtime.submit_event(
            reply_to(request).model_copy(update={"event_id": request.event_id})
        )
    with pytest.raises(ValueError, match="only extension replies"):
        await runtime.submit_event(request)
    assert (await runtime.submit_event(reply_to(request))).created


async def test_event_submission_does_not_replay_history_and_uses_indexed_reply_lookup(tmp_path):
    class NoReplayStore(SqliteRuntimeStore):
        reads_forbidden = False

        async def read_history(self, **kwargs):
            assert not self.reads_forbidden
            return await super().read_history(**kwargs)

    database = tmp_path / "runtime.db"
    store = NoReplayStore(database)
    runtime = runtime_for(store, [], call())
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    request = await request_event(runtime)
    store.reads_forbidden = True
    accepted = await asyncio.gather(*(runtime.submit_event(reply_to(request)) for _ in range(4)))
    assert sum(result.created for result in accepted) == 1
    with sqlite3.connect(database) as connection:
        plan = connection.execute(
            """EXPLAIN QUERY PLAN SELECT event_json FROM inbox_events
               WHERE session_id = ?
                 AND json_extract(event_json, '$.event_type') = 'extension_event'
                 AND json_extract(event_json, '$.in_reply_to') = ?""",
            ("session", request.event_id),
        ).fetchall()
    assert "inbox_extension_response" in repr(plan)


@pytest.mark.parametrize("stage", ["before_wait", "after_wait", "after_reply"])
async def test_extension_events_and_wait_recover_at_commit_boundaries(tmp_path, stage):
    class InterruptedStore(SqliteRuntimeStore):
        interrupted = False

        async def append(self, **kwargs):
            waiting = any(isinstance(event, CallAwaitingEvent) for event in kwargs["events"])
            if waiting and not self.interrupted and stage == "before_wait":
                self.interrupted = True
                raise asyncio.CancelledError
            result = await super().append(**kwargs)
            if waiting and not self.interrupted and stage == "after_wait":
                self.interrupted = True
                raise asyncio.CancelledError
            return result

        async def promote_next(self, **kwargs):
            result = await super().promote_next(**kwargs)
            if (
                result is not None
                and isinstance(result.event, ExtensionEvent)
                and stage == "after_reply"
            ):
                raise asyncio.CancelledError
            return result

    database = tmp_path / "runtime.db"
    effects = []
    runtime = runtime_for(InterruptedStore(database), effects, call())
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    if stage == "after_reply":
        await runtime.run(session_id="session")
        request = await request_event(runtime)
        await runtime.submit_event(reply_to(request))
    with pytest.raises(asyncio.CancelledError):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    assert bool(session.extension_events) == (stage != "before_wait")
    runtime = runtime_for(SqliteRuntimeStore(database), effects, model_result(content="Done"))
    if stage != "after_reply":
        await runtime.run(session_id="session")
        request = await request_event(runtime)
        await runtime.submit_event(reply_to(request))
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert effects == ["effect"]
    assert (
        len(
            [
                event
                for event in (await runtime.restore(session_id="session")).extension_events
                if event.name == "allocation.requested"
            ]
        )
        == 1
    )


async def test_each_policy_recognizes_only_its_own_event_protocol(tmp_path):
    first = AllocationPolicy()
    second = AllocationPolicy()
    second.id = "second"
    effects = []
    runtime = runtime_for(
        SqliteRuntimeStore(tmp_path / "runtime.db"),
        effects,
        call(),
        model_result(content="Done"),
        policies=(first, second),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    for source in ("allocation", "second"):
        await runtime.run(session_id="session")
        request = await request_event(runtime, source)
        assert not effects
        await runtime.submit_event(reply_to(request))
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert first.checks == ["effect", "effect", "effect"]
    assert second.checks == ["effect", "effect"]
    assert effects == ["effect"]
    session = await runtime.restore(session_id="session")
    for source in ("allocation", "second"):
        assert [event.name for event in session.extension_events if event.source_id == source] == [
            "allocation.requested",
            "allocation.received",
            "allocation.reserved",
        ]


async def test_invalid_extension_payload_fails_in_its_extension_not_in_core(tmp_path):
    effects = []
    runtime = runtime_for(
        SqliteRuntimeStore(tmp_path / "runtime.db"),
        effects,
        call(),
        model_result(content="Stopped"),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    request = await request_event(runtime)
    assert (await runtime.submit_event(reply_to(request, "not an integer"))).created
    with pytest.raises(ValidationError, match="units"):
        await runtime.run(session_id="session")
    parent = (await runtime.restore(session_id="session")).operations["effect"]
    assert parent.outcome == "failed" and parent.dispatch is None
    assert "units" in parent.tool_result.result
    await runtime.run(session_id="session")
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert not effects


@pytest.mark.parametrize("reject", [False, True])
@pytest.mark.parametrize("sibling_dependency", [False, True])
async def test_terminal_execution_waits_for_all_children_created_by_earlier_interceptors(
    tmp_path, reject, sibling_dependency
):
    trace = []
    model_budget_counts = []

    class Prepare:
        id, version, binding, phases = "prepare", "1", {}, ("before",)

        async def intercept(self, context):
            if context.operation.name != "effect":
                return Continue()
            trace.append("prepare")
            if context.child("first") is not None:
                assert context.child("second") is not None
                return Continue()
            first = tool_call_request(
                session_id=context.session_id, name="ask_user", arguments={"prompt": "first"}
            )
            second = tool_call_request(
                session_id=context.session_id,
                name="ask_user",
                arguments={"prompt": "second"},
                dependencies=(first.event_id,) if sibling_dependency else (),
            )
            return Continue(
                events=(context.event("prepared", {}),),
                children=(
                    OperationRequest(key="first", operation=first),
                    OperationRequest(key="second", operation=second),
                ),
            )

    class Following:
        id, version, binding, phases = "following", "1", {}, ("before",)

        async def intercept(self, context):
            if context.operation.kind == "model":
                model_budget_counts.append(context.tool_calls_completed)
            if context.operation.kind == "tool" and context.operation.name == "effect":
                trace.append("following")
                assert len(context.children) == 2
                assert all(child.status in ("pending", "completed") for child in context.children)
                return Reject(reason="Stop here") if reject else Continue()
            return Continue()

    effects = []
    runtime = assemble(
        SqliteRuntimeStore(tmp_path / "runtime.db"),
        effects,
        call(),
        model_result(content="Done"),
        config=HitlConfig(input=InputConfig()),
        extra=(
            Extension(
                id="pipeline",
                version="1",
                tool_call=CallContributions(interceptors=(Prepare(), Following())),
                model_call=CallContributions(interceptors=(Following(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    if not reject:
        for key in ("first", "second"):
            await runtime.run(session_id="session")
            assert trace == ["prepare", "following"] and not effects
            request = await pending(runtime)
            assert request.request.arguments["prompt"] == key
            session = await runtime.restore(session_id="session")
            assert session.operations["effect"].dispatch is None
            parent = session.operations["effect"]
            assert parent.waiting_on.dependencies == tuple(
                child.event_id for child in parent.children
            )
            assert len(parent.waits) == 1
            with pytest.raises(ValueError, match=r"active operation|pending child"):
                session.apply(
                    *(
                        ToolCallDispatchedEvent(
                            session_id="session",
                            tool_call_id="effect",
                            tool_name="effect",
                            tool_version="1",
                            request=ToolDispatch(arguments={}),
                            operation_fingerprint=session.operations[
                                "effect"
                            ].requested.fingerprint,
                        ),
                    )
                )
            await runtime.submit_tool_result(
                session_id="session",
                request_id=request.request.request_id,
                tool_call_id=request.tool_call_id,
                result=key,
            )
    await runtime.run(session_id="session")
    assert effects == ([] if reject else ["effect"])
    assert trace == ["prepare", "following"] * (1 if reject else 2)
    assert model_budget_counts == [0, 1 if reject else 2]
    session = await runtime.restore(session_id="session")
    assert all(child.finished for child in session.operations.values())
    assert session.scheduler.requests == {}
    assert len(session.operations["effect"].children) == 2
    assert [event.name for event in session.extension_events] == ["prepared"]
    if reject:
        assert not any(isinstance(event, ToolCallDispatchedEvent) for event in session.history)


@pytest.mark.parametrize("stage", ["before_commit", "after_commit"])
async def test_rejection_result_and_child_cancellation_recover_atomically(tmp_path, stage):
    checks = []

    class Prepare:
        id, version, binding, phases = "prepare", "1", {}, ("before",)

        async def intercept(self, context):
            if context.operation.name != "effect" or context.child("data") is not None:
                return Continue()
            return Continue(
                children=(
                    OperationRequest(
                        key="data",
                        operation=tool_call_request(
                            session_id=context.session_id,
                            name="ask_user",
                            arguments={"prompt": "Data?"},
                        ),
                    ),
                )
            )

    class Deny:
        id, version, binding, phases = "deny", "1", {}, ("before", "after")

        async def intercept(self, context):
            assert context.operation.name == "effect" and context.phase == "before"
            checks.append(context.operation.operation_id)
            return Reject(reason="Disabled", events=(context.event("disabled", True),))

    class InterruptedStore(SqliteRuntimeStore):
        async def append(self, **kwargs):
            rejecting = any(
                isinstance(event, ToolCallFinishedEvent) and event.operation_id == "effect"
                for event in kwargs["events"]
            )
            if rejecting and stage == "before_commit":
                raise asyncio.CancelledError
            result = await super().append(**kwargs)
            if rejecting:
                raise asyncio.CancelledError
            return result

    database = tmp_path / "runtime.db"
    effects = []
    policies = (Prepare(), Deny())
    runtime = runtime_for(InterruptedStore(database), effects, call(), policies=policies)
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(asyncio.CancelledError):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    parent = session.operations["effect"]
    child = session.operations[parent.children[0].operation_id]
    committed = stage == "after_commit"
    assert bool(parent.tool_result) == bool(child.result) == committed
    assert bool(session.extension_events) == committed
    assert parent.dispatch is child.dispatch is None
    assert not effects
    runtime = runtime_for(
        SqliteRuntimeStore(database), effects, model_result(content="Done"), policies=policies
    )
    await runtime._store.rebuild_scheduling_projection()
    await runtime.run_ready()
    session = await runtime.restore(session_id="session")
    parent = session.operations["effect"]
    child = session.operations[parent.children[0].operation_id]
    assert parent.finished and child.finished
    assert checks == ["effect"] * (2 if stage == "before_commit" else 1)
    assert [event.name for event in session.extension_events] == ["disabled"]
    assert parent.tool_result.outcome == "failed" and parent.tool_result.result == "Disabled"
    assert child.result.outcome == "failed"
    assert child.result.causation_id == parent.tool_result.event_id
    assert parent.dispatch is child.dispatch is None
    assert not any(isinstance(event, ToolCallDispatchedEvent) for event in session.history)
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).history == session.history
    assert not effects


async def test_restart_after_continue_keeps_children_pending_until_terminal_interceptor(tmp_path):
    class Prepare:
        id, version, binding, phases = "prepare", "1", {}, ("before",)

        async def intercept(self, context):
            if context.operation.name != "effect" or context.child("data") is not None:
                return Continue()
            return Continue(
                children=(
                    OperationRequest(
                        key="data",
                        operation=tool_call_request(
                            session_id=context.session_id,
                            name="ask_user",
                            arguments={"prompt": "Data?"},
                        ),
                    ),
                )
            )

    class InterruptedStore(SqliteRuntimeStore):
        async def append(self, **kwargs):
            result = await super().append(**kwargs)
            if any(
                isinstance(event, CallRequestedEvent)
                and event.parent_event_id is not None
                and event.child_key == "data"
                for event in kwargs["events"]
            ):
                raise asyncio.CancelledError
            return result

    database = tmp_path / "runtime.db"
    effects = []
    runtime = runtime_for(InterruptedStore(database), effects, call(), policies=(Prepare(),))
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(asyncio.CancelledError):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    assert session.active_operation.requested.operation_id == "effect"
    assert len(session.active_operation.children) == 1
    assert session.active_operation.dispatch is None and not effects
    runtime = runtime_for(
        SqliteRuntimeStore(database), effects, model_result(content="Done"), policies=(Prepare(),)
    )
    await runtime.run_ready()
    request = await pending(runtime)
    await runtime.submit_tool_result(
        session_id="session",
        request_id=request.request.request_id,
        tool_call_id=request.tool_call_id,
        result="Data",
    )
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert effects == ["effect"]
    session = await runtime.restore(session_id="session")
    assert len(session.operations["effect"].children) == 1


@pytest.mark.parametrize("limit", [1, 2])
async def test_budget_rechecks_waiting_work_but_does_not_reject_started_calls(tmp_path, limit):
    class Prepare:
        id, version, binding, phases = "prepare", "1", {}, ("before",)

        async def intercept(self, context):
            if context.operation.name != "effect" or context.child("data") is not None:
                return Continue()
            return Continue(
                children=(
                    OperationRequest(
                        key="data",
                        operation=tool_call_request(
                            session_id=context.session_id,
                            name="ask_user",
                            arguments={"prompt": "Data?"},
                        ),
                    ),
                )
            )

    effects = []
    runtime = runtime_for(
        SqliteRuntimeStore(tmp_path / "runtime.db"),
        effects,
        call(),
        model_result(content="Done"),
        policies=(ToolCallBudgetInterceptor(config=ToolCallBudgetConfig(limit=limit)), Prepare()),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    request = await pending(runtime)
    await runtime.submit_tool_result(
        session_id="session",
        request_id=request.request.request_id,
        tool_call_id=request.tool_call_id,
        result="Data",
    )
    await runtime.run(session_id="session")
    assert (await runtime.restore(session_id="session")).next_operation() is None
    session = await runtime.restore(session_id="session")
    question = session.operations[request.operation_id]
    assert question.outcome == "succeeded"
    parent = session.operations["effect"]
    if limit == 1:
        assert parent.outcome == "failed"
        assert "used=1" in parent.tool_result.result
        assert parent.dispatch is None
        assert effects == []
    else:
        assert parent.outcome == "succeeded"
        assert effects == ["effect"]


@pytest.mark.parametrize(
    "fault", ["source_id", "source_version", "operation_id", "phase", "causation_id", "nan"]
)
async def test_invalid_extension_output_cannot_commit_partial_facts(tmp_path, fault):
    class Invalid:
        id, version, binding, phases = "invalid", "1", {}, ("before",)

        async def intercept(self, context):
            valid = context.event("first", {})
            invalid = context.event("second", {"amount": 1})
            if fault == "nan":
                invalid.value["amount"] = float("nan")
            else:
                invalid = invalid.model_copy(update={fault: "wrong"})
            return Continue(events=(valid, invalid))

    runtime = runtime_for(
        SqliteRuntimeStore(tmp_path / "runtime.db"),
        [],
        call(),
        model_result(content="Stopped"),
        policies=(Invalid(),),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(ValueError):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    assert session.active_operation is None
    operation = session.operations["effect"]
    assert operation.outcome == "failed" and operation.dispatch is None
    assert operation.tool_result.result
    assert session.extension_events == []
    await runtime.run(session_id="session")
    assert (await runtime.restore(session_id="session")).next_operation() is None


@pytest.mark.parametrize("phase", ["before", "after"])
async def test_live_interceptor_version_must_match_the_saved_binding(tmp_path, phase):
    invoked = []

    class Target:
        id, version, binding, phases = "target", "1", {}, (phase,)

        async def intercept(self, context):
            invoked.append(context)
            return Continue(events=(context.event("unexpected", None),))

    target = Target()

    class MutateVersion:
        id, version, binding, phases = "mutate-version", "1", {}, ("before",)

        async def intercept(self, context):
            target.version = "2"
            return Continue()

    effects = []
    runtime = runtime_for(
        SqliteRuntimeStore(tmp_path / "runtime.db"),
        effects,
        call(),
        policies=(MutateVersion(), target),
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(ValueError, match="implementation does not match Session binding"):
        await runtime.run(session_id="session")
    target.version = "1"
    session = await runtime.restore(session_id="session")
    operation = session.operations["effect"]
    assert not invoked and not session.extension_events
    if phase == "before":
        assert not effects and operation.dispatch is None
        assert operation.outcome == "failed"
    else:
        assert effects == ["effect"] and operation.dispatch is not None
        assert operation.blocked and not operation.finished


async def test_nonfinite_extension_input_is_rejected_before_serialization(tmp_path):
    runtime = runtime_for(SqliteRuntimeStore(tmp_path / "runtime.db"), [], call())
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    request = await request_event(runtime)
    invalid = reply_to(request)
    invalid.value["units"] = float("nan")
    with pytest.raises(ValueError):
        await runtime.submit_event(invalid)
    history = await runtime.history(session_id="session")
    await runtime.run_ready()
    assert await runtime.history(session_id="session") == history
    assert (await runtime.submit_event(reply_to(request))).created


async def test_failed_before_chain_finishes_queued_children(tmp_path):
    class Prepare:
        id, version, binding, phases = "prepare", "1", {}, ("before",)

        async def intercept(self, context):
            return Continue(
                children=(
                    OperationRequest(
                        key="question",
                        operation=tool_call_request(
                            session_id=context.session_id,
                            name="ask_user",
                            arguments={"prompt": "Go?"},
                        ),
                    ),
                )
            )

    class Broken:
        id, version, binding, phases = "broken", "1", {}, ("before",)

        async def intercept(self, context):
            raise RuntimeError("Policy unavailable")

    database = tmp_path / "runtime.db"
    policies = (Prepare(), Broken())
    runtime = runtime_for(SqliteRuntimeStore(database), [], call(), policies=policies)
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(RuntimeError, match="Policy unavailable"):
        await runtime.run(session_id="session")
    runtime = runtime_for(
        SqliteRuntimeStore(database), [], model_result(content="Done"), policies=policies
    )
    session = await runtime.restore(session_id="session")
    parent = session.operations["effect"]
    assert parent.finished and not parent.blocked
    assert parent.dispatch is None
    assert parent.tool_result.outcome == "failed"
    assert parent.tool_result.result == "RuntimeError: Policy unavailable"
    assert all(
        session.operations[request.operation_id].result.outcome == "failed"
        for request in parent.children
    )
    await runtime._store.rebuild_scheduling_projection()
    with pytest.raises(ValueError, match="not blocked"):
        await runtime.resolve_operation(
            session_id="session",
            operation_id="effect",
            outcome="succeeded",
            result="Bypassed",
        )
    await runtime.run_ready()
    session = await runtime.restore(session_id="session")
    assert all(operation.finished for operation in session.operations.values())
    parent = session.operations["effect"]
    assert parent.dispatch is None
    assert len(parent.children) == 1
    child = session.operations[parent.children[0].operation_id]
    assert child.result.outcome == "failed"
    assert child.result.causation_id == parent.tool_result.event_id
    assert child.dispatch is None


async def test_model_event_wait_pins_input_and_does_not_consume_queued_user_messages(tmp_path):
    policy = AllocationPolicy()
    policy.target = "model"
    database = tmp_path / "runtime.db"
    extension = Extension(
        id="allocation", version="1", model_call=CallContributions(interceptors=(policy,))
    )
    runtime = assemble(
        SqliteRuntimeStore(database), [], extra=(extension,), config=HitlConfig(input=InputConfig())
    )
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Original")
    await runtime.run(session_id="session")
    request = await request_event(runtime)
    await runtime.submit_message(session_id="session", content="Later")
    history = await runtime.history(session_id="session")
    await runtime.run_ready()
    assert await runtime.history(session_id="session") == history
    provider = Provider(model_result(content="Done"))
    runtime = assemble(
        SqliteRuntimeStore(database),
        [],
        provider=provider,
        extra=(extension,),
        config=HitlConfig(input=InputConfig()),
    )
    await runtime.submit_event(reply_to(request))
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert [event.content for event in provider.requests[0].events] == ["Original"]
