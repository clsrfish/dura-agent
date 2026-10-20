import pytest
from execution_helpers import model_result
from pydantic import ValidationError
from test_child_operations import Provider, assemble, call, pending

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.core.execution import Continue, OperationRequest, Reject, Wait
from dura_agent.core.session.agent_session import AgentSession
from dura_agent.core.session.events import (
    EVENT_ADAPTER,
    ExtensionEvent,
    ModelCallAwaitingEvent,
    ModelCallFinishedEvent,
    ModelCallRequestedEvent,
    SessionStartedEvent,
    ToolCallRequestedEvent,
    UserMessageEvent,
)
from dura_agent.core.session.models import AgentSessionConfig, InterceptorBinding, SessionBinding
from dura_agent.extensions import CallContributions, Extension
from dura_agent.extensions.builtin.hitl import HitlConfig, InputConfig


def session_with_root(*sources):
    session = AgentSession.from_history(
        (
            SessionStartedEvent(
                session_id="session",
                config=AgentSessionConfig(max_operations_per_run=32),
                binding=SessionBinding(
                    interceptors=tuple(
                        InterceptorBinding(
                            hook="model_call", id=source, version="1", phases=("before",)
                        )
                        for source in sources
                    )
                ),
            ),
        )
    )
    root = ModelCallRequestedEvent(session_id="session", operation_id="root")
    return session.apply(root), root


@pytest.mark.parametrize(
    "call_request",
    [
        ModelCallRequestedEvent(session_id="session", event_id="child"),
        ToolCallRequestedEvent(session_id="session", event_id="child", name="prepare"),
    ],
)
@pytest.mark.parametrize(
    "origin",
    [
        {"parent_event_id": "parent"},
        {"child_key": "key"},
        {"source_id": "policy"},
        {"parent_event_id": "", "child_key": "key"},
        {"parent_event_id": "child", "child_key": "key"},
        {"parent_event_id": " \t", "child_key": "key"},
        {"parent_event_id": "parent", "child_key": " \t"},
        {"parent_event_id": "parent", "child_key": "key", "source_id": " \t"},
        {"parent": {"operation_id": "parent", "operation_fingerprint": "copied", "key": "key"}},
    ],
)
def test_call_origin_requires_a_parent_request_and_child_key(call_request, origin):
    with pytest.raises(ValidationError):
        EVENT_ADAPTER.validate_python(call_request.model_dump(mode="python") | origin)


@pytest.mark.parametrize("kind", ["model", "tool"])
@pytest.mark.parametrize(
    "field,value",
    [
        ("parent_event_id", None),
        ("parent_event_id", ["invalid"]),
        ("parent_event_id", "child"),
        ("child_key", None),
        ("child_key", " \t"),
        ("source_id", " \t"),
        ("source_id", ["invalid"]),
    ],
)
def test_session_rejects_unvalidated_child_origins_atomically(kind, field, value):
    session, root = session_with_root("policy")
    request_type = ModelCallRequestedEvent if kind == "model" else ToolCallRequestedEvent
    child = request_type(
        session_id="session",
        event_id="child",
        parent_event_id=root.event_id,
        child_key="key",
        source_id="policy",
        **({"name": "prepare"} if kind == "tool" else {}),
    ).model_copy(update={field: value})
    history = session.history
    scheduler = session.scheduler.model_dump()
    with pytest.raises(ValueError, match=r"parent|origin"):
        session.apply(UserMessageEvent(session_id="session", content="valid"), child)
    with pytest.raises(ValueError, match=r"parent|origin"):
        AgentSession.from_history((*history, child))
    assert session.history == history
    assert session.scheduler.model_dump() == scheduler
    assert session.operations[root.operation_id].children == []


def test_parent_lookup_rejects_a_foreign_child():
    session, root = session_with_root()
    child = ModelCallRequestedEvent(
        session_id="foreign", parent_event_id=root.event_id, child_key="key"
    )
    with pytest.raises(ValueError, match="different Session"):
        session.parent_request(child)


def test_child_call_sites_are_scoped_to_the_parent_and_creator():
    session, root = session_with_root("first", "second")
    for source_id in (None, "first", "second"):
        child = ModelCallRequestedEvent(
            session_id="session",
            parent_event_id=root.event_id,
            child_key="same",
            source_id=source_id,
        )
        session = session.apply(child)
        duplicate = child.model_copy(update={"event_id": "duplicate", "operation_id": "duplicate"})
        with pytest.raises(ValueError, match="child call site already exists"):
            session.apply(duplicate)
    children = session.operations[root.operation_id].children
    assert [child.source_id for child in children] == [None, "first", "second"]
    assert all(session.parent_request(child) == root for child in children)
    assert (
        AgentSession.from_history(session.history).operations[root.operation_id].children
        == children
    )


@pytest.mark.parametrize("target", ["child", "wait"])
@pytest.mark.parametrize("fault", ["unknown", "wrong-hook", "wrong-phase", "ambiguous"])
def test_child_and_wait_sources_require_one_before_binding_in_the_parent_hook(target, fault):
    session, root = session_with_root()
    binding = InterceptorBinding(
        hook="tool_call" if fault == "wrong-hook" else "model_call",
        id="policy",
        version="1",
        phases=("after",) if fault == "wrong-phase" else ("before",),
    )
    bindings = () if fault == "unknown" else (binding,)
    if fault == "ambiguous":
        bindings += (binding.model_copy(update={"version": "2"}),)
    creation = session.history[0].model_copy(
        update={"binding": SessionBinding(interceptors=bindings)}
    )
    session = AgentSession.from_history((creation, root))
    child = ModelCallRequestedEvent(
        session_id="session",
        parent_event_id=root.event_id,
        child_key="key",
        source_id="policy" if target == "child" else None,
    )
    event = child
    if target == "wait":
        session = session.apply(child)
        event = ModelCallAwaitingEvent(
            session_id="session",
            operation_id=root.operation_id,
            operation_fingerprint=root.fingerprint,
            dependencies=(child.event_id,),
            source_id="policy",
        )
    with pytest.raises(ValueError, match=r"one binding|support before"):
        session.apply(event)
    assert session.active_operation.waiting_on is None


@pytest.mark.parametrize("field", ["id", "version"])
@pytest.mark.parametrize("value", ["", " \t"])
def test_interceptor_binding_identity_is_nonblank(field, value):
    with pytest.raises(ValidationError):
        InterceptorBinding(
            **{"hook": "model_call", "id": "policy", "version": "1", "phases": ("before",)}
            | {field: value}
        )


@pytest.mark.parametrize("dependencies", [("",), (" \t",), ("a", "a"), (None,), (1,)])
def test_dependencies_reject_invalid_event_ids(dependencies):
    with pytest.raises(ValidationError):
        UserMessageEvent(session_id="session", content="hello", dependencies=dependencies)
    with pytest.raises(ValidationError):
        Wait(dependencies=dependencies)


def test_dependencies_reject_self_reference_and_empty_waits():
    with pytest.raises(ValidationError, match="itself"):
        UserMessageEvent(
            session_id="session", event_id="same", content="hello", dependencies=("same",)
        )
    with pytest.raises(ValidationError):
        Wait(dependencies=())


def test_generic_fact_dependencies_are_checked_without_mutating_history():
    session, root = session_with_root()
    creation = session.history[0]
    fact = UserMessageEvent(
        session_id="session", content="queued", dependencies=(creation.event_id,)
    )
    session = session.apply(fact)
    assert EVENT_ADAPTER.validate_json(fact.model_dump_json()) == fact
    before = session.history
    before_progress = session.scheduler.model_dump()
    for dependencies in (("absent",), (root.event_id,)):
        invalid = UserMessageEvent(
            session_id="session", content="premature", dependencies=dependencies
        )
        with pytest.raises(ValueError, match=r"dependency|dependencies"):
            session.apply(*(UserMessageEvent(session_id="session", content="valid"), invalid))
    assert session.history == before
    assert session.scheduler.model_dump() == before_progress


@pytest.mark.parametrize("include_first", [False, True])
def test_child_request_dependencies_schedule_an_earlier_sibling_before_the_child(include_first):
    session, root = session_with_root()
    first = ModelCallRequestedEvent(
        session_id="session",
        operation_id="first",
        prompt="First",
        parent_event_id=root.event_id,
        child_key="first",
    )
    second = ModelCallRequestedEvent(
        session_id="session",
        operation_id="second",
        prompt="Second",
        dependencies=(first.event_id,),
        parent_event_id=root.event_id,
        child_key="second",
    )
    waiting = ModelCallAwaitingEvent(
        session_id="session",
        operation_id=root.operation_id,
        operation_fingerprint=root.fingerprint,
        dependencies=(first.event_id, second.event_id) if include_first else (second.event_id,),
    )
    session = session.apply(first, second, waiting)
    assert session.next_operation() == first
    assert len(session.scheduler.parents) == (1 if include_first else 2)
    session = session.apply(
        ModelCallFinishedEvent(
            session_id="session",
            operation_id="first",
            content="One",
        ),
    )
    restored = AgentSession.from_history(session.history)
    assert restored.next_operation() == second
    assert restored.operations["root"].waiting_on == waiting
    assert restored.operations["second"].waiting_on is None
    restored = restored.apply(
        ModelCallFinishedEvent(
            session_id="session",
            operation_id="second",
            content="Two",
        ),
    )
    assert restored.next_operation() == root
    assert restored.operations["root"].waiting_on is None
    assert not restored.scheduler.parents
    restored = restored.apply(
        ModelCallFinishedEvent(
            session_id="session",
            operation_id="root",
            content="Done",
            dependencies=(first.event_id, second.event_id),
        ),
    )
    assert restored.scheduler.requests == {}


def test_child_cannot_depend_on_its_own_parent_or_a_future_request():
    session, root = session_with_root()
    for dependency in (root.event_id, "future-child"):
        child = ModelCallRequestedEvent(
            session_id="session",
            prompt="Circular",
            dependencies=(dependency,),
            parent_event_id=root.event_id,
            child_key="child",
        )
        with pytest.raises(ValueError, match=r"siblings|unknown or future"):
            session.apply(*(child,))
    assert session.next_operation() == root and len(session.operations) == 1


@pytest.mark.parametrize("request_version,source_id", [("1", "another"), ("2", "original")])
def test_extension_dependencies_belong_to_the_bound_waiting_interceptor(request_version, source_id):
    session, root = session_with_root("original", "another")
    request = ExtensionEvent(
        session_id="session",
        operation_id=root.operation_id,
        source_id="original",
        source_version=request_version,
        hook="model_call",
        phase="interception",
        name="request",
        value=None,
        reply_name="answer",
        reply_version=1,
    )
    session = session.apply(request)
    wait = ModelCallAwaitingEvent(
        session_id="session",
        operation_id=root.operation_id,
        operation_fingerprint=root.fingerprint,
        dependencies=(request.event_id,),
        source_id=source_id,
    )
    with pytest.raises(ValueError, match="own unanswered request"):
        session.apply(*(wait,))
    child = ModelCallRequestedEvent(
        session_id="session",
        prompt="Child",
        dependencies=(request.event_id,),
        parent_event_id=root.event_id,
        child_key="child",
        source_id=source_id,
    )
    with pytest.raises(ValueError, match="creator"):
        session.apply(*(child,))
    assert session.active_operation.waiting_on is None
    assert not session.active_operation.children


def test_interceptor_wait_requires_pending_dependencies_other_than_its_own_call():
    session, root = session_with_root("check")
    for dependency in (session.history[0].event_id, root.event_id):
        wait = ModelCallAwaitingEvent(
            session_id="session",
            operation_id=root.operation_id,
            operation_fingerprint=root.fingerprint,
            dependencies=(dependency,),
            source_id="check",
        )
        with pytest.raises(ValueError, match=r"unfinished dependency|unfinished direct child"):
            session.apply(*(wait,))
    assert session.active_operation.waiting_on is None


def make_runtime(store, policy, effects, provider):
    return assemble(
        store,
        effects,
        provider=provider,
        config=HitlConfig(input=InputConfig()),
        extra=(
            Extension(
                id=policy.id,
                version=policy.version,
                tool_call=CallContributions(interceptors=(policy,)),
            ),
        ),
    )


class TwoReplies:
    id, version, binding, phases = "two-replies", "1", {}, ("before",)

    def __init__(self):
        self.checks = 0

    async def intercept(self, context):
        if context.operation.name != "effect":
            return Continue()
        self.checks += 1
        requests = [
            event
            for event in context.events
            if event.source_id == self.id and event.reply_name is not None
        ]
        if not requests:
            requests = [
                context.event(name, {}, reply_name="answered", reply_version=2)
                for name in ("first", "second")
            ]
            return Wait(
                dependencies=tuple(event.event_id for event in requests), events=tuple(requests)
            )
        answers = [
            event
            for event in context.events
            if event.in_reply_to in {request.event_id for request in requests}
        ]
        assert len(answers) == 2
        return Continue() if all(event.value for event in answers) else Reject(reason="Not allowed")


@pytest.mark.parametrize("allowed", [False, True])
async def test_multiple_replies_resume_only_after_all_commit_across_restart(tmp_path, allowed):
    database = tmp_path / "runtime.db"
    store = SqliteRuntimeStore(database)
    policy, effects = TwoReplies(), []
    provider = Provider(call(), model_result(content="Done"))
    runtime = make_runtime(store, policy, effects, provider)
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    first, second = [event for event in session.extension_events if event.reply_name]
    waiting = session.active_operation.waiting_on
    assert waiting.dependencies == (first.event_id, second.event_id)
    assert not effects and policy.checks == 1
    await runtime.submit_event(second.reply("answered", allowed, data_version=2))
    await store.rebuild_scheduling_projection()
    await runtime.run_ready()
    assert not effects and policy.checks == 1
    assert not await store.ready_sessions()
    session = await runtime.restore(session_id="session")
    assert session.active_operation.waiting_on == waiting
    assert session.scheduler.reply_dependencies == (first.event_id,)
    store = SqliteRuntimeStore(database)
    runtime = make_runtime(store, policy, effects, provider)
    await store.initialize()
    await store.rebuild_scheduling_projection()
    assert not (
        await runtime.submit_event(second.reply("answered", allowed, data_version=2))
    ).created
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).history == session.history
    await runtime.submit_event(first.reply("answered", True, data_version=2))
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert effects == (["effect"] if allowed else [])
    assert policy.checks == 2 and len(provider.requests) == 2
    session = await runtime.restore(session_id="session")
    assert session.scheduler.requests == {}
    assert session.operations["effect"].waits == [waiting]


class MixedChecks:
    id, version, binding, phases = "mixed-checks", "1", {}, ("before",)

    def __init__(self):
        self.checks = 0

    async def intercept(self, context):
        if context.operation.name != "effect":
            return Continue()
        self.checks += 1
        child = context.child("question")
        if child is None:
            question = ToolCallRequestedEvent(
                session_id=context.session_id, name="ask_user", arguments={"prompt": "Allow?"}
            )
            request = context.event("check", {}, reply_name="checked", reply_version=1)
            return Wait(
                dependencies=(question.event_id, request.event_id),
                events=(request,),
                children=(OperationRequest(key="question", operation=question),),
            )
        assert child.finished
        reply = next(
            event
            for event in context.events
            if event.source_id == self.id and event.phase == "input"
        )
        if child.result.result != "yes" or reply.value is not True:
            return Reject(reason="Not allowed")
        return Continue()


@pytest.mark.parametrize("reply_first", [False, True])
@pytest.mark.parametrize("answer", ["yes", "no"])
async def test_mixed_dependencies_keep_parent_suspended_until_both_finish(
    tmp_path, reply_first, answer
):
    database = tmp_path / "runtime.db"
    store = SqliteRuntimeStore(database)
    policy, effects = MixedChecks(), []
    provider = Provider(call(), model_result(content="Done"))
    runtime = make_runtime(store, policy, effects, provider)
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    question = await pending(runtime)
    session = await runtime.restore(session_id="session")
    request = next(event for event in session.extension_events if event.reply_name)
    waiting = session.operations["effect"].waiting_on
    assert len(waiting.dependencies) == 2

    async def submit_child():
        await runtime.submit_tool_result(
            session_id="session",
            request_id=question.request.request_id,
            tool_call_id=question.tool_call_id,
            result=answer,
        )

    async def submit_reply():
        await runtime.submit_event(request.reply("checked", True))

    await (submit_reply() if reply_first else submit_child())
    await store.rebuild_scheduling_projection()
    await runtime.run_ready()
    assert policy.checks == 1 and not effects
    session = await runtime.restore(session_id="session")
    assert session.operations["effect"].waiting_on == waiting
    store = SqliteRuntimeStore(database)
    runtime = make_runtime(store, policy, effects, provider)
    await store.initialize()
    await store.rebuild_scheduling_projection()
    await (submit_child() if reply_first else submit_reply())
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert effects == (["effect"] if answer == "yes" else [])
    assert policy.checks == 2 and len(provider.requests) == 2
    assert (await runtime.restore(session_id="session")).scheduler.requests == {}


@pytest.mark.parametrize("reply_first", [False, True])
async def test_mixed_dependencies_keep_unknown_child_blocked_until_confirmation(
    tmp_path, reply_first
):
    database = tmp_path / "runtime.db"
    store = SqliteRuntimeStore(database)
    policy, effects = MixedChecks(), []
    provider = Provider(call(), model_result(content="Done"))
    runtime = make_runtime(store, policy, effects, provider)
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    question = await pending(runtime)
    session = await runtime.restore(session_id="session")
    request = next(event for event in session.extension_events if event.reply_name)
    await runtime.submit_tool_result(
        session_id="session",
        request_id=question.request.request_id,
        tool_call_id=question.tool_call_id,
        outcome="unknown",
        result="yes",
    )
    await runtime.run(session_id="session")
    assert (await runtime.restore(session_id="session")).active_operation.blocked
    if reply_first:
        await runtime.submit_event(request.reply("checked", True))
    store = SqliteRuntimeStore(database)
    runtime = make_runtime(store, policy, effects, provider)
    await store.initialize()
    await store.rebuild_scheduling_projection()
    history = await runtime.history(session_id="session")
    await runtime.run_ready()
    assert await runtime.history(session_id="session") == history
    assert not effects and policy.checks == 1
    await runtime.resolve_operation(
        session_id="session",
        operation_id=question.operation_id,
        outcome="succeeded",
        result="yes",
    )
    session = await runtime.restore(session_id="session")
    assert session.operations["effect"].waiting_on is not None
    assert not effects and policy.checks == 1
    if not reply_first:
        await runtime.run_ready()
        assert (await runtime.restore(session_id="session")).history == session.history
        await runtime.submit_event(request.reply("checked", True))
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert effects == ["effect"] and policy.checks == 2
    assert len(provider.requests) == 2
    assert (await runtime.restore(session_id="session")).scheduler.requests == {}


@pytest.mark.parametrize("queued", [False, True])
async def test_child_request_can_wait_for_its_creators_reply_before_running(tmp_path, queued):
    checks = []

    class Prepare:
        id, version, binding, phases = "prepare", "1", {}, ("before",)

        async def intercept(self, context):
            checks.append(context.operation.name)
            if context.operation.name != "effect" or context.child("question") is not None:
                return Continue()
            request = context.event("prepare", {}, reply_name="prepared", reply_version=1)
            child = ToolCallRequestedEvent(
                session_id=context.session_id,
                name="ask_user",
                arguments={"prompt": "Proceed?"},
                dependencies=(request.event_id,),
            )
            children = (OperationRequest(key="question", operation=child),)
            if queued:
                earlier = ToolCallRequestedEvent(
                    session_id=context.session_id,
                    name="ask_user",
                    arguments={"prompt": "Earlier?"},
                )
                children = (OperationRequest(key="earlier", operation=earlier), *children)
            return Wait(
                dependencies=tuple(item.operation.event_id for item in children),
                events=(request,),
                children=children,
            )

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    policy, effects = Prepare(), []
    provider = Provider(call(), model_result(content="Done"))
    runtime = make_runtime(store, policy, effects, provider)
    await runtime.initialize()
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    request = session.extension_events[0]
    child = session.operations[session.operations["effect"].children[-1].operation_id]
    assert child.waiting_on == child.requested and child.dispatch is None
    assert checks == (["effect", "ask_user"] if queued else ["effect"])
    assert session.scheduler.reply_dependencies == (request.event_id,)
    await runtime.submit_event(request.reply("prepared", True))
    await store.rebuild_scheduling_projection()
    await runtime.run_ready()
    assert checks == ["effect", "ask_user"] and not effects
    if queued:
        earlier = await pending(runtime)
        assert earlier.request.arguments["prompt"] == "Earlier?"
        await runtime.submit_tool_result(
            session_id="session",
            request_id=earlier.request.request_id,
            tool_call_id=earlier.tool_call_id,
            result="yes",
        )
        await store.rebuild_scheduling_projection()
        await runtime.run_ready()
        assert checks == ["effect", "ask_user", "ask_user"] and not effects
    question = await pending(runtime)
    assert question.request.arguments["prompt"] == "Proceed?"
    runtime = make_runtime(store, policy, effects, provider)
    await runtime.submit_tool_result(
        session_id="session",
        request_id=question.request.request_id,
        tool_call_id=question.tool_call_id,
        result="yes",
    )
    await runtime.run_ready()
    assert (await runtime.restore(session_id="session")).next_operation() is None
    assert checks == ["effect", *(["ask_user"] * (2 if queued else 1)), "effect"]
    assert effects == ["effect"]
    assert (await runtime.restore(session_id="session")).scheduler.requests == {}


async def test_store_rejects_dependencies_from_another_session_atomically(tmp_path):
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    await store.initialize()
    foreign = SessionStartedEvent(
        session_id="foreign", config=AgentSessionConfig(max_operations_per_run=10)
    )
    await store.create_session(event=foreign)
    await store.create_session(
        event=SessionStartedEvent(
            session_id="session", config=AgentSessionConfig(max_operations_per_run=10)
        )
    )
    assert await store.acquire_run(session_id="session", owner="owner", lease_seconds=60)
    with pytest.raises(ValueError, match="unknown or future"):
        await store.append(
            session_id="session",
            owner="owner",
            lease_seconds=60,
            expected_next_index=1,
            events=(
                UserMessageEvent(session_id="session", content="valid"),
                UserMessageEvent(
                    session_id="session", content="invalid", dependencies=(foreign.event_id,)
                ),
            ),
        )
    assert len(await store.read_history(session_id="session")) == 1


@pytest.mark.parametrize(
    "reference",
    ["unknown", "future", "non-request", "foreign", "finished", "queued", "suspended", "blocked"],
)
async def test_session_and_store_reject_invalid_parent_references_atomically(tmp_path, reference):
    session, root = session_with_root()
    future = ModelCallRequestedEvent(session_id="session")
    foreign = ModelCallRequestedEvent(session_id="foreign", operation_id=root.operation_id)
    parent_id = root.event_id
    if reference in ("unknown", "future", "non-request", "foreign"):
        parent_id = {
            "unknown": "missing",
            "future": future.event_id,
            "non-request": session.history[0].event_id,
            "foreign": foreign.event_id,
        }[reference]
    elif reference == "finished":
        session = session.apply(
            ModelCallFinishedEvent(
                session_id="session", operation_id=root.operation_id, content="Done"
            )
        )
    elif reference == "blocked":
        session = session.apply(
            ModelCallAwaitingEvent(
                session_id="session",
                operation_id=root.operation_id,
                operation_fingerprint=root.fingerprint,
                dependencies=(root.event_id,),
                error="Needs confirmation",
            )
        )
    else:
        queued = ModelCallRequestedEvent(
            session_id="session", parent_event_id=root.event_id, child_key="queued"
        )
        session = session.apply(queued)
        if reference == "queued":
            parent_id = queued.event_id
        else:
            session = session.apply(
                ModelCallAwaitingEvent(
                    session_id="session",
                    operation_id=root.operation_id,
                    operation_fingerprint=root.fingerprint,
                    dependencies=(queued.event_id,),
                )
            )
    child = ModelCallRequestedEvent(
        session_id="session", parent_event_id=parent_id, child_key="invalid"
    )
    events = (UserMessageEvent(session_id="session", content="rollback"), child)
    if reference == "future":
        events += (future,)
    with pytest.raises(ValueError, match="parent"):
        session.apply(*events)
    with pytest.raises(ValueError, match="parent"):
        AgentSession.from_history((*session.history, *events))

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    await store.initialize()
    await store.create_session(
        event=SessionStartedEvent(session_id="foreign", config=session.config)
    )
    assert await store.acquire_run(session_id="foreign", owner="owner", lease_seconds=60)
    await store.append(
        session_id="foreign",
        owner="owner",
        lease_seconds=60,
        expected_next_index=1,
        events=(foreign,),
    )
    await store.create_session(event=session.history[0])
    assert await store.acquire_run(session_id="session", owner="owner", lease_seconds=60)
    await store.append(
        session_id="session",
        owner="owner",
        lease_seconds=60,
        expected_next_index=1,
        events=session.history[1:],
    )
    before = await store.read_history(session_id="session")
    with pytest.raises(ValueError, match="parent"):
        await store.append(
            session_id="session",
            owner="owner",
            lease_seconds=60,
            expected_next_index=len(before),
            events=events,
        )
    assert await store.read_history(session_id="session") == before
    await store.release_run(session_id="session", owner="owner")
    ready = await store.ready_sessions()
    assert ("session" in ready) == (reference not in ("finished", "blocked"))
    await store.rebuild_scheduling_projection()
    assert await store.ready_sessions() == ready
