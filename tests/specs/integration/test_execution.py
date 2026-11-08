from dataclasses import dataclass

import pytest

from duraagent.harness.domain import (
    ContributedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelSettings,
    PrerequisitesRequiredEvent,
    Profile,
    QuestionEvent,
    SessionChoices,
    UserInputEvent,
)
from duraagent.harness.extensions.api import (
    BoundTool,
    CallContributions,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
    ToolDefinition,
)
from duraagent.harness.runtime import (
    AnswerRejectedError,
    ChildCallRequest,
    Continue,
    ModelResponse,
    Reject,
    SessionAlreadyExistsError,
    Wait,
    create_runtime_for_profile,
)
from duraagent.harness.testing import MockModelProvider


class InterceptorStub:
    id = "policy"
    version = "1"

    @property
    def binding(self):
        return {}

    def __init__(self, decide, phases=("before", "after")):
        self.decide = decide
        self.phases = phases

    async def intercept(self, context):
        return self.decide(context)


def policy_extension(policy):
    return Extension(id="policy", version="1", model_call=CallContributions(interceptors=(policy,)))


def response(content="done"):
    return ModelResponse(session_id="template", call_id="template", content=content)


@pytest.mark.spec("POL-001")
def test_wait_requires_a_real_prerequisite():
    """Given a suspension decision, when no prerequisite is specified, then it is invalid."""
    with pytest.raises(ValueError):
        Wait(dependencies=())


@pytest.mark.spec("POL-001", "DEP-006")
@pytest.mark.diagram(
    "harness-runtime-execution-recovery:reject",
    "harness-domain-call-state-machine:rejection",
    "harness-call-progress:reject",
)
async def test_rejection_commits_events_and_abandons_children_without_model_execution(make_runtime):
    """Given queued child work, when a later policy rejects, then parent and child fail together."""

    def propose(context):
        child = ModelCallRequestEvent(session_id=context.session_id, prompt="Prepare")
        return Continue(children=(ChildCallRequest(key="prepare", request=child),))

    first = InterceptorStub(propose, phases=("before",))
    second = InterceptorStub(
        lambda context: Reject(
            reason="Not permitted", events=(context.event("denied", {"reason": "policy"}),)
        ),
        phases=("before",),
    )
    second.id = "deny"
    extension = Extension(
        id="policies", version="1", model_call=CallContributions(interceptors=(first, second))
    )
    provider = MockModelProvider([])
    runtime, _ = await make_runtime(provider, extensions=(extension,))
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    assert provider.requests == []
    assert len(session.calls) == 2
    assert all(call.outcome == "failed" for call in session.calls.values())
    parent = next(call for call in session.calls.values() if call.parent is None)
    child = next(call for call in session.calls.values() if call.parent is not None)
    assert child.result.causation_id == parent.result.event_id
    assert session.contributed_events[-1].name == "denied"
    assert session.active_call is None


@pytest.mark.spec("POL-001", "POL-002", "SES-004", "DEP-003", "ARC-001")
@pytest.mark.architecture("Runtime")
@pytest.mark.terms("Answer", "Policy")
@pytest.mark.diagram(
    "harness-domain-model:policy",
    "harness-domain-model:questions",
    "harness-domain-question-state-machine:answer",
    "harness-runtime-execution-recovery:wait",
    "harness-runtime-execution-recovery:continue",
    "harness-runtime-execution-recovery:prerequisite-wait",
    "harness-call-progress:policy",
    "harness-call-progress:wait",
)
@pytest.mark.parametrize("approved", [False, True])
async def test_wait_reenters_policy_and_only_committed_reply_allows_execution(
    make_runtime, approved
):
    """Given a policy wait, when a reply commits after restart, then the policy decides again."""
    phases = []

    def decide(context):
        phases.append(context.phase)
        if context.phase == "after":
            return Continue(events=(context.event("usage", {"calls": 1}),))
        answer = next((event for event in context.events if event.name == "approved"), None)
        if answer is not None:
            return Continue() if answer.value else Reject(reason="Permission denied")
        inquiry = context.question("approval", None, answer_kind="approved", answer_version=1)
        return Wait(events=(inquiry,), dependencies=(inquiry.event_id,))

    extension = policy_extension(InterceptorStub(decide))
    provider = MockModelProvider([response()])
    runtime, _ = await make_runtime(provider, extensions=(extension,))
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    suspended = await runtime.restore(session_id="session")
    inquiry = suspended.required_questions[0]
    assert provider.requests == [] and phases == ["before"]
    await runtime.run(session_id="session")
    assert phases == ["before"]
    resumed, _ = await make_runtime(provider, extensions=(extension,))
    assert (await resumed.restore(session_id="session")).history == suspended.history
    assert phases == ["before"]
    await resumed.submit_event(inquiry.answer("approved", approved))
    assert (await resumed.restore(session_id="session")).active_call.dependency_wait is not None
    await resumed.run(session_id="session")
    finished = await resumed.restore(session_id="session")
    assert phases == ["before", "before"] + (["after"] if approved else [])
    assert len(provider.requests) == int(approved)
    assert finished.active_call is None
    assert isinstance(finished.history[-1], ModelResultEvent)
    assert finished.history[-1].outcome == ("succeeded" if approved else "failed")
    assert [event.name for event in finished.contributed_events].count("usage") == int(approved)


@pytest.mark.spec("POL-002", "RUN-004")
@pytest.mark.diagram(
    "harness-domain-model:policy",
    "harness-call-progress:after",
    "harness-runtime-execution-recovery:after-failure",
)
@pytest.mark.parametrize(
    "violation", ["reject", "wait", "child", "change-result", "question", "answer", "lifecycle"]
)
async def test_after_policy_cannot_retroactively_control_execution(make_runtime, violation):
    """Given output, when after-policy is invalid, then the output remains recoverable."""

    def decide(context):
        if violation == "change-result":
            object.__setattr__(context.result, "content", "Rewritten")
            return Continue()
        if violation == "reject":
            return Reject(reason="Too late")
        if violation == "wait":
            return Wait(dependencies=(context.request.event_id,))
        if violation == "lifecycle":
            return Continue(events=(ModelCallRequestEvent(session_id=context.session_id),))
        if violation in {"question", "answer"}:
            question = context.question("late", None, answer_kind="answer", answer_version=1)
            return Continue(
                events=(question if violation == "question" else question.answer("answer", True),)
            )
        return Continue(
            children=(
                ChildCallRequest(
                    key="late", request=ModelCallRequestEvent(session_id=context.session_id)
                ),
            )
        )

    provider = MockModelProvider([response("Original")])
    extension = policy_extension(InterceptorStub(decide, phases=("after",)))
    runtime, _ = await make_runtime(provider, extensions=(extension,))
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises((TypeError, ValueError)):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    assert len(provider.requests) == 1
    assert session.active_call.blocked and session.active_call.result is None
    await runtime.confirm_outcome(
        session_id="session",
        call_id=session.active_call.request.call_id,
        outcome="succeeded",
        result="Original",
    )
    assert (await runtime.restore(session_id="session")).history[-1].content == "Original"


@pytest.mark.spec("MOD-002")
@pytest.mark.diagram("harness-call-progress:policy")
async def test_policy_cannot_mutate_the_prepared_model_input(make_runtime):
    """Given bound input, when policy changes it, then Provider execution is prevented."""

    def decide(context):
        object.__setattr__(context.model_input, "system_prompt", "Rewritten")
        return Continue()

    provider = MockModelProvider([])
    runtime, _ = await make_runtime(
        provider, extensions=(policy_extension(InterceptorStub(decide, phases=("before",))),)
    )
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(ValueError):
        await runtime.run(session_id="session")
    assert provider.requests == []
    session = await runtime.restore(session_id="session")
    assert next(iter(session.calls.values())).outcome == "failed"


@pytest.mark.spec("PRO-002")
@pytest.mark.terms("Profile", "Session")
@pytest.mark.diagram("harness-domain-model:profile")
async def test_restore_keeps_creation_settings_and_rejects_changed_execution_binding(make_runtime):
    """Given a stored Session, when defaults change, then its original settings still apply."""
    original = SessionChoices(max_operations_per_run=3, system_prompt="Original")
    runtime, _ = await make_runtime(MockModelProvider([]), config=original)
    await runtime.create_session(session_id="session", metadata={"title": "Original"})
    changed = SessionChoices(max_operations_per_run=9, system_prompt="Changed")
    resumed, _ = await make_runtime(MockModelProvider([]), config=changed)
    restored = await resumed.restore(session_id="session")
    assert restored.config == original and restored.metadata == {"title": "Original"}
    assert (await resumed.create_session(session_id="new")).config == changed
    incompatible, _ = await make_runtime(
        MockModelProvider([]),
        extensions=(policy_extension(InterceptorStub(lambda context: Continue())),),
    )
    with pytest.raises(ValueError):
        await incompatible.restore(session_id="session")


@pytest.mark.spec("RUN-008")
@pytest.mark.diagram("harness-runtime-execution-recovery:creation")
async def test_storage_creation_reports_one_winner_without_replacing_initial_choices(
    make_store, make_session
):
    """Given one identity, when distinct creations compete for it, then only the first persists."""
    first = make_session(metadata={"title": "Original"}).history[0]
    second = make_session(metadata={"title": "Changed"}).history[0]
    store = make_store()
    await store.initialize()
    assert await store.create_session(event=first) is True
    resumed = make_store()
    assert await resumed.create_session(event=second) is False
    assert tuple(entry.event for entry in await resumed.read_history(session_id="session")) == (
        first,
    )


@pytest.mark.spec("RUN-008", "PRO-002")
@pytest.mark.diagram("harness-runtime-execution-recovery:creation")
async def test_strict_creation_rejects_existence_before_execution_binding_mismatch(make_runtime):
    """Given a stored Session, when a differently bound creator requests it, then reject reuse."""
    original, _ = await make_runtime(MockModelProvider([]))
    created = await original.create_session(session_id="session", metadata={"title": "Original"})
    other, _ = await make_runtime(
        MockModelProvider([]),
        config=SessionChoices(system_prompt="Changed"),
        extensions=(policy_extension(InterceptorStub(lambda context: Continue())),),
    )
    with pytest.raises(SessionAlreadyExistsError):
        await other.create_session(
            session_id="session", metadata={"title": "Changed"}, exist_ok=False
        )
    assert (await original.inspect(session_id="session")).history == created.history
    assert (
        await original.create_session(session_id="session", metadata={"title": "Ignored"})
    ).history == created.history


@pytest.mark.spec("RUN-009")
@pytest.mark.diagram("harness-runtime-execution-recovery:inspection")
async def test_inspection_observes_pending_or_committed_input_without_executing(make_runtime):
    """Given queued input and an owner, when an incompatible reader inspects, then only read."""
    provider = MockModelProvider([response()])
    writer, store = await make_runtime(provider)
    await writer.submit_message(session_id="session", content="Work", event_id="input")
    reader, _ = await make_runtime(
        MockModelProvider([]),
        extensions=(policy_extension(InterceptorStub(lambda context: Continue())),),
    )
    before = await store.read_snapshot(session_id="session")
    assert await store.acquire_run(session_id="session", owner="held", lease_seconds=60)
    try:
        session, pending = await reader.inspect_state(session_id="session")
        assert session.history == tuple(entry.event for entry in before.history)
        assert pending == before.pending_inputs
        assert [event.event_id for event in pending] == ["input"]
        assert "input" not in {event.event_id for event in session.history}
        assert provider.requests == []
        assert await store.read_snapshot(session_id="session") == before
        assert not await store.acquire_run(session_id="session", owner="other", lease_seconds=60)
    finally:
        await store.release_run(session_id="session", owner="held")
    await writer.run(session_id="session")
    completed, pending = await reader.inspect_state(session_id="session")
    assert pending == ()
    assert "input" in {event.event_id for event in completed.history}
    assert completed.history[-1].content == "done"
    assert len(provider.requests) == 1


@pytest.mark.spec("RUN-001", "DEP-003")
@pytest.mark.diagram("harness-runtime-execution-recovery:admission")
async def test_conflicting_answer_is_rejected_against_an_already_pending_answer(make_runtime):
    """Given a queued Answer, when another arrives before execution, then admission rejects it."""

    def decide(context):
        if any(event.name == "approved" for event in context.events):
            return Continue()
        question = context.question("approval", None, answer_kind="approved", answer_version=1)
        return Wait(events=(question,), dependencies=(question.event_id,))

    extension = policy_extension(InterceptorStub(decide, phases=("before",)))
    provider = MockModelProvider([response()])
    runtime, store = await make_runtime(provider, extensions=(extension,))
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    question = (await runtime.restore(session_id="session")).required_questions[0]
    first = question.answer("approved", True)
    second = question.answer("approved", False)
    await runtime.submit_event(first)
    resumed, _ = await make_runtime(provider, extensions=(extension,))
    with pytest.raises(AnswerRejectedError):
        await resumed.submit_event(second)
    await resumed.submit_event(first)
    assert [event.event_id for event in await store.pending_inputs(session_id="session")] == [
        first.event_id
    ]
    await resumed.run(session_id="session")
    finished = await resumed.restore(session_id="session")
    assert first.event_id in {event.event_id for event in finished.history}
    assert second.event_id not in {event.event_id for event in finished.history}
    assert finished.history[-1].content == "done" and len(provider.requests) == 1


@pytest.mark.spec("PRO-001", "PRO-002")
@pytest.mark.terms("Profile", "Session")
@pytest.mark.diagram("harness-domain-model:profile")
async def test_profile_choices_initialize_sessions_without_owning_their_lifetime(
    make_store, altered
):
    """Given a reusable Profile, when its choices change, then existing Sessions keep theirs."""
    profile = Profile(
        name="assistant",
        system_prompt="Original instructions",
        model=ModelSettings(name="original-model"),
    )
    store = make_store("profiles")
    provider = MockModelProvider([response()])
    original = create_runtime_for_profile(
        store=store, tool_executions=store, provider=provider, profile=profile
    )
    await original.initialize()
    first = await original.create_session(session_id="first")
    second = await original.create_session(session_id="second")
    assert first.session_id != second.session_id
    assert first.config == second.config
    assert first.config.system_prompt == profile.system_prompt
    assert first.config.model == profile.model
    changed = altered(profile, {"system_prompt": "New instructions"})
    replacement_provider = MockModelProvider([response()])
    replacement = create_runtime_for_profile(
        store=store, tool_executions=store, provider=replacement_provider, profile=changed
    )
    await replacement.initialize()
    third = await replacement.create_session(session_id="third")
    assert third.config.system_prompt == "New instructions"
    assert (await original.restore(session_id="first")).config == first.config
    assert (await replacement.restore(session_id="first")).config == first.config
    await replacement.submit_message(session_id="first", content="Work")
    await replacement.run(session_id="first")
    assert replacement_provider.requests[0].system_prompt == "Original instructions"
    assert replacement_provider.requests[0].model == profile.model
    assert provider.requests == []
    assert (await original.restore(session_id="second")).calls == {}


@pytest.mark.spec("RUN-001")
@pytest.mark.diagram("harness-runtime-execution-recovery:admission")
async def test_input_admission_is_durable_and_first_payload_wins(make_runtime):
    """Given accepted input, when retried and processed after restart, then it executes once."""
    runtime, _ = await make_runtime(MockModelProvider([]))
    first = await runtime.submit_message(session_id="session", event_id="input", content="Original")
    duplicate = await runtime.submit_message(
        session_id="session", event_id="input", content="Replacement"
    )
    assert first.created and (not duplicate.created)
    assert duplicate.item == first.item
    assert not any(
        isinstance(event, UserInputEvent)
        for event in (await runtime.restore(session_id="session")).history
    )
    provider = MockModelProvider([response()])
    resumed, _ = await make_runtime(provider)
    await resumed.run(session_id="session")
    assert provider.requests[0].events[0].content == "Original"
    late = await resumed.submit_message(session_id="session", event_id="input", content="Another")
    assert not late.created and late.item == first.item
    await resumed.run(session_id="session")
    assert len(provider.requests) == 1
    assert not any(
        isinstance(event, ContributedEvent)
        for event in (await resumed.restore(session_id="session")).history
    )


@pytest.mark.spec("EVT-001", "RUN-001")
async def test_blank_input_identity_is_rejected_instead_of_allocating_a_replacement(make_runtime):
    """Given an explicitly blank identity, when admitting input, then no replacement is invented."""
    provider = MockModelProvider([])
    runtime, _ = await make_runtime(provider)
    with pytest.raises(ValueError):
        await runtime.submit_message(session_id="session", event_id="", content="Invalid input")
    await runtime.run(session_id="session")
    assert provider.requests == []


@pytest.mark.spec("RUN-006")
@pytest.mark.diagram(
    "harness-domain-call-state-machine:execution-failure", "harness-call-progress:failure"
)
async def test_definitive_provider_failure_is_final_and_not_automatically_retried(make_runtime):
    """Given a definitive provider error, when a run fails, then later runs do not repeat it."""
    provider = MockModelProvider([RuntimeError("Unavailable")])
    runtime, _ = await make_runtime(provider)
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(RuntimeError, match="Unavailable"):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    call = next(iter(session.calls.values()))
    assert call.outcome == "failed" and "Unavailable" in call.result.error
    assert await runtime.run(session_id="session") is None
    assert len(provider.requests) == 1


@pytest.mark.spec("POL-001")
@pytest.mark.diagram("harness-runtime-execution-recovery:wait", "harness-call-progress:wait")
async def test_wait_and_its_proposed_events_share_one_commit_boundary(
    make_runtime, make_store, store_proxy
):
    """Given proposed work, when its wait cannot commit, then no proposal is orphaned."""
    batches = []

    class RefuseWaitStore(store_proxy):
        async def append(self, **kwargs):
            events = kwargs["events"]
            if any(isinstance(event, PrerequisitesRequiredEvent) for event in events):
                batches.append(tuple(events))
                raise RuntimeError("wait transaction rejected")
            return await super().append(**kwargs)

    def decide(context):
        inquiry = context.question("terms", None, answer_kind="reply", answer_version=1)
        child = ModelCallRequestEvent(session_id=context.session_id, prompt="Prepare")
        return Wait(
            events=(inquiry,),
            children=(ChildCallRequest(key="prepare", request=child),),
            dependencies=(inquiry.event_id, child.event_id),
        )

    provider = MockModelProvider([])
    runtime, _ = await make_runtime(
        provider,
        store=RefuseWaitStore(make_store()),
        extensions=(policy_extension(InterceptorStub(decide, phases=("before",))),),
    )
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(RuntimeError, match="wait transaction rejected"):
        await runtime.run(session_id="session")
    assert len(batches) == 1
    assert {type(event) for event in batches[0]} == {
        QuestionEvent,
        ModelCallRequestEvent,
        PrerequisitesRequiredEvent,
    }
    session = await runtime.restore(session_id="session")
    assert session.contributed_events == [] and session.open_questions == ()
    assert len(session.calls) == 1 and provider.requests == []


@pytest.mark.spec("POL-001", "DEP-003")
@pytest.mark.terms("Child Call", "Waiting for prerequisites")
@pytest.mark.diagram("harness-call-progress:children", "harness-session-progress:progress")
async def test_permitted_child_work_must_finish_before_parent_execution(make_runtime):
    """Given permitted child work, when advancing, then the child finishes before its parent."""
    visits = []

    def decide(context):
        visits.append(
            (context.parent is not None, tuple(child.finished for child in context.children))
        )
        if context.parent is not None or context.children:
            return Continue()
        return Continue(
            children=(
                ChildCallRequest(
                    key="inspect",
                    request=ModelCallRequestEvent(
                        session_id=context.session_id, prompt="Inspect before answering"
                    ),
                ),
            )
        )

    provider = MockModelProvider([response("Inspection"), response("Parent response")])
    runtime, _ = await make_runtime(
        provider, extensions=(policy_extension(InterceptorStub(decide, phases=("before",))),)
    )
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    parent = next(call for call in session.calls.values() if call.parent is None)
    child = next(call for call in session.calls.values() if call.parent is not None)
    assert child.model_result.content == "Inspection"
    assert parent.model_result.content == "Parent response"
    assert session.history.index(child.result) < session.history.index(parent.result)
    assert provider.requests[0].prompt == "Inspect before answering"
    assert provider.requests[1].prompt is None
    assert all(event != child.result for event in provider.requests[1].events)
    assert visits == [(False, ()), (True, ()), (False, (True,))]


@pytest.mark.spec("PRO-001", "PRO-002", "MOD-001")
async def test_profile_tool_choices_change_new_sessions_but_not_restored_sessions(make_store):
    """Given changed Profile tool choices, when restored, then the original catalog stays fixed."""

    @dataclass(frozen=True)
    class Settings:
        pass

    @dataclass(frozen=True)
    class Arguments:
        key: str

    def factory(settings):
        return Extension(
            id="tools",
            version="1",
            tools=tuple(
                BoundTool(definition=ToolDefinition(name=name), arguments_type=Arguments)
                for name in ("read", "search")
            ),
        )

    registry = ExtensionRegistry()
    registry.register("tools", "1", Settings, factory)
    store = make_store()
    provider = MockModelProvider([response(), response()])

    def runtime(choices):
        return create_runtime_for_profile(
            store=store,
            tool_executions=store,
            provider=provider,
            profile=Profile(name="assistant", tools=choices),
            extension_registry=registry,
            extension_specs=(ExtensionSpec(id="tools", version="1"),),
        )

    original = runtime(("read",))
    await original.initialize()
    await original.create_session(session_id="original")
    replacement = runtime(("search",))
    await replacement.initialize()
    for session_id in ("original", "new"):
        await replacement.submit_message(session_id=session_id, content="Work")
        await replacement.run(session_id=session_id)
    assert tuple(tool.name for tool in provider.requests[0].tools) == ("read",)
    assert tuple(tool.name for tool in provider.requests[1].tools) == ("search",)
    with pytest.raises(ValueError):
        runtime(("unavailable",))
