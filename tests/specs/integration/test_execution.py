from dataclasses import dataclass

import pytest

from duraagent.harness.domain import (
    ContributedEvent,
    ModelCallRequestEvent,
    ModelSettings,
    Profile,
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
    Continue,
    ModelResponse,
    Reject,
    SessionAlreadyExistsError,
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


@pytest.mark.spec("POL-002", "RUN-002", "RUN-004", "EXT-004")
@pytest.mark.diagram(
    "harness/domain/model.class:policy",
    "harness/execution/call-execution.activity:after",
    "harness/extensions/composition.activity:result",
)
@pytest.mark.parametrize("violation", ["reject", "derive", "change-result", "progress-event"])
async def test_after_policy_cannot_retroactively_control_execution(make_runtime, violation):
    """Given output, when after-policy is invalid, then the output remains recoverable."""
    failed_once = False

    def decide(context):
        nonlocal failed_once
        if failed_once:
            return Continue()
        failed_once = True
        if violation == "change-result":
            object.__setattr__(context.result, "content", "Rewritten")
            return Continue()
        if violation == "reject":
            return Reject(reason="Too late")
        if violation == "progress-event":
            return Continue(events=(ModelCallRequestEvent(session_id=context.session_id),))
        from duraagent.harness.runtime import Await

        return Await(
            calls=(
                context.derive(
                    ModelCallRequestEvent(session_id=context.session_id, prompt="Too late"),
                    key="late",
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
    assert session.active_call.result is None
    await runtime.run(session_id="session")
    assert len(provider.requests) == 1
    assert (await runtime.restore(session_id="session")).history[-1].content == "Original"


@pytest.mark.spec("MOD-002")
@pytest.mark.diagram("harness/execution/call-execution.activity:policy")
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
@pytest.mark.diagram("harness/domain/model.class:profile")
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
@pytest.mark.diagram("harness/runtime/session-access.sequence:creation")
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
@pytest.mark.diagram("harness/runtime/session-access.sequence:creation")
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
@pytest.mark.diagram("harness/runtime/session-access.sequence:inspection")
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


@pytest.mark.spec("PRO-001", "PRO-002")
@pytest.mark.terms("Profile", "Session")
@pytest.mark.diagram("harness/domain/model.class:profile")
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
@pytest.mark.diagram("harness/runtime/session-activation.sequence:admission")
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
@pytest.mark.diagram("harness/execution/call-execution.activity:failure")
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
