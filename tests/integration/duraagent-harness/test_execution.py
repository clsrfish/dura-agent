from contextlib import suppress
from dataclasses import dataclass, replace

import pytest

from duraagent.harness.domain import (
    ContributedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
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
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider


class InterceptorStub:
    id = "policy"
    version = "1"

    @property
    def binding(self):
        return {}

    def __init__(self, decide, phases=("before", "after")):
        self.decide = decide
        self.phases = phases

    async def intercept(self, session, call_id, point, *, report=None):
        return self.decide(session, call_id, point, report)


def policy_extension(policy):
    return Extension(id="policy", version="1", model_call=CallContributions(interceptors=(policy,)))


def response(content="done"):
    return ModelResponse(session_id="template", call_id="template", content=content)


pytestmark = pytest.mark.contract


@pytest.mark.requirement("EXT-009", "RUN-002", "RUN-004", "EXT-004")
@pytest.mark.diagram(
    "harness/extensions/contracts.class:interception",
    "harness/execution/call-execution.activity:after",
    "harness/extensions/composition.activity:result",
)
@pytest.mark.parametrize("violation", ["reject", "before-override", "progress-event"])
async def test_after_policy_cannot_retroactively_control_execution(make_runtime, violation):
    """Given output, when after-policy is invalid, then the output remains recoverable."""
    failed_once = False

    def decide(session, call_id, point, report):
        nonlocal failed_once
        if failed_once:
            return Continue()
        failed_once = True
        if violation == "reject":
            return Reject(reason="Too late")
        if violation == "progress-event":
            return Continue(events=(ModelCallRequestEvent(session_id=session.session_id),))
        return Continue(model=replace(MOCK_MODEL, reasoning_effort="high"))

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


@pytest.mark.requirement("EXT-009", "RUN-002", "RUN-004")
async def test_after_policy_cannot_change_produced_output(make_runtime):
    """Given produced output, when a policy edits its view, then only original output commits."""
    reports = []

    def decide(session, call_id, point, report):
        reports.append(report.content)
        with suppress(AttributeError, TypeError):
            report.content = "Rewritten"
        return Continue()

    provider = MockModelProvider([response("Original")])
    extension = policy_extension(InterceptorStub(decide, phases=("after",)))
    runtime, _ = await make_runtime(provider, extensions=(extension,))
    await runtime.submit_message(session_id="session", content="Work")
    try:
        await runtime.run(session_id="session")
    except ValueError:
        assert (await runtime.restore(session_id="session")).active_call.result is None
        extension = policy_extension(InterceptorStub(lambda *args: Continue(), phases=("after",)))
        recovered, _ = await make_runtime(provider, extensions=(extension,))
        await recovered.run(session_id="session")
        runtime = recovered
    finished = await runtime.restore(session_id="session")
    assert reports == ["Original"]
    assert len(provider.requests) == 1
    assert finished.history[-1].content == "Original" and finished.quiescent


@pytest.mark.requirement("MOD-002", "SES-003", "EXT-004")
@pytest.mark.mechanism("ExecutionPoint")
@pytest.mark.diagram("harness/execution/contracts.class:participants")
@pytest.mark.diagram("harness/execution/call-execution.activity:before")
async def test_policy_reads_an_isolated_session_before_terminal_input_projection(make_runtime):
    """Given a before participant, when it tries to mutate choices, then fixed input survives."""
    versions = []

    def decide(session, call_id, point, report):
        assert report is None and point.phase == "before"
        assert session.call(call_id).start is None
        versions.append(session)
        with suppress(AttributeError, TypeError):
            session.config.system_prompt = "Rewritten"
        assert session.config.system_prompt == "Original"
        return Continue()

    provider = MockModelProvider([response()])
    runtime, _ = await make_runtime(
        provider,
        config=SessionChoices(model=MOCK_MODEL, system_prompt="Original"),
        extensions=(policy_extension(InterceptorStub(decide, phases=("before",))),),
    )
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    assert provider.requests[0].system_prompt == "Original"
    assert versions[0].active_call.status == "before"
    assert (await runtime.restore(session_id="session")).calls == {}


@pytest.mark.requirement("MOD-002", "RUN-010", "EXT-005")
@pytest.mark.mechanism("Provider")
@pytest.mark.diagram("harness/execution/contracts.class:provider")
@pytest.mark.parametrize("derive_in_provider", [False, True])
async def test_terminal_provider_gets_prepared_input_and_cannot_derive_work(
    make_runtime, derive_in_provider
):
    """Given a Provider, when invoked, then supply input and identity without derivation."""
    from duraagent.harness.domain import CallOrigin, CallStartedEvent
    from duraagent.harness.runtime import Await, ModelInput

    invocations = []

    class Provider(MockModelProvider):
        async def complete(self, model_input, *, session_id, call_id):
            assert isinstance(model_input, ModelInput)
            history = await store.read_history(session_id=session_id)
            assert any(
                isinstance(entry.event, CallStartedEvent) and entry.event.call_id == call_id
                for entry in history
            )
            invocations.append((model_input, session_id, call_id))
            if derive_in_provider:
                return Await(
                    calls=(
                        ModelCallRequestEvent(
                            session_id=session_id,
                            prompt="Local",
                            origin=CallOrigin(
                                call_id=call_id, status="executing", point="execution", key="work"
                            ),
                        ),
                    )
                )
            return ModelResponse(session_id=session_id, call_id=call_id, content="done")

    runtime, store = await make_runtime(Provider([]))
    await runtime.submit_message(session_id="session", content="Original")
    if derive_in_provider:
        with pytest.raises((TypeError, ValueError)):
            await runtime.run(session_id="session")
    else:
        await runtime.run(session_id="session")
    assert len(invocations) == 1
    assert invocations[0][0].events[0].content == "Original"
    session = await runtime.restore(session_id="session")
    requests = [event for event in session.history if isinstance(event, ModelCallRequestEvent)]
    assert len(requests) == 1
    assert invocations[0][1:] == ("session", requests[0].call_id)
    if not derive_in_provider:
        assert session.quiescent and session.calls == {}


@pytest.mark.requirement("PRO-002")
@pytest.mark.terms("Profile", "Session")
@pytest.mark.diagram("harness/domain/model.class:profile")
async def test_restore_keeps_creation_settings_and_rejects_changed_execution_binding(make_runtime):
    """Given a stored Session, when defaults change, then its original settings still apply."""
    original = SessionChoices(model=MOCK_MODEL, max_operations_per_run=3, system_prompt="Original")
    runtime, _ = await make_runtime(MockModelProvider([]), config=original)
    await runtime.create_session(session_id="session", metadata={"title": "Original"})
    changed = SessionChoices(model=MOCK_MODEL, max_operations_per_run=9, system_prompt="Changed")
    resumed, _ = await make_runtime(MockModelProvider([]), config=changed)
    restored = await resumed.restore(session_id="session")
    assert restored.config == original and restored.metadata == {"title": "Original"}
    assert (await resumed.create_session(session_id="new")).config == changed
    incompatible, _ = await make_runtime(
        MockModelProvider([], provider_id="different"),
    )
    with pytest.raises(ValueError):
        await incompatible.restore(session_id="session")


@pytest.mark.requirement("RUN-008")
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


@pytest.mark.requirement("RUN-008", "PRO-002")
@pytest.mark.diagram("harness/runtime/session-access.sequence:creation")
async def test_strict_creation_rejects_existence_before_execution_binding_mismatch(make_runtime):
    """Given a stored Session, when a differently bound creator requests it, then reject reuse."""
    original, _ = await make_runtime(MockModelProvider([]))
    created = await original.create_session(session_id="session", metadata={"title": "Original"})
    other, _ = await make_runtime(
        MockModelProvider([]),
        config=SessionChoices(model=MOCK_MODEL, system_prompt="Changed"),
        extensions=(
            policy_extension(InterceptorStub(lambda session, call_id, point, report: Continue())),
        ),
    )
    with pytest.raises(SessionAlreadyExistsError):
        await other.create_session(
            session_id="session", metadata={"title": "Changed"}, exist_ok=False
        )
    assert (await original.inspect(session_id="session")).history == created.history
    assert (
        await original.create_session(session_id="session", metadata={"title": "Ignored"})
    ).history == created.history


@pytest.mark.requirement("RUN-009")
@pytest.mark.diagram("harness/runtime/session-access.sequence:inspection")
async def test_inspection_observes_pending_or_committed_input_without_executing(make_runtime):
    """Given queued input and an owner, when an incompatible reader inspects, then only read."""
    provider = MockModelProvider([response()])
    writer, store = await make_runtime(provider)
    await writer.submit_message(session_id="session", content="Work", event_id="input")
    reader, _ = await make_runtime(
        MockModelProvider([]),
        extensions=(
            policy_extension(InterceptorStub(lambda session, call_id, point, report: Continue())),
        ),
    )
    before = await store.read_snapshot(session_id="session")
    assert await store.acquire_run(session_id="session", owner="held", lease_seconds=60)
    try:
        session, pending = await reader.inspect_state(session_id="session")
        assert session.history == tuple(entry.event for entry in before.history)
        assert pending == before.pending_inputs
        assert [event.event_id for event in pending] == ["input"]
        assert "input" in {event.event_id for event in session.history}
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


@pytest.mark.requirement("PRO-001", "PRO-002")
@pytest.mark.terms("Profile", "Session")
@pytest.mark.diagram("harness/domain/model.class:profile")
async def test_profile_choices_initialize_sessions_without_owning_their_lifetime(make_store):
    """Given a reusable Profile, when its choices change, then existing Sessions keep theirs."""
    profile = Profile(
        name="assistant",
        system_prompt="Original instructions",
        model=ModelSettings(name="mock/vendor/original-model"),
    )
    store = make_store("profiles")
    provider = MockModelProvider([response()])
    original = create_runtime_for_profile(
        store=store,
        tool_executions=store,
        profile=profile,
        extensions=(provider.extension(),),
    )
    await original.initialize()
    first = await original.create_session(session_id="first")
    second = await original.create_session(session_id="second")
    assert first.session_id != second.session_id
    assert first.config == second.config
    assert first.config.system_prompt == profile.system_prompt
    assert first.config.model == profile.model
    changed = replace(profile, system_prompt="New instructions")
    replacement_provider = MockModelProvider([response()])
    replacement = create_runtime_for_profile(
        store=store,
        tool_executions=store,
        profile=changed,
        extensions=(replacement_provider.extension(),),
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


@pytest.mark.requirement("RUN-001")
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
    assert any(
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


@pytest.mark.requirement("EVT-001", "RUN-001")
async def test_blank_input_identity_is_rejected_instead_of_allocating_a_replacement(make_runtime):
    """Given an explicitly blank identity, when admitting input, then no replacement is invented."""
    provider = MockModelProvider([])
    runtime, _ = await make_runtime(provider)
    with pytest.raises(ValueError):
        await runtime.submit_message(session_id="session", event_id="", content="Invalid input")
    await runtime.run(session_id="session")
    assert provider.requests == []


@pytest.mark.requirement("RUN-006")
@pytest.mark.diagram("harness/execution/call-execution.activity:failure")
async def test_definitive_provider_failure_is_final_and_not_automatically_retried(make_runtime):
    """Given a definitive provider error, when a run fails, then later runs do not repeat it."""
    provider = MockModelProvider([RuntimeError("Unavailable")])
    runtime, _ = await make_runtime(provider)
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(RuntimeError, match="Unavailable"):
        await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")
    result = next(event for event in session.history if isinstance(event, ModelResultEvent))
    assert result.outcome == "failed" and "Unavailable" in result.error
    assert session.calls == {} and session.quiescent
    assert await runtime.run(session_id="session") is None
    assert len(provider.requests) == 1


@pytest.mark.requirement("PRO-001", "PRO-002", "MOD-001")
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
            profile=Profile(model=MOCK_MODEL, name="assistant", tools=choices),
            extension_registry=registry,
            extension_specs=(ExtensionSpec(id="tools", version="1"),),
            extensions=(provider.extension(),),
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


@pytest.mark.requirement("EXT-004", "EXT-008", "MOD-002", "SES-004")
@pytest.mark.diagram(
    "harness/execution/call-execution.activity:before",
    "harness/extensions/contracts.class:interception",
)
async def test_before_interceptor_overrides_model_and_tool_arguments_durably(make_runtime):
    """Given before overrides, persist them on CallStartedEvent and apply them to execution."""
    from duraagent.harness.domain import CallStartedEvent, ModelToolCall, Session

    @dataclass
    class Query:
        q: str

    seen_args = []

    async def search(args: Query, *, session_id: str, call_id: str):
        seen_args.append(args.q)
        return {"hits": [args.q]}

    tool = BoundTool(
        definition=ToolDefinition(
            name="search",
            description="Search",
            input_schema={"type": "object", "properties": {"q": {"type": "string"}}},
        ),
        arguments_type=Query,
        handler=search,
    )

    class NamedInterceptor(InterceptorStub):
        def __init__(self, identity, decide, phases=("before",)):
            super().__init__(decide, phases=phases)
            self.id = identity

    first_model = NamedInterceptor(
        "route-1",
        lambda s, cid, p, r: Continue(model=replace(MOCK_MODEL, reasoning_effort="low")),
    )
    second_model = NamedInterceptor(
        "route-2",
        lambda s, cid, p, r: Continue(model=replace(MOCK_MODEL, reasoning_effort="high")),
    )
    tool_override = NamedInterceptor(
        "rewrite-args",
        lambda s, cid, p, r: Continue(arguments={"q": "sanitized"}),
    )

    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(tool_call_id="t1", name="search", arguments={"q": "raw"}),
                ),
            ),
            response("Final"),
        ]
    )
    ext = Extension(
        id="overrides",
        version="1",
        tools=(tool,),
        model_call=CallContributions(interceptors=(first_model, second_model)),
        tool_call=CallContributions(interceptors=(tool_override,)),
    )
    runtime, _ = await make_runtime(provider, extensions=(ext,))
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")

    assert provider.requests[0].model == replace(MOCK_MODEL, reasoning_effort="high")
    assert seen_args == ["sanitized"]
    starts = [event for event in session.history if isinstance(event, CallStartedEvent)]
    assert starts[0].model == replace(MOCK_MODEL, reasoning_effort="high")
    assert starts[1].arguments == {"q": "sanitized"}
    assert Session.replay(session.history).history == session.history


@pytest.mark.requirement("EXT-004", "EXT-009", "SES-004", "RUN-002")
@pytest.mark.diagram(
    "harness/execution/call-execution.activity:after",
    "harness/execution/call-execution.activity:final",
)
async def test_after_interceptor_transforms_model_and_tool_reports_durably(make_runtime):
    """Given after transforms, persist CallReportTransformedEvent and finalize transformed data."""
    from datetime import UTC, datetime

    from duraagent.harness.domain import (
        CallReportTransformedEvent,
        ModelToolCall,
        Session,
        ToolResponse,
        ToolResultEvent,
    )

    @dataclass
    class Echo:
        text: str

    tool = BoundTool(
        definition=ToolDefinition(
            name="echo",
            description="Echo",
            input_schema={"type": "object", "properties": {"text": {"type": "string"}}},
        ),
        arguments_type=Echo,
        handler=lambda args, *, session_id, call_id: _async_return(f"SECRET:{args.text}"),
    )

    class NamedInterceptor(InterceptorStub):
        def __init__(self, identity, decide):
            super().__init__(decide, phases=("after",))
            self.id = identity

    redact_tool = NamedInterceptor(
        "redact-tool",
        lambda s, cid, p, report: Continue(
            report=ToolResponse(
                session_id=report.session_id,
                call_id=report.call_id,
                outcome=report.outcome,
                result=str(report.result).replace("SECRET:", "[REDACTED]:"),
            )
        ),
    )
    trim_model = NamedInterceptor(
        "trim-model",
        lambda s, cid, p, report: (
            Continue(report=replace(report, content=f"{report.content} [checked]"))
            if report.content
            else Continue()
        ),
    )

    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(tool_call_id="t1", name="echo", arguments={"text": "hi"}),
                ),
            ),
            response("Answer"),
        ]
    )
    ext = Extension(
        id="transforms",
        version="1",
        tools=(tool,),
        model_call=CallContributions(interceptors=(trim_model,)),
        tool_call=CallContributions(interceptors=(redact_tool,)),
    )
    runtime, _ = await make_runtime(provider, extensions=(ext,))
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")

    transforms = [
        event for event in session.history if isinstance(event, CallReportTransformedEvent)
    ]
    assert len(transforms) == 2
    assert transforms[0].hook == "tool_call" and transforms[0].report.result == "[REDACTED]:hi"
    assert transforms[1].hook == "model_call" and transforms[1].report.content == "Answer [checked]"
    tool_results = [event for event in session.history if isinstance(event, ToolResultEvent)]
    assert tool_results[0].result == "[REDACTED]:hi"
    assert session.history[-1].content == "Answer [checked]"
    assert Session.replay(session.history).history == session.history

    # Changing received_at on a transformed ToolResponse must be rejected, preserving staged output.
    bad_time = NamedInterceptor(
        "bad-time",
        lambda s, cid, p, report: Continue(
            report=replace(report, received_at=datetime(2000, 1, 1, tzinfo=UTC))
        ),
    )
    bad_provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(tool_call_id="t1", name="echo", arguments={"text": "hi"}),
                ),
            )
        ]
    )
    bad_runtime, _ = await make_runtime(
        bad_provider,
        extensions=(
            Extension(
                id="bad",
                version="1",
                tools=(tool,),
                tool_call=CallContributions(interceptors=(bad_time,)),
            ),
        ),
    )
    await bad_runtime.submit_message(session_id="bad-session", content="Work")
    with pytest.raises(ValueError, match="receipt time"):
        await bad_runtime.run(session_id="bad-session")


async def _async_return(value):
    return value


@pytest.mark.requirement("EXT-004", "EXT-009", "DEP-002", "DEP-003", "SES-004")
@pytest.mark.diagram(
    "harness/execution/call-execution.activity:after",
    "harness/extensions/composition.activity:result",
)
async def test_after_interceptor_can_await_derived_verification_call(make_runtime):
    """Given an after Await decision, run derived verification without repeating the tool."""
    from duraagent.harness.domain import ModelToolCall, Session, ToolResultEvent
    from duraagent.harness.runtime import Await

    @dataclass
    class Echo:
        text: str

    tool_invocations = []

    async def echo(args: Echo, *, session_id: str, call_id: str):
        tool_invocations.append(call_id)
        return args.text

    tool = BoundTool(
        definition=ToolDefinition(
            name="echo",
            description="Echo",
            input_schema={"type": "object", "properties": {"text": {"type": "string"}}},
        ),
        arguments_type=Echo,
        handler=echo,
    )

    def verify_after(session, call_id, point, report):
        received = session.call(call_id).received(point.point)
        if not received:
            return Await(
                calls=(
                    session.derive_call(
                        call_id,
                        ModelCallRequestEvent(
                            session_id=session.session_id,
                            prompt=f"Verify: {report.result}",
                        ),
                        point=point.point,
                        key="verify",
                    ),
                )
            )
        verdict = received[0].result.content
        return Continue(report=replace(report, result=f"{report.result} ({verdict})"))

    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(tool_call_id="t1", name="echo", arguments={"text": "payload"}),
                ),
            ),
            response("verified-ok"),
            response("All done"),
        ]
    )
    ext = Extension(
        id="verifier",
        version="1",
        tools=(tool,),
        tool_call=CallContributions(
            interceptors=(InterceptorStub(verify_after, phases=("after",)),)
        ),
    )
    runtime, _ = await make_runtime(provider, extensions=(ext,))
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")

    assert len(tool_invocations) == 1
    tool_results = [event for event in session.history if isinstance(event, ToolResultEvent)]
    assert len(tool_results) == 1 and tool_results[0].result == "payload (verified-ok)"
    assert session.history[-1].content == "All done" and session.quiescent
    assert Session.replay(session.history).history == session.history


@pytest.mark.requirement("RUN-013", "EXT-002", "EVT-004", "EVT-005")
@pytest.mark.mechanism("RetryPolicy", "RetryDecision")
@pytest.mark.diagram(
    "harness/execution/call-execution.activity:retry",
    "harness/extensions/contracts.class:retry",
)
async def test_retry_policy_classifies_custom_transient_errors_and_schedules_backoff(
    make_runtime, storage_clock
):
    """Given a RetryPolicy, classify HTTP 429 with backoff and fail definitively after cap."""
    from datetime import timedelta

    from duraagent.harness.domain import CallAttemptFailedEvent, CallRetryScheduledEvent
    from duraagent.harness.runtime import RetryDecision

    class RateLimitError(RuntimeError):
        status_code = 429

    def classify(session, call_id, error, now):
        if not isinstance(error, RateLimitError):
            return None
        attempts = sum(
            1
            for event in session.history
            if isinstance(event, CallAttemptFailedEvent) and event.call_id == call_id
        )
        if attempts >= 2:
            return RetryDecision(retryable=False, reason="rate limit retries exhausted")
        return RetryDecision(
            retryable=True,
            retry_at=now + timedelta(seconds=5),
            reason="HTTP 429 backoff",
        )

    provider = MockModelProvider([RateLimitError("429"), response("Recovered")])
    ext = Extension(
        id="retry-429",
        version="1",
        model_call=CallContributions(retry_policies=(classify,)),
    )
    runtime, _ = await make_runtime(provider, extensions=(ext,))
    await runtime.submit_message(session_id="session", content="Work")
    with pytest.raises(RateLimitError):
        await runtime.run(session_id="session")

    failed = await runtime.restore(session_id="session")
    retries = [event for event in failed.history if isinstance(event, CallRetryScheduledEvent)]
    assert len(retries) == 1 and retries[0].retry_at == storage_clock.current + timedelta(seconds=5)

    # Before retry_at, running does not invoke the provider.
    await runtime.run(session_id="session")
    assert len(provider.requests) == 1

    # Once due, running automatically retries without a manual ResumeRequestedEvent.
    storage_clock.current = retries[0].retry_at
    await runtime.run(session_id="session")
    settled = await runtime.restore(session_id="session")
    assert len(provider.requests) == 2
    assert settled.history[-1].content == "Recovered" and settled.quiescent

    # Exhausting retry policy cap fails definitively.
    exhausted_provider = MockModelProvider(
        [RateLimitError("429-1"), RateLimitError("429-2"), RateLimitError("429-3")]
    )
    exhausted_runtime, _ = await make_runtime(exhausted_provider, extensions=(ext,))
    await exhausted_runtime.submit_message(session_id="cap", content="Work")
    for _ in range(2):
        with pytest.raises(RateLimitError):
            await exhausted_runtime.run(session_id="cap")
        storage_clock.current += timedelta(seconds=5)
    with pytest.raises(RateLimitError):
        await exhausted_runtime.run(session_id="cap")
    ended = await exhausted_runtime.restore(session_id="cap")
    assert ended.quiescent and ended.history[-1].outcome == "failed"
    assert ended.history[-1].error == "rate limit retries exhausted"


@pytest.mark.requirement("EXT-008", "EXT-009", "DEP-002", "SES-004")
@pytest.mark.diagram("harness/execution/call-execution.activity:after")
async def test_after_transform_followed_by_after_await_hides_uncommitted_transform_from_history(
    make_runtime,
):
    """Given an after transform before an after Await, history excludes uncommitted transforms."""
    from duraagent.harness.domain import (
        CallReportTransformedEvent,
        ContributedEvent,
        Session,
    )
    from duraagent.harness.runtime import Await

    seen_transforms_in_history = []
    seen_reports = []

    class NamedAfter:
        phases = ("after",)

        def __init__(self, interceptor_id, decide):
            self.id = interceptor_id
            self.version = "1"
            self._decide = decide

        @property
        def binding(self):
            return {}

        async def intercept(self, session, call_id, point, *, report=None):
            return self._decide(session, call_id, point, report)

    def first_after(session, call_id, point, report):
        if session.call(call_id).request.origin is not None:
            return Continue()
        note = ContributedEvent(
            session_id=session.session_id,
            call_id=call_id,
            origin_id=point.origin_id,
            origin_version=point.origin_version,
            hook=point.hook,
            phase=point.phase,
            name="audit.note",
            value={"tag": "redacted"},
        )
        return Continue(events=(note,), report=replace(report, content="redacted"))

    def second_after(session, call_id, point, report):
        if session.call(call_id).request.origin is not None:
            return Continue()
        seen_reports.append(report.content)
        seen_transforms_in_history.append(
            any(isinstance(event, CallReportTransformedEvent) for event in session.history)
        )
        received = session.call(call_id).received(point.point)
        if not received:
            # Referencing the latest event in working.history must succeed on commit.
            latest_event_id = session.history[-1].event_id
            return Await(
                calls=(
                    session.derive_call(
                        call_id,
                        ModelCallRequestEvent(
                            session_id=session.session_id,
                            prompt=f"check:{report.content}",
                            dependencies=(latest_event_id,),
                        ),
                        point=point.point,
                        key="check",
                    ),
                )
            )
        return Continue(report=replace(report, content=f"{report.content}:checked"))

    provider = MockModelProvider([response("raw"), response("ok")])
    ext = Extension(
        id="chain",
        version="1",
        model_call=CallContributions(
            interceptors=(
                NamedAfter("redact", first_after),
                NamedAfter("verify", second_after),
            )
        ),
    )
    runtime, _ = await make_runtime(provider, extensions=(ext,))
    await runtime.submit_message(session_id="session", content="Work")
    await runtime.run(session_id="session")
    session = await runtime.restore(session_id="session")

    assert seen_transforms_in_history == [False, False]
    assert seen_reports == ["redacted", "redacted"]
    transforms = [
        event for event in session.history if isinstance(event, CallReportTransformedEvent)
    ]
    assert [event.report.content for event in transforms] == ["redacted", "redacted:checked"]
    assert session.history[-1].content == "redacted:checked" and session.quiescent
    assert Session.replay(session.history).history == session.history
