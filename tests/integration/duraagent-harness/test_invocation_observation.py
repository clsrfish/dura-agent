"""Terminal observation has no authority over invocation or durable progression."""

import asyncio
from dataclasses import dataclass, replace

import pytest

from duraagent.harness.domain import (
    CallAttemptFailedEvent,
    CallRetryScheduledEvent,
    CallStartedEvent,
    ModelCallRequestEvent,
    ModelResponseMetadata,
    ModelResultEvent,
    ModelToolCall,
    ResumeRequestedEvent,
    SessionCreatedEvent,
    ToolCallRequestEvent,
    UserInputEvent,
)
from duraagent.harness.extensions.api import BoundTool, Extension, ToolDefinition
from duraagent.harness.runtime import (
    Await,
    Continue,
    ModelResponse,
    SessionAlreadyExistsError,
    current_observation_context,
)
from duraagent.harness.testing import MockModelProvider

pytestmark = pytest.mark.contract


@pytest.mark.parametrize("decision", ["short-circuit", "derive"])
@pytest.mark.requirement("EXT-010")
@pytest.mark.mechanism("Interceptor", "ModelInvocation", "ToolInvocation")
@pytest.mark.diagram(
    "harness/extensions/contracts.class:terminal-observation",
    "harness/execution/contracts.class:observation",
)
async def test_short_circuits_and_derived_waits_do_not_invoke_terminal_observers(
    make_runtime, decision
):
    """Given interception or around short-circuit, observe only real terminal work."""
    observed = []

    class _Observe:
        id = "observe"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            observed.append(context.request.call_id)
            return await call_next()

    class _ShortCircuit:
        id = "short-circuit"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            return ModelResponse(
                session_id=context.request.session_id,
                call_id=context.request.call_id,
                content="supplied",
            )

    class _Derive:
        id = "derive"
        version = "1"
        phases = ("before",)

        @property
        def binding(self):
            return {}

        async def intercept(self, session, call_id, point, *, report=None):
            call = session.call(call_id)
            if call.request.prompt is None and not call.received(point.point):
                return Await(
                    calls=(
                        session.derive_call(
                            call_id,
                            ModelCallRequestEvent(session_id=session.session_id, prompt="child"),
                            point=point.point,
                            key="child",
                        ),
                    )
                )
            return Continue()

    extension = Extension(
        id="wrap",
        version="1",
        model_call=(_ShortCircuit(), _Observe())
        if decision == "short-circuit"
        else (_Derive(), _Observe()),
    )
    provider = MockModelProvider(
        [
            ModelResponse(session_id="t", call_id="t", content="child"),
            ModelResponse(session_id="t", call_id="t", content="parent"),
        ]
    )
    runtime, _ = await make_runtime(provider, extensions=(extension,))
    await runtime.submit_message(session_id="s", content="work")
    await runtime.run(session_id="s")
    assert len(observed) == len(provider.requests) == (0 if decision == "short-circuit" else 2)
    assert len(set(observed)) == len(observed)


@pytest.mark.requirement("EXT-010")
@pytest.mark.parametrize("phase", ["start", "finish", "terminal"])
async def test_observer_cancellation_unwinds_every_started_observer(make_runtime, phase):
    """Given cancellation at either boundary, when unwinding, then clean every started scope."""
    order, outcomes = [], []
    cancellation = asyncio.CancelledError("private cancellation")

    class _Outer:
        id = "outer"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            try:
                return await call_next()
            except BaseException as exc:
                order.append("outer")
                outcomes.append(isinstance(exc, asyncio.CancelledError))
                raise

    class _Inner:
        id = "inner"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            if phase == "start":
                raise cancellation
            try:
                await call_next()
            except BaseException:
                order.append("inner")
                raise
            order.append("inner")
            raise cancellation

    class Provider(MockModelProvider):
        async def complete(self, *args, **kwargs):
            result = await super().complete(*args, **kwargs)
            if phase == "terminal":
                raise cancellation
            return result

    provider = Provider([ModelResponse(session_id="t", call_id="t", content="done")])
    extension = Extension(id="observe", version="1", model_call=(_Outer(), _Inner()))
    runtime, _ = await make_runtime(provider, extensions=(extension,))
    await runtime.submit_message(session_id="s", content="work")
    with pytest.raises(asyncio.CancelledError) as caught:
        await runtime.run(session_id="s")
    assert caught.value is cancellation
    assert order == (["outer"] if phase == "start" else ["inner", "outer"])
    assert len(provider.requests) == (0 if phase == "start" else 1)
    assert outcomes == [True]


@pytest.mark.parametrize(
    "fault", ["none", "event-error", "event-cancel", "run-error", "run-cancel"]
)
@pytest.mark.requirement("EXT-006", "EXT-010")
@pytest.mark.mechanism("ObservationContext", "EventObserver")
@pytest.mark.diagram("harness/extensions/contracts.class:observation")
async def test_runtime_observation_ownership_unwinds_nested_runs_admissions_and_failures(
    make_runtime, make_store, fault, caplog
):
    """Given shared Session IDs, when nested Runtime work exits, then restore ownership."""
    owners, invocations = [], []
    error = asyncio.CancelledError() if fault.endswith("cancel") else ValueError("observer failure")

    async def event_observer(entry, call_next):
        context = current_observation_context()
        assert context is not None
        if isinstance(entry.event, SessionCreatedEvent):
            owners.append(context)
        if isinstance(entry.event, UserInputEvent) and entry.event.event_id == "inner-input":
            assert context == owners[1]
            if fault.startswith("event"):
                raise error
        return await call_next(entry)

    class _TerminalObserver:
        id = "terminal-observer"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            owner = current_observation_context()
            invocations.append(owner)
            try:
                return await call_next()
            finally:
                assert current_observation_context() == owner

    async def run_observer(context, call_next):
        owner = current_observation_context()
        if owner == owners[1]:
            if fault.startswith("run"):
                raise error
        else:
            assert owner == owners[0]
            detached = current_observation_context()
            object.__setattr__(detached, "runtime_id", "changed-snapshot")
            assert current_observation_context() == owner
            try:
                await inner.submit_message(
                    session_id="same", content="inner", event_id="inner-input"
                )
                if not fault.startswith("event"):
                    await inner.run(session_id="same")
            except (ValueError, asyncio.CancelledError) as caught:
                assert caught is error
            else:
                assert fault in ("none", "event-error")
            assert current_observation_context() == owner
        return await call_next(context)

    shared = Extension(
        id="observe",
        version="1",
        run=(run_observer,),
        event_commit=(event_observer,),
        model_call=(_TerminalObserver(),),
    )
    outer, _ = await make_runtime(
        MockModelProvider([ModelResponse(session_id="t", call_id="t", content="outer")]),
        extensions=(shared,),
        store=make_store("outer"),
    )
    inner, _ = await make_runtime(
        MockModelProvider([ModelResponse(session_id="t", call_id="t", content="inner")]),
        extensions=(shared,),
        store=make_store("inner"),
    )
    await outer.create_session(session_id="same")
    await inner.create_session(session_id="same")
    assert len(owners) == 2 and owners[0] != owners[1]
    assert current_observation_context() is None
    await outer.submit_message(session_id="same", content="work")
    await outer.run(session_id="same")
    assert invocations == ([owners[1], owners[0]] if fault == "none" else [owners[0]])
    assert current_observation_context() is None
    assert any(
        event.event_id == "inner-input"
        for event in (await inner.inspect(session_id="same")).history
    )
    if fault == "event-error":
        assert "Post-commit observer failed" in caplog.text


@pytest.mark.parametrize("broken", [False, True])
@pytest.mark.requirement("RUN-008", "EXT-006")
@pytest.mark.mechanism("EventObserver", "HistoryEntry")
@pytest.mark.diagram("harness/runtime/session-access.sequence:creation")
async def test_authoritative_creation_is_observed_once_even_with_races_and_observer_failure(
    make_runtime, broken, caplog
):
    """Given competing creators, when creation commits, then observe only its stored entry."""
    observed = []

    async def observe(entry, call_next):
        observed.append((entry.event.event_id, entry.index, entry.recorded_at))
        entry.event.metadata["private"] = "observer-rewrite"
        if broken:
            raise ValueError("creation observer failure")
        return await call_next(entry)

    extension = Extension(id="observe", version="1", event_commit=(observe,))
    runtime, store = await make_runtime(MockModelProvider([]), extensions=(extension,))
    other, _ = await make_runtime(MockModelProvider([]), store=store, extensions=(extension,))
    await asyncio.gather(
        runtime.create_session(session_id="same", metadata={"private": "kept"}),
        other.create_session(session_id="same", metadata={"private": "kept"}),
    )
    history = await store.read_history(session_id="same")
    assert len(history) == 1
    entry = history[0]
    assert observed == [(entry.event.event_id, entry.index, entry.recorded_at)]
    assert entry.event.metadata == {"private": "kept"}
    await other.create_session(session_id="same")
    with pytest.raises(SessionAlreadyExistsError):
        await runtime.create_session(session_id="same", exist_ok=False)
    await runtime.restore(session_id="same")
    await other.inspect(session_id="same")
    assert len(observed) == 1 and current_observation_context() is None
    assert ("Post-commit observer failed" in caplog.text) == broken


@pytest.mark.requirement("EXT-006")
async def test_cancelled_creation_observation_leaves_committed_history_and_restores_context(
    make_runtime,
):
    """Given cancelled creation observation, when retried, then do not re-observe."""
    observed = []
    cancellation = asyncio.CancelledError()

    async def observe(entry, call_next):
        observed.append(entry.event.event_id)
        raise cancellation

    runtime, store = await make_runtime(
        MockModelProvider([]),
        extensions=(Extension(id="observe", version="1", event_commit=(observe,)),),
    )
    with pytest.raises(asyncio.CancelledError) as caught:
        await runtime.create_session(session_id="s")
    assert caught.value is cancellation and current_observation_context() is None
    assert len(await store.read_history(session_id="s")) == 1
    await runtime.create_session(session_id="s")
    assert len(observed) == 1


@pytest.mark.parametrize(
    "source", ["provider", "wrapper", "wrapper-error", "wrapper-timeout", "wrapper-connection"]
)
@pytest.mark.parametrize("derived", [False, True])
@pytest.mark.requirement("MOD-004", "EXT-005", "EXT-010", "RUN-003", "DEP-003")
@pytest.mark.diagram("harness/execution/call-execution.activity:known-output")
async def test_rejected_response_metadata_is_retained_without_authorizing_partial_success(
    make_runtime, source, derived
):
    """Given incomplete evidence, when rejected, then retain neutral fields without effects."""
    outcomes, effects = [], []
    replacement = {
        "wrapper-error": RuntimeError("wrapper failed after response"),
        "wrapper-timeout": TimeoutError("wrapper timed out after response"),
        "wrapper-connection": ConnectionError("wrapper disconnected after response"),
    }.get(source)
    metadata = ModelResponseMetadata(
        response_id="actual-response", model="actual-model", input_tokens=0, output_tokens=7
    )
    report = ModelResponse(
        session_id="t",
        call_id="t",
        content="unaccepted-content",
        stop_reason="length",
        metadata=metadata,
        tool_calls=(
            ModelToolCall(
                tool_call_id="unaccepted-tool",
                name="read",
                arguments={"value": "unaccepted-content"},
            ),
        ),
    )

    @dataclass(frozen=True)
    class Arguments:
        value: str

    async def perform(arguments, context):
        effects.append(arguments.value)
        return arguments.value

    class _Derive:
        id = "derive"
        version = "1"
        phases = ("before",)

        @property
        def binding(self):
            return {}

        async def intercept(self, session, call_id, point, *, report=None):
            call = session.call(call_id)
            if derived and call.request.origin is None and not call.received(point.point):
                return Await(
                    calls=(
                        session.derive_call(
                            call_id,
                            ModelCallRequestEvent(session_id=session.session_id, prompt="Inspect"),
                            point=point.point,
                            key="inspect",
                        ),
                    )
                )
            return Continue()

    class _Wrap:
        id = "wrap"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            if source == "wrapper":
                return replace(
                    report,
                    session_id=context.request.session_id,
                    call_id=context.request.call_id,
                )
            try:
                return await call_next()
            except ValueError as error:
                if replacement is not None:
                    raise replacement from error
                raise

    class _Observe:
        id = "observe"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            try:
                res = await call_next()
                outcomes.append((res, None))
                return res
            except BaseException as exc:
                outcomes.append((getattr(exc, "report", None), type(exc).__name__))
                raise

    extension = Extension(
        id="wrap",
        version="1",
        model_call=(_Derive(), _Wrap(), _Observe()),
        tools=(
            BoundTool(
                definition=ToolDefinition(name="read"),
                arguments_type=Arguments,
                handler=perform,
            ),
        ),
    )
    provider = MockModelProvider([report])
    runtime, store = await make_runtime(provider, extensions=(extension,))
    try:
        await runtime.submit_message(session_id="s", content="work")
        with pytest.raises(type(replacement) if replacement is not None else ValueError) as caught:
            await runtime.run(session_id="s")
        if replacement is not None:
            assert caught.value is replacement
        session = await runtime.restore(session_id="s")
        finals = [event for event in session.history if isinstance(event, ModelResultEvent)]
        assert len(finals) == 1
        final = finals[0]
        requests = [event for event in session.history if isinstance(event, ModelCallRequestEvent)]
        assert final.call_id == requests[-1].call_id
        assert (requests[-1].origin is not None) == derived
        assert final.metadata == metadata and final.stop_reason == "length"
        assert final.outcome == "failed" and final.content is None and final.tool_calls == ()
        assert not effects and not any(
            isinstance(event, ToolCallRequestEvent) for event in session.history
        )
        assert len(provider.requests) == len(outcomes) == (0 if source == "wrapper" else 1)
        for obs_report, obs_error in outcomes:
            assert obs_report.call_id == final.call_id
            assert obs_report.metadata == metadata and obs_report.stop_reason == "length"
            assert obs_report.content is None and obs_report.tool_calls == ()
            assert obs_error is not None and obs_report.outcome == "failed"
        assert "unaccepted-content" not in repr(session.history) + repr(outcomes)
    finally:
        await runtime.close()

    fresh_provider = MockModelProvider([])
    rebuilt, reopened_store = await make_runtime(fresh_provider, extensions=(extension,))
    try:
        assert reopened_store is not store
        assert (await rebuilt.restore(session_id="s")).history == session.history
        if not derived:
            await rebuilt.run(session_id="s")
        assert fresh_provider.requests == [] and effects == []
    finally:
        await rebuilt.close()


@pytest.mark.parametrize("failure_type", [TimeoutError, ConnectionError])
@pytest.mark.parametrize("source", ["provider", "wrapper"])
@pytest.mark.requirement("MOD-004", "EVT-004", "EVT-005", "RUN-003", "RUN-013", "EXT-010")
@pytest.mark.diagram("harness/execution/call-execution.activity:retry")
async def test_network_failure_without_response_remains_retryable_after_rebuild(
    make_runtime, failure_type, source
):
    """Given no response, when transport fails, then recovery can retry the same Call."""
    failure = failure_type("request unavailable")
    outcomes = []

    class _Wrap:
        id = "wrap"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            try:
                return await call_next()
            except ValueError as error:
                raise failure from error

    class _Observe:
        id = "observe"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            try:
                res = await call_next()
                outcomes.append(res)
                return res
            except BaseException:
                outcomes.append(None)
                raise

    extension = Extension(
        id="wrap",
        version="1",
        model_call=(_Wrap(), _Observe()),
    )
    provider = MockModelProvider(
        [failure if source == "provider" else ValueError("provider returned no response")]
    )
    runtime, store = await make_runtime(provider, extensions=(extension,))
    try:
        await runtime.submit_message(session_id="s", content="work")
        with pytest.raises(failure_type) as caught:
            await runtime.run(session_id="s")
        assert caught.value is failure
        session = await runtime.restore(session_id="s")
        request = next(
            event for event in session.history if isinstance(event, ModelCallRequestEvent)
        )
        attempts = [event for event in session.history if isinstance(event, CallAttemptFailedEvent)]
        assert len(attempts) == 1 and attempts[0].call_id == request.call_id
        assert not any(isinstance(event, ModelResultEvent) for event in session.history)
        assert len(outcomes) == len(provider.requests) == 1 and outcomes[0] is None
    finally:
        await runtime.close()

    fresh_provider = MockModelProvider(
        [ModelResponse(session_id="t", call_id="t", content="completed", stop_reason="stop")]
    )
    rebuilt, reopened_store = await make_runtime(fresh_provider, extensions=(extension,))
    try:
        assert reopened_store is not store
        assert (await rebuilt.restore(session_id="s")).history == session.history
        await rebuilt.run(session_id="s")
        assert fresh_provider.requests == []
        await rebuilt.submit_event(ResumeRequestedEvent(session_id="s"))
        await rebuilt.run(session_id="s")
        finished = await rebuilt.restore(session_id="s")
        assert len(fresh_provider.requests) == 1 and len(outcomes) == 2
        final = next(event for event in finished.history if isinstance(event, ModelResultEvent))
        assert final.call_id == request.call_id and final.outcome == "succeeded"
        assert final.content == "completed" and final.stop_reason == "stop"
        for event_type in (
            ModelCallRequestEvent,
            CallStartedEvent,
            CallAttemptFailedEvent,
            CallRetryScheduledEvent,
        ):
            assert len([event for event in finished.history if isinstance(event, event_type)]) == 1
    finally:
        await rebuilt.close()
