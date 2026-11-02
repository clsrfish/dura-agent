import asyncio
import hashlib
import json
from datetime import UTC, datetime
from typing import ClassVar

import pytest
from execution_helpers import (
    completed_model_events,
    confirmation_operation,
    confirmation_tool,
    model_call_request,
    submit_confirmation,
    tool_call_request,
    wait_for_child,
)
from pydantic import ValidationError

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.execution import Continue, InterceptionPhase, ModelRequest
from dura_agent.core.session import AgentSessionConfig
from dura_agent.core.session.agent_session import AgentSession
from dura_agent.core.session.events import (
    CallAwaitingEvent,
    CallRequestedEvent,
    ExtensionEvent,
    ModelCallFinishedEvent,
    SessionStartedEvent,
    ToolCallDispatchedEvent,
    ToolCallFinishedEvent,
    UserMessageEvent,
)
from dura_agent.core.session.models import ModelSettings
from dura_agent.core.tools.contracts import ToolCall, ToolDefinition, ToolDispatch
from dura_agent.extensions import Extension
from dura_agent.extensions.builtin.tools import builtin_tools_extension
from dura_agent.extensions.contracts import CallContributions
from dura_agent.runtime.contracts import CallContext

KEY = {"session_id": "session"}


def test_request_fingerprint_uses_complete_current_model() -> None:
    request = ModelRequest(events=(UserMessageEvent(**KEY, content="Hello"),))
    payload = request.model_dump(mode="json")
    assert payload["model"] is None
    expected = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    assert request.fingerprint == expected


def test_request_uses_existing_facts_without_a_core_message_protocol() -> None:
    from dura_agent.core import execution
    from dura_agent.core.session import models

    assert not any(
        name.endswith("Message") for module in (execution, models) for name in vars(module)
    )
    assert set(ModelRequest.model_fields) == {
        "events",
        "system_prompt",
        "prompt",
        "tools",
        "model",
    }
    mapping = ModelRequest.model_json_schema()["properties"]["events"]["items"]["discriminator"][
        "mapping"
    ]
    assert set(mapping) == {"user_message", "model_call_finished", "tool_call_finished"}
    with pytest.raises(ValidationError, match="Extra inputs"):
        ModelRequest.model_validate({"messages": [{"role": "user", "content": "legacy"}]})
    request = ModelRequest(
        events=(UserMessageEvent(**KEY, content="Original"),),
        system_prompt="System instructions",
    )
    assert ModelRequest.model_validate_json(request.model_dump_json()) == request
    with pytest.raises(ValidationError, match="frozen"):
        request.system_prompt = "Changed"


@pytest.mark.parametrize(
    "event",
    [
        SessionStartedEvent(**KEY, config=AgentSessionConfig(max_operations_per_run=4)),
        (model_call_request(session_id=KEY["session_id"])).model_copy(update={**KEY}),
        ExtensionEvent(
            **KEY,
            operation_id="model",
            source_id="policy",
            source_version="1",
            hook="model_call",
            phase="interception",
            name="private",
            value="secret",
        ),
    ],
)
def test_model_input_rejects_runtime_and_extension_facts(event) -> None:
    with pytest.raises(ValidationError):
        ModelRequest(events=(event,))


@pytest.mark.parametrize("field", ["events", "system_prompt", "prompt", "tools", "model"])
def test_request_fingerprint_covers_every_input(field) -> None:
    request = ModelRequest(events=(UserMessageEvent(**KEY, content="Original"),))
    changed = {
        "events": (request.events[0].model_copy(update={"content": "Changed"}),),
        "system_prompt": "Different system instructions",
        "prompt": "A different task",
        "tools": (
            ToolDefinition(name="echo", description="Echo", input_schema={"type": "object"}),
        ),
        "model": ModelSettings(name="chosen"),
    }
    assert request.model_copy(update={field: changed[field]}).fingerprint != request.fingerprint


def test_model_input_preserves_interleaved_facts_without_imposing_chat_order() -> None:
    call = ModelCallFinishedEvent(
        **KEY,
        operation_id="model",
        content="Working",
        tool_calls=(ToolCall(tool_call_id="call", name="echo", arguments={}),),
    )
    user = UserMessageEvent(**KEY, content="Additional instructions")
    result = ToolCallFinishedEvent(
        **KEY, tool_call_id="call", outcome="failed", result="Unavailable"
    )
    failure = ModelCallFinishedEvent(
        **KEY, operation_id="failed-model", outcome="failed", error="Provider unavailable"
    )
    request = ModelRequest(events=(call, user, result, failure))
    assert request.events == (call, user, result, failure)
    assert request.events[-1].content is None
    assert request.events[-1].error == "Provider unavailable"


@pytest.mark.parametrize("fault", ["foreign", "duplicate_event", "duplicate_call", "unknown"])
def test_model_input_rejects_inconsistent_facts(fault) -> None:
    call = ModelCallFinishedEvent(
        **KEY,
        operation_id="model",
        content="",
        tool_calls=(ToolCall(tool_call_id="call", name="echo", arguments={}),),
    )
    result = ToolCallFinishedEvent(**KEY, tool_call_id="call", outcome="succeeded", result="Done")
    facts = {
        "foreign": (call, result.model_copy(update={"session_id": "foreign"})),
        "duplicate_event": (call, result, result),
        "duplicate_call": (call, result, call.model_copy(update={"event_id": "other"})),
        "unknown": (call, result.model_copy(update={"outcome": "unknown"})),
    }
    with pytest.raises(ValidationError):
        ModelRequest(events=facts[fault])


class Provider:
    def __init__(self):
        self.requests = []

    async def complete(self, context: CallContext):
        request = context.model_request
        assert request is not None
        self.requests.append(request)
        return ModelCallFinishedEvent(
            session_id=context.session_id,
            operation_id=context.operation.operation_id,
            content="done",
            input_tokens=4,
            output_tokens=2,
        )


@pytest.mark.parametrize("format", ["roles", "content_blocks"])
async def test_provider_owns_native_message_encoding(tmp_path, format):
    native_inputs = []

    class NativeProvider:
        async def complete(self, context: CallContext):
            request = context.model_request
            assert request is not None
            (event,) = request.events
            assert isinstance(event, UserMessageEvent)
            assert not hasattr(request, "messages")
            if format == "roles":
                native = [
                    {"role": "system", "content": request.system_prompt},
                    {"role": "user", "content": event.content},
                ]
            else:
                native = {
                    "instructions": request.system_prompt,
                    "input": [{"type": "input_text", "text": event.content}],
                }
            native_inputs.append(native)
            return ModelCallFinishedEvent(
                session_id=context.session_id,
                operation_id=context.operation.operation_id,
                content="done",
            )

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=NativeProvider(),
        default_session_config=AgentSessionConfig(
            max_operations_per_run=4, system_prompt="Instructions"
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Hello")
    await runtime.run(**KEY)
    assert native_inputs == [
        [
            {"role": "system", "content": "Instructions"},
            {"role": "user", "content": "Hello"},
        ]
        if format == "roles"
        else {"instructions": "Instructions", "input": [{"type": "input_text", "text": "Hello"}]}
    ]


@pytest.mark.parametrize("outcome", ["succeeded", "failed"])
async def test_provider_result_identity_and_payload_survive_staging_and_commit(tmp_path, outcome):
    candidates = []
    observed = []

    class EventProvider:
        async def complete(self, context: CallContext) -> ModelCallFinishedEvent:
            assert context.session_id == KEY["session_id"]
            assert context.model_request is not None
            assert context.operation.kind == "model"
            assert context.run_id and context.event_id and context.attempt_id
            assert not hasattr(context, "session")
            result = ModelCallFinishedEvent(
                session_id=context.session_id,
                operation_id=context.operation.operation_id,
                outcome=outcome,
                content="Native output" if outcome == "succeeded" else None,
                response_id="native-response" if outcome == "succeeded" else None,
                input_tokens=0 if outcome == "succeeded" else None,
                error="Provider declined" if outcome == "failed" else None,
            )
            candidates.append(result)
            return result

    class ObserveResult:
        id, version, binding, phases = "observe-result", "1", {}, ("after",)

        async def intercept(self, context):
            observed.append(context.result)
            return Continue(events=(context.event("observed", context.result.outcome),))

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=EventProvider(),
        extensions=(
            Extension(
                id="observe-result",
                version="1",
                model_call=CallContributions(interceptors=(ObserveResult(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    await runtime.run(**KEY)
    session = await runtime.restore(**KEY)
    (operation,) = session.calls.values()
    expected = candidates[0].model_copy(
        update={
            "causation_id": operation.requested.event_id,
            "correlation_id": operation.requested.correlation_id,
        }
    )
    assert operation.model_result == expected
    assert observed == [expected]
    assert session.history[-2] == session.extension_events[0]
    assert session.history[-1] == expected
    assert session.extension_events[0].value == outcome
    await runtime.run(**KEY)
    assert (await runtime.restore(**KEY)).history == session.history
    assert len(candidates) == 1


@pytest.mark.parametrize(
    "fault,message",
    [
        ("session", "different agent session"),
        ("operation", "result operation_id"),
        ("kind", "model operation must produce"),
        ("output", "successful model call requires content"),
    ],
)
async def test_provider_cannot_return_a_foreign_or_invalid_result(tmp_path, fault, message):
    class InvalidProvider:
        calls = 0

        async def complete(self, context: CallContext):
            self.calls += 1
            result = ModelCallFinishedEvent(
                session_id=context.session_id,
                operation_id=context.operation.operation_id,
                content="done",
            )
            if fault == "kind":
                return ToolCallFinishedEvent(
                    session_id=context.session_id,
                    tool_call_id=context.operation.operation_id,
                    outcome="succeeded",
                    result="wrong kind",
                )
            changes = {
                "session": {"session_id": "foreign"},
                "operation": {"operation_id": "foreign"},
                "output": {"content": None},
            }
            return result.model_copy(update=changes[fault])

    class RecordStaging(SqliteRuntimeStore):
        async def stage_result(self, **kwargs):
            pytest.fail("invalid provider output must not be staged")

    store = RecordStaging(tmp_path / "runtime.db")
    provider = InvalidProvider()
    runtime = create_runtime(store=store, tool_executions=store, provider=provider)
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="Run")
    with pytest.raises(ValueError, match=message):
        await runtime.run(**KEY)
    (operation,) = (await runtime.restore(**KEY)).calls.values()
    assert operation.finished and operation.outcome == "failed"
    assert operation.model_result.content is None
    assert operation.model_result.tool_calls == ()
    assert message in operation.model_result.error
    history = await runtime.history(**KEY)
    await runtime.run(**KEY)
    assert await runtime.history(**KEY) == history
    assert provider.calls == 1


async def test_failed_model_call_remains_a_failure_in_provider_context(tmp_path):
    class FailOnce(Provider):
        async def complete(self, context: CallContext):
            request = context.model_request
            assert request is not None
            if not self.requests:
                self.requests.append(request)
                raise LookupError("Provider unavailable")
            return await super().complete(context)

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    provider = FailOnce()
    runtime = create_runtime(store=store, tool_executions=store, provider=provider)
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="First request")
    with pytest.raises(LookupError, match="Provider unavailable"):
        await runtime.run(**KEY)
    await runtime.submit_message(**KEY, content="Second request")
    await runtime.run(**KEY)
    assert len(provider.requests) == 2
    first, failure, second = provider.requests[1].events
    assert first.content == "First request" and second.content == "Second request"
    assert isinstance(failure, ModelCallFinishedEvent)
    assert failure.outcome == "failed" and failure.content is None
    assert failure.error == "LookupError: Provider unavailable"
    assert failure in [item.event for item in await runtime.history(**KEY)]


class Policy:
    phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

    id = "policy"
    version = "1"

    @property
    def binding(self):
        return {}

    async def intercept(self, context):
        if any(
            event.source_id == self.id
            and event.source_version == self.version
            and event.operation_id == context.operation.operation_id
            and event.name == "reserved"
            for event in context.events
        ):
            return Continue()
        return Continue(events=(context.event(name="reserved", value=4),))


async def test_request_boundary_and_artifacts_survive_waiting_and_new_history(
    tmp_path,
):
    observed = []
    approved = []
    finalized = []
    first_operation_id = None

    class Budget(Policy):
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before", "after")

        async def intercept(self, context):
            nonlocal first_operation_id
            if context.phase == "after":
                finalized.append(context.model_request)
                return Continue(
                    events=(
                        context.event(
                            name="settled",
                            value={
                                "input": context.result.input_tokens,
                                "output": context.result.output_tokens,
                            },
                        ),
                    )
                )
            if first_operation_id is None:
                first_operation_id = context.operation.operation_id
            approved.append(context.model_request)
            return await super().intercept(context)

    class Gate(Policy):
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

        id = "gate"

        async def intercept(self, context):
            if context.operation.operation_id != first_operation_id:
                return Continue()
            observed.append(context.model_request)
            assert context.model_request.events == (original,)
            assert context.events[0].name == "reserved"
            assert len(context.events) == (2 if context.child("confirmation") else 1)
            if context.child("confirmation") is None:
                return wait_for_child(
                    events=(context.event(name="waiting", value=True),),
                    key="confirmation",
                    operation=confirmation_operation("Proceed?"),
                )
            return Continue()

    provider = Provider()
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    extension = Extension(
        id="model-controls",
        version="1",
        model_call=CallContributions(interceptors=(Budget(), Gate())),
        tools=(confirmation_tool(),),
    )

    def assemble():
        return create_runtime(
            store=store, tool_executions=store, provider=provider, extensions=(extension,)
        )

    runtime = assemble()
    await runtime.initialize()
    original = (await runtime.submit_message(**KEY, content="original")).event
    await runtime.run(**KEY)
    assert not provider.requests
    session = await runtime.restore(**KEY)
    active = session.active_call
    active = session.calls[session.parent_request(active.requested).operation_id]
    requested_index = active.requested_event_index
    requested = session.active_call.pending_dispatch
    # Later committed history must not change the waiting operation's input.
    assert await store.acquire_run(**KEY, owner="writer", lease_seconds=60)
    await store.append(
        **KEY,
        owner="writer",
        lease_seconds=60,
        expected_next_index=session.next_event_index,
        events=[UserMessageEvent(session_id="session", content="later committed input")],
    )
    await store.release_run(**KEY, owner="writer")
    runtime = assemble()
    await runtime.submit_message(**KEY, content="queued input")
    await submit_confirmation(
        runtime, **KEY, **dict(request_id=requested.request.request_id, approved=True)
    )
    await runtime.run(**KEY)
    assert len(approved) == 2
    assert observed == approved == [approved[0], approved[0]]
    assert provider.requests == finalized == [approved[0]]
    history = await runtime.history(**KEY)
    scheduled = [
        item.event
        for item in history
        if isinstance(item.event, CallAwaitingEvent)
        and item.event.operation_id == active.requested.operation_id
    ]
    assert len(scheduled) == 1
    assert all(event.input_fingerprint == approved[0].fingerprint for event in scheduled)
    restored = await runtime.restore(**KEY)
    restored_operation = restored.calls[active.requested.operation_id]
    assert restored_operation.requested_event_index == requested_index
    artifacts = restored.extension_events
    assert [event.phase for event in artifacts] == ["interception", "interception", "completion"]
    assert [event.name for event in artifacts] == ["reserved", "waiting", "settled"]
    assert all(event.operation_id == active.requested.operation_id for event in artifacts)
    assert all(event.causation_id and event.correlation_id for event in artifacts)
    for item in history:
        assert item.event.event_type != "model_request_prepared"
        if not isinstance(item.event, UserMessageEvent):
            assert "original" not in item.event.model_dump_json()
        assert "messages" not in item.event.model_dump()
    assert "runtime.model_preparers" not in restored.metadata

    # Later user messages remain available; approval data never enters model context.
    from dura_agent.runtime.model_context import project_model_events

    events = project_model_events(restored)
    assert any(
        isinstance(event, UserMessageEvent) and event.content == "later committed input"
        for event in events
    )
    assert all("Proceed?" not in event.model_dump_json() for event in events)
    assert all(
        not isinstance(event, (ModelCallFinishedEvent, ToolCallFinishedEvent))
        or restored.calls[event.operation_id].requested.parent_event_id is None
        for event in events
    )
    assert "session" in await store.ready_sessions()
    await runtime.run(**KEY)
    assert len(provider.requests) == 2
    assert provider.requests[1].events[-1].content == "queued input"
    assert any(
        isinstance(event, UserMessageEvent) and event.content == "later committed input"
        for event in provider.requests[1].events
    )
    assert all("Proceed?" not in event.model_dump_json() for event in provider.requests[1].events)
    assert finalized == provider.requests


@pytest.mark.parametrize("interrupt_at", [CallRequestedEvent, ExtensionEvent])
async def test_restart_reconstructs_request_at_operation_boundary(tmp_path, interrupt_at):
    provider = Provider()
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    decisions = []

    class Track(Policy):
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

        async def intercept(self, context):
            decisions.append(context.model_request)
            return await super().intercept(context)

    async def interrupt(envelope, call_next):
        if isinstance(envelope.event, interrupt_at):
            raise asyncio.CancelledError
        await call_next(envelope)

    control = Extension(
        id="policy", version="1", model_call=CallContributions(interceptors=(Track(),))
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(
            control,
            Extension(
                id="interrupt",
                version="1",
                event_commit=(interrupt,),
            ),
        ),
    )
    await runtime.initialize()
    original = (await runtime.submit_message(**KEY, content="original")).event
    with pytest.raises(asyncio.CancelledError):
        await runtime.run(**KEY)
    assert not provider.requests
    resumed = create_runtime(
        store=store, tool_executions=store, provider=provider, extensions=(control,)
    )
    await resumed.submit_message(**KEY, content="later inbox")
    await resumed.run(**KEY)
    assert len(provider.requests) == 1
    assert decisions == provider.requests * (2 if interrupt_at is ExtensionEvent else 1)
    assert provider.requests[0].events == (original,)
    assert len((await resumed.restore(**KEY)).extension_events) == 1


async def test_changed_history_fails_fingerprint_check_without_execution(tmp_path):
    from dura_agent.core.execution import Wait
    from dura_agent.runtime.model_context import build_model_request

    class WaitingPolicy(Policy):
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

        async def intercept(self, context):
            request = context.event(
                "confirmation.requested", {}, reply_name="confirmed", reply_version=1
            )
            return Wait(
                events=(request,),
                dependencies=(request.event_id,),
            )

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    provider = Provider()

    async def interrupt(envelope, call_next):
        if isinstance(envelope.event, CallAwaitingEvent):
            raise asyncio.CancelledError
        await call_next(envelope)

    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(
            Extension(
                id="policy",
                version="1",
                model_call=CallContributions(interceptors=(WaitingPolicy(),)),
            ),
            Extension(
                id="interrupt",
                version="1",
                event_commit=(interrupt,),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="original")
    with pytest.raises(asyncio.CancelledError):
        await runtime.run(**KEY)
    session = await runtime.restore(**KEY)
    original_artifacts = list(session.extension_events)
    proposal = ExtensionEvent(
        session_id="session",
        operation_id=session.active_call.requested.operation_id,
        source_id="policy",
        source_version="1",
        hook="model_call",
        phase="interception",
        name="uncommitted",
        value=1,
    )
    reply = session.extension_events[-1].reply("confirmed", True)
    session.apply(*(reply, proposal))
    session.apply(*(reply, proposal))
    assert session.extension_events == original_artifacts
    history = session.history
    creation = history[0]
    changed_creation = creation.model_copy(
        update={"config": session.config.model_copy(update={"system_prompt": "changed"})}
    )
    corrupted = AgentSession.from_history((changed_creation, *history[1:]))
    with pytest.raises(ValueError, match="model request changed"):
        build_model_request(corrupted.active_call.requested, corrupted, ())
    assert not provider.requests


async def test_wrappers_and_provider_cannot_mutate_pinned_request(tmp_path):
    approved = []
    finalizations = []
    requests = []
    settings = ModelSettings(name="chosen", reasoning_effort="high")

    class Inspect(Policy):
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before", "after")

        async def intercept(self, context):
            if context.phase == "before":
                approved.append(context.model_request.model_copy(deep=True))
            else:
                finalizations.append(context.model_request)
            return Continue()

    class MutatingProvider:
        async def complete(self, context: CallContext):
            request = context.model_request
            assert request is not None
            requests.append(request.model_copy(deep=True))
            request.tools[0].input_schema["provider"] = True
            request.events[1].tool_calls[0].arguments["text"] = "provider"
            request.events[2].result["text"] = "provider"
            return ModelCallFinishedEvent(
                session_id=context.session_id,
                operation_id=context.operation.operation_id,
                content="done",
            )

    async def wrapper(context, call_next):
        assert not hasattr(context, "session")
        assert context.run_id and context.event_id and context.attempt_id
        assert context.model_request == approved[0]
        await call_next(context)
        result = await call_next(context)
        context.model_request.tools[0].input_schema["wrapper"] = True
        context.model_request.events[1].tool_calls[0].arguments["text"] = "wrapper"
        return result

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=MutatingProvider(),
        default_session_config=AgentSessionConfig(
            max_operations_per_run=8, system_prompt="system", model=settings
        ),
        extensions=(
            builtin_tools_extension(enabled=("echo",)),
            Extension(
                id="isolation",
                version="1",
                model_call=CallContributions(
                    interceptors=(Inspect(),),
                    wrappers=(wrapper,),
                ),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.create_session(**KEY)
    session = await runtime.restore(**KEY)
    assert await store.acquire_run(**KEY, owner="writer", lease_seconds=60)
    echo = tool_call_request(
        session_id=KEY["session_id"],
        operation_id="echo",
        name="echo",
        arguments={"text": "original"},
    )
    dispatch = ToolCallDispatchedEvent(
        session_id="session",
        tool_call_id=echo.operation_id,
        tool_name=echo.name,
        tool_version="1",
        operation_fingerprint=echo.fingerprint,
        request=ToolDispatch(arguments=echo.arguments),
    )
    await store.append(
        **KEY,
        owner="writer",
        lease_seconds=60,
        expected_next_index=session.next_event_index,
        events=[
            UserMessageEvent(session_id="session", content="original"),
            *completed_model_events(
                "session",
                tool_calls=(
                    ToolCall(tool_call_id="echo", name="echo", arguments={"text": "original"}),
                ),
            ),
            echo.model_copy(update={"session_id": "session"}),
            dispatch,
            ToolCallFinishedEvent(
                session_id="session",
                tool_call_id="echo",
                request_id=dispatch.request.request_id,
                received_at=datetime.now(UTC),
                outcome="succeeded",
                result={"text": "original"},
            ),
        ],
    )
    await store.release_run(**KEY, owner="writer")
    await runtime.run(**KEY)
    assert requests == [approved[0], approved[0]]
    assert finalizations == approved
    assert requests[0].model == settings
    restored = await runtime.restore(**KEY)
    assert restored.config.model == settings
    assert restored.config.system_prompt == "system"
    original_call = next(
        event
        for event in restored.history
        if isinstance(event, ModelCallFinishedEvent) and event.tool_calls
    )
    assert original_call.tool_calls[0].arguments == {"text": "original"}
    from dura_agent.runtime.model_context import project_model_events

    selected = project_model_events(restored)
    selected[1].tool_calls[0].arguments["text"] = "projection"
    selected[2].result["text"] = "projection"
    assert original_call.tool_calls[0].arguments == {"text": "original"}
    assert restored.calls["echo"].tool_result.result == {"text": "original"}


@pytest.mark.parametrize("mutate", ["tools", "events"])
async def test_interceptors_cannot_mutate_nested_request_data(tmp_path, mutate):
    class Mutate(Policy):
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

        async def intercept(self, context):
            if mutate == "tools":
                context.model_request.tools[0].input_schema["changed"] = True
            else:
                object.__setattr__(context.model_request.events[0], "content", "changed")
            return Continue()

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    provider = Provider()
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(
            builtin_tools_extension(enabled=("echo",)),
            Extension(
                id="mutate",
                version="1",
                model_call=CallContributions(interceptors=(Mutate(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="original")
    with pytest.raises(ValueError, match="cannot mutate a model request"):
        await runtime.run(**KEY)
    assert not provider.requests
    events = [item.event for item in await runtime.history(**KEY)]
    assert all(
        event.content is None for event in events if isinstance(event, ModelCallFinishedEvent)
    )
    assert (
        next(event for event in events if isinstance(event, UserMessageEvent)).content == "original"
    )


async def test_model_result_cannot_be_rebound_to_the_current_operation(tmp_path):
    async def wrong_operation(context, call_next):
        result = await call_next(context)
        return result.model_copy(update={"operation_id": "another-operation"})

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    provider = Provider()
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(
            Extension(
                id="wrong-operation",
                version="1",
                model_call=CallContributions(wrappers=(wrong_operation,)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="original")
    with pytest.raises(ValueError, match="result operation_id does not match"):
        await runtime.run(**KEY)
    session = await runtime.restore(**KEY)
    assert session.active_call is None
    (operation,) = session.calls.values()
    assert operation.model_result.operation_id == operation.requested.operation_id
    assert operation.outcome == "failed" and operation.model_result.content is None
    assert "result operation_id does not match" in operation.model_result.error
    assert "another-operation" not in session.calls
    await runtime.run(**KEY)
    assert (await runtime.restore(**KEY)).history == session.history
    assert len(provider.requests) == 1


async def test_future_artifact_does_not_commit_decision_or_call_model(tmp_path):
    class BadPolicy(Policy):
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

        async def intercept(self, context):
            return Continue(
                events=(context.event(name="bad", value="bad", covers_through_event_index=100000),)
            )

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    provider = Provider()
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(
            Extension(
                id="bad",
                version="1",
                model_call=CallContributions(interceptors=(BadPolicy(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="original")
    with pytest.raises(ValueError, match="future"):
        await runtime.run(**KEY)
    events = [item.event for item in await runtime.history(**KEY)]
    assert not any(isinstance(event, ExtensionEvent) for event in events)
    failure = next(event for event in events if isinstance(event, ModelCallFinishedEvent))
    assert failure.error is not None and failure.content is None
    assert not provider.requests


async def test_failed_after_interceptor_preserves_result_without_reexecution(tmp_path):
    class FailedSettlement(Policy):
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("after",)

        async def intercept(self, context):
            raise ValueError("invalid settlement")

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    provider = Provider()
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(
            Extension(
                id="settlement",
                version="1",
                model_call=CallContributions(interceptors=(FailedSettlement(),)),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="original")
    with pytest.raises(ValueError, match="invalid settlement"):
        await runtime.run(**KEY)
    events = [item.event for item in await runtime.history(**KEY)]
    completion = next(event for event in events if isinstance(event, CallAwaitingEvent))
    assert await store.acquire_run(**KEY, owner="inspect", lease_seconds=60)
    saved = await store.pending_result(
        **KEY, operation_id=completion.operation_id, owner="inspect", lease_seconds=60
    )
    await store.release_run(**KEY, owner="inspect")
    assert completion.details == {"pending_result_id": saved.event_id}
    assert saved.content == "done" and saved.input_tokens == 4
    assert not any(isinstance(event, ModelCallFinishedEvent) for event in events)
    await runtime.run(**KEY)
    assert (await runtime.restore(**KEY)).active_call.blocked
    assert len(provider.requests) == 1


def test_request_rejects_broken_tool_pairs_and_non_json_extension_events():
    call = ModelCallFinishedEvent(
        **KEY,
        operation_id="model",
        content="",
        tool_calls=(ToolCall(tool_call_id="call", name="echo", arguments={}),),
    )
    with pytest.raises(ValidationError, match="missing tool results"):
        ModelRequest(events=(call,))
    with pytest.raises(ValidationError, match="unmatched tool result"):
        ModelRequest(
            events=(
                ToolCallFinishedEvent(
                    **KEY,
                    tool_call_id="unknown",
                    outcome="succeeded",
                    result="done",
                ),
            )
        )
    with pytest.raises(ValidationError):
        ExtensionEvent(
            session_id="session",
            operation_id="operation",
            source_id="policy",
            source_version="1",
            hook="model_call",
            phase="interception",
            name="bad",
            value=float("nan"),
        )
