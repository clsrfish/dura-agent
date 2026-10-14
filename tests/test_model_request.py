import asyncio
import hashlib
import json
from typing import ClassVar

import pytest
from pydantic import ValidationError

from dura_agent.adapters.sqlite import SqliteRuntimeStore
from dura_agent.composition import create_runtime
from dura_agent.core.events import (
    ExtensionArtifact,
    ExtensionArtifactRecordedEvent,
    InterceptionFailedEvent,
    InterceptionPassedEvent,
    OperationCompletedEvent,
    OperationRequestedEvent,
    OperationStartedEvent,
    ReasoningEvent,
    ToolCallFinishedEvent,
    UserMessageEvent,
)
from dura_agent.core.execution import Continue, InterceptionPhase, LifecycleObserver, Suspend
from dura_agent.core.interaction import InputRequest, InputResponse
from dura_agent.core.model import (
    AssistantModelMessage,
    ModelRequest,
    ModelResponse,
    ModelSettings,
    ToolModelMessage,
    UserModelMessage,
)
from dura_agent.core.session import AgentSessionConfig
from dura_agent.core.session.models import RunState
from dura_agent.core.tools.contracts import ToolCall
from dura_agent.extensions import Extension
from dura_agent.extensions.builtin.tools import builtin_tools_extension
from dura_agent.extensions.contracts import CallContributions

KEY = {"session_id": "session"}


def test_request_fingerprint_uses_complete_current_model() -> None:
    request = ModelRequest(messages=(UserModelMessage(content="Hello"),))
    payload = request.model_dump(mode="json")
    assert payload["model"] is None
    expected = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    assert request.fingerprint == expected


class Provider:
    def __init__(self):
        self.requests = []

    async def complete(self, request: ModelRequest):
        self.requests.append(request)
        return ModelResponse(content="done", input_tokens=4, output_tokens=2)


class Policy:
    phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

    id = "policy"
    version = "1"

    @property
    def binding(self):
        return {}

    async def intercept(self, context):
        return Continue(artifacts=(ExtensionArtifact(name="reserved", value=4),))


@pytest.mark.parametrize("kind,value", [("approval", True), ("input", "new human input")])
async def test_request_boundary_and_artifacts_survive_waiting_and_new_history(
    tmp_path, kind, value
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
                    artifacts=(
                        ExtensionArtifact(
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
            assert context.model_request.messages == (UserModelMessage(content="original"),)
            assert context.artifacts[0].artifact.name == "reserved"
            assert len(context.artifacts) == (2 if context.response else 1)
            if context.response is None:
                return Suspend(
                    request=InputRequest(
                        kind=kind,
                        prompt="Proceed?",
                        input_schema={"type": "boolean" if kind == "approval" else "string"},
                        allowed_actors=("operator",),
                    ),
                    artifacts=(ExtensionArtifact(name="waiting", value=True),),
                )
            return Continue()

    provider = Provider()
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    extension = Extension(
        id="model-controls",
        version="1",
        model_call=CallContributions(interceptors=(Budget(), Gate())),
    )

    def assemble():
        return create_runtime(
            store=store, tool_executions=store, provider=provider, extensions=(extension,)
        )

    runtime = assemble()
    await runtime.initialize()
    await runtime.submit_message(**KEY, content="original")
    assert (await runtime.run(**KEY)).state == RunState.WAITING
    assert not provider.requests
    session = await runtime.restore(**KEY)
    active = session.active_operation
    requested_index = active.requested_event_index
    requested = active.waiting
    # Even later committed history must not change the already-approved operation.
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
    await runtime.submit_response(
        **KEY,
        response=InputResponse(
            request_id=requested.request.request_id, actor_id="operator", value=value
        ),
    )
    assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    assert len(approved) == 1
    assert observed[0] == observed[1] == approved[0]
    assert provider.requests == finalized == approved
    history = await runtime.history(**KEY)
    passed = [item.event for item in history if isinstance(item.event, InterceptionPassedEvent)]
    assert len(passed) == 2
    assert all(event.model_request_fingerprint == approved[0].fingerprint for event in passed)
    restored = await runtime.restore(**KEY)
    restored_operation = restored.operations[active.operation.operation_id]
    assert restored_operation.requested_event_index == requested_index
    artifacts = restored.artifacts
    assert [event.phase for event in artifacts] == ["interception", "interception", "completion"]
    assert [event.artifact.name for event in artifacts] == ["reserved", "waiting", "settled"]
    assert all(event.operation_id == active.operation.operation_id for event in artifacts)
    assert all(event.causation_id and event.correlation_id for event in artifacts)
    for item in history:
        assert item.event.event_type != "model_request_prepared"
        if not isinstance(item.event, UserMessageEvent):
            assert "original" not in item.event.model_dump_json()
        assert "messages" not in item.event.model_dump()
    assert "runtime.model_preparers" not in restored.metadata

    # The queued message and human input remain available to the next operation.
    from dura_agent.runtime.model_context import project_model_messages

    messages = project_model_messages(restored)
    assert any(getattr(message, "content", "") == "later committed input" for message in messages)
    assert any("new human input" in getattr(message, "content", "") for message in messages) == (
        kind == "input"
    )
    assert "session" in await store.ready_sessions()
    assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    assert len(provider.requests) == 2
    assert provider.requests[1].messages[-1].content == "queued input"
    assert any(
        getattr(message, "content", "") == "later committed input"
        for message in provider.requests[1].messages
    )
    assert any(
        "new human input" in getattr(message, "content", "")
        for message in provider.requests[1].messages
    ) == (kind == "input")
    assert finalized == provider.requests


@pytest.mark.parametrize(
    "interrupt_at", [OperationRequestedEvent, InterceptionPassedEvent, OperationStartedEvent]
)
async def test_restart_reconstructs_request_at_operation_boundary(tmp_path, interrupt_at):
    provider = Provider()
    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    decisions = []

    class Track(Policy):
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

        async def intercept(self, context):
            decisions.append(context.model_request)
            return await super().intercept(context)

    async def interrupt(envelope):
        if isinstance(envelope.event, interrupt_at):
            raise asyncio.CancelledError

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
    await runtime.submit_message(**KEY, content="original")
    with pytest.raises(asyncio.CancelledError):
        await runtime.run(**KEY)
    assert not provider.requests
    resumed = create_runtime(
        store=store, tool_executions=store, provider=provider, extensions=(control,)
    )
    await resumed.submit_message(**KEY, content="later inbox")
    assert (await resumed.run(**KEY)).state == RunState.COMPLETED
    assert provider.requests == decisions
    assert provider.requests[0].messages == (UserModelMessage(content="original"),)
    assert len((await resumed.restore(**KEY)).artifacts) == 1


async def test_changed_history_fails_fingerprint_check_without_execution(tmp_path):
    from dura_agent.runtime.model_context import build_model_request

    store = SqliteRuntimeStore(tmp_path / "runtime.db")
    provider = Provider()

    async def interrupt(envelope):
        if isinstance(envelope.event, InterceptionPassedEvent):
            raise asyncio.CancelledError

    runtime = create_runtime(
        store=store,
        tool_executions=store,
        provider=provider,
        extensions=(
            Extension(
                id="policy",
                version="1",
                model_call=CallContributions(interceptors=(Policy(),)),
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
    original_artifacts = list(session.artifacts)
    proposal = ExtensionArtifactRecordedEvent(
        session_id="session",
        operation_id=session.active_operation.operation.operation_id,
        source_id="policy",
        source_version="1",
        hook="model_call",
        phase="interception",
        artifact=ExtensionArtifact(name="uncommitted", value=1),
    )
    session.validate_events((proposal,))
    session.validate_events((proposal,))
    assert session.artifacts == original_artifacts
    object.__setattr__(session.record.config, "system_prompt", "changed")
    with pytest.raises(ValueError, match="model request changed"):
        build_model_request(session.active_operation.operation, session, ())
    assert not provider.requests


async def test_wrappers_observers_and_provider_cannot_mutate_pinned_request(tmp_path):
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
        async def complete(self, request):
            requests.append(request.model_copy(deep=True))
            request.tools[0].input_schema["provider"] = True
            request.messages[2].tool_calls[0].arguments["text"] = "provider"
            request.messages[3].result["text"] = "provider"
            return ModelResponse(content="done")

    async def observer(context):
        object.__setattr__(context.model, "name", "observer")
        context.operation.arguments["observer"] = True

    async def wrapper(context, call_next):
        object.__setattr__(context.session.record.config, "model", ModelSettings(name="wrapper"))
        object.__setattr__(context.session.record.config, "system_prompt", "wrapper")
        for envelope in context.session.history:
            event = envelope.event
            if isinstance(event, ReasoningEvent):
                event.tool_calls[0].arguments["text"] = "wrapper"
            elif isinstance(event, ToolCallFinishedEvent):
                event.result["text"] = "wrapper"
        await call_next(context)
        return await call_next(context)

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
                    control_wrappers=(wrapper,),
                    observers=(LifecycleObserver(started=observer),),
                ),
            ),
        ),
    )
    await runtime.initialize()
    await runtime.create_session(**KEY)
    session = await runtime.restore(**KEY)
    assert await store.acquire_run(**KEY, owner="writer", lease_seconds=60)
    await store.append(
        **KEY,
        owner="writer",
        lease_seconds=60,
        expected_next_index=session.next_event_index,
        events=[
            UserMessageEvent(session_id="session", content="original"),
            ReasoningEvent(
                session_id="session",
                content="",
                tool_calls=(
                    ToolCall(tool_call_id="echo", name="echo", arguments={"text": "original"}),
                ),
            ),
            ToolCallFinishedEvent(
                session_id="session",
                tool_call_id="echo",
                outcome="succeeded",
                result={"text": "original"},
            ),
        ],
    )
    await store.release_run(**KEY, owner="writer")
    assert (await runtime.run(**KEY)).state == RunState.COMPLETED
    assert requests == [approved[0], approved[0]]
    assert finalizations == approved
    assert requests[0].model == settings
    restored = await runtime.restore(**KEY)
    assert restored.record.config.model == settings
    assert restored.record.config.system_prompt == "system"
    original_call = next(
        item.event
        for item in restored.history
        if isinstance(item.event, ReasoningEvent) and item.event.tool_calls
    )
    assert original_call.tool_calls[0].arguments == {"text": "original"}


@pytest.mark.parametrize("mutate", ["tools", "messages"])
async def test_interceptors_cannot_mutate_nested_request_data(tmp_path, mutate):
    class Mutate(Policy):
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

        async def intercept(self, context):
            if mutate == "tools":
                context.model_request.tools[0].input_schema["changed"] = True
            else:
                object.__setattr__(context.model_request.messages[0], "content", "changed")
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
    assert not any(isinstance(event, InterceptionPassedEvent) for event in events)
    assert (
        next(event for event in events if isinstance(event, UserMessageEvent)).content == "original"
    )


async def test_future_artifact_does_not_commit_decision_or_call_model(tmp_path):
    class BadPolicy(Policy):
        phases: ClassVar[tuple[InterceptionPhase, ...]] = ("before",)

        async def intercept(self, context):
            return Continue(
                artifacts=(
                    ExtensionArtifact(name="bad", value="bad", covers_through_event_index=100000),
                ),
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
    assert not any(
        isinstance(event, InterceptionPassedEvent | ExtensionArtifactRecordedEvent)
        for event in events
    )
    assert any(isinstance(event, InterceptionFailedEvent) for event in events)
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
    completion = next(event for event in events if isinstance(event, OperationCompletedEvent))
    assert completion.details["uncommitted_result"]["content"] == "done"
    assert completion.details["uncommitted_result"]["input_tokens"] == 4
    assert not any(isinstance(event, ReasoningEvent) for event in events)
    assert (await runtime.run(**KEY)).state == RunState.BLOCKED
    assert len(provider.requests) == 1


def test_request_rejects_broken_tool_pairs_and_non_json_artifacts():
    call = AssistantModelMessage(
        content="", tool_calls=(ToolCall(tool_call_id="call", name="echo", arguments={}),)
    )
    with pytest.raises(ValidationError, match="missing tool results"):
        ModelRequest(messages=(call,))
    with pytest.raises(ValidationError, match="unmatched tool result"):
        ModelRequest(
            messages=(
                ToolModelMessage(
                    tool_call_id="unknown",
                    outcome="succeeded",
                    result="done",
                ),
            )
        )
    with pytest.raises(ValidationError):
        ExtensionArtifact(name="bad", value=float("nan"))
