"""GitHub Copilot provider integration within the Harness Runtime."""

import json
from dataclasses import dataclass, replace
from datetime import UTC, datetime

import httpx
import pytest

from duraagent.harness.codec import decode_event, encode_event
from duraagent.harness.domain import (
    CallStartedEvent,
    ModelResponseMetadata,
    ModelResultEvent,
    ModelSettings,
    SessionChoices,
    ToolCallRequestEvent,
)
from duraagent.harness.extensions.api import (
    BoundTool,
    Extension,
    ExtensionRegistry,
)
from duraagent.harness.extensions.github_copilot import github_copilot, register
from duraagent.harness.runtime import create_runtime
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from tests._support.copilot import MODEL, TOOL, output, wire_calls
from tests._support.copilot import authenticated as authenticated
from tests._support.copilot import completion as completion
from tests._support.copilot import litellm as litellm
from tests._support.spec import spec


@dataclass(frozen=True)
class Arguments:
    value: int


@spec(
    given="definitive or truncated tool responses",
    when="restored",
    then="runtime owns recovery",
)
@pytest.mark.parametrize("incomplete", [False, True])
async def test_runtime_keeps_tool_execution_and_recovery_ownership(
    litellm, completion, tmp_path, incomplete
):
    calls, responses = completion
    effects = []

    async def add(arguments, context):
        effects.append(arguments.value)
        return arguments.value + 1

    extension = Extension(
        id="arithmetic",
        version="1",
        tools=(BoundTool(definition=TOOL, arguments_type=Arguments, handler=add),),
    )
    store = SqliteStore(location=tmp_path / "store", now=lambda: datetime.now(UTC))
    choices = SessionChoices(model=ModelSettings(name=MODEL), tools=("add",))

    def runtime():
        return create_runtime(
            default_session_config=choices,
            store=store,
            tool_executions=store,
            extensions=(
                extension,
                github_copilot(),
            ),
        )

    responses.append(
        output(
            litellm, content="", reason="length" if incomplete else "tool_calls", calls=wire_calls()
        )
    )
    if not incomplete:
        responses.append(output(litellm, content="3"))
    first = runtime()
    await first.initialize()
    await first.submit_message(session_id="session", content="Add one to two")
    if incomplete:
        with pytest.raises(ValueError, match="not definitive"):
            await first.run(session_id="session")
    else:
        await first.run(session_id="session")
    restored = await runtime().restore(session_id="session")
    before = len(calls)
    await runtime().run(session_id="session")
    assert len(calls) == before
    if incomplete:
        assert restored.active_call is None and effects == []
        last = restored.history[-1]
        assert isinstance(last, ModelResultEvent)
        assert last.outcome == "failed"
        assert not any(
            isinstance(event, CallStartedEvent) and event.result_spec is not None
            for event in restored.history
        )
    else:
        assert restored.active_call is None and effects == [2]
        last = restored.history[-1]
        assert isinstance(last, ModelResultEvent)
        assert len(calls) == 2 and last.content == "3"
        assert json.loads(calls[1]["messages"][-1]["content"]) == {
            "outcome": "succeeded",
            "result": 3,
        }


@spec(
    given="stop or non-definitive LiteLLM responses",
    when="rebuilt",
    then="evidence survives",
)
@pytest.mark.parametrize("reason", ["stop", "length", "content_filter"])
async def test_real_litellm_response_evidence_survives_runtime_rejection_and_reconstruction(
    litellm, monkeypatch, tmp_path, reason
):
    requests, outcomes, effects = [], [], []
    metadata = ModelResponseMetadata(
        response_id="actual-response", model="reported-model", input_tokens=0, output_tokens=7
    )

    async def send(client, request, **kwargs):
        assert request.url.host == "api.githubcopilot.com"
        requests.append(request)
        message: dict[str, object] = {"role": "assistant", "content": "unaccepted-partial-content"}
        if reason != "stop":
            message["tool_calls"] = wire_calls()
        return httpx.Response(
            200,
            request=request,
            json={
                "id": metadata.response_id,
                "object": "chat.completion",
                "created": 1,
                "model": metadata.model,
                "choices": [{"index": 0, "finish_reason": reason, "message": message}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 7, "total_tokens": 7},
            },
        )

    async def add(arguments, context):
        effects.append(arguments.value)
        return arguments.value + 1

    class _Observe:
        id = "observe"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            try:
                report = await call_next()
            except BaseException as error:
                error_report = getattr(error, "report", None)
                if error_report is not None:
                    outcomes.append(error_report)
                raise
            outcomes.append(report)
            return report

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    store = SqliteStore(location=tmp_path / "store", now=lambda: datetime.now(UTC))
    extensions = (
        github_copilot(),
        Extension(
            id="arithmetic",
            version="1",
            tools=(BoundTool(definition=TOOL, arguments_type=Arguments, handler=add),),
        ),
        Extension(id="observe", version="1", model_call=(_Observe(),)),
    )

    def runtime():
        return create_runtime(
            store=store,
            tool_executions=store,
            extensions=extensions,
            default_session_config=SessionChoices(model=ModelSettings(name=MODEL)),
        )

    first = runtime()
    await first.initialize()
    await first.submit_message(session_id="s", content="work")
    if reason == "stop":
        await first.run(session_id="s")
    else:
        with pytest.raises(ValueError, match="Execution report is not definitive"):
            await first.run(session_id="s")
    rebuilt = runtime()
    session = await rebuilt.restore(session_id="s")
    final = next(event for event in session.history if isinstance(event, ModelResultEvent))
    assert len(requests) == len(outcomes) == 1 and effects == []
    assert final.metadata == outcomes[0].metadata == metadata
    assert final.stop_reason == outcomes[0].stop_reason == reason
    assert decode_event(encode_event(final)) == final
    assert not any(isinstance(event, ToolCallRequestEvent) for event in session.history)
    if reason != "stop":
        assert final.outcome == outcomes[0].outcome == "failed"
        assert final.content is outcomes[0].content is None
        assert final.tool_calls == outcomes[0].tool_calls == ()
        assert "unaccepted-partial-content" not in encode_event(final) + repr(outcomes)
    else:
        assert final.outcome == "succeeded"
    await rebuilt.run(session_id="s")
    assert len(requests) == len(outcomes) == 1


@spec(
    given="two store dirs with same provider_id",
    when="listing models",
    then="names match",
)
async def test_host_provider_identity_does_not_depend_on_store_directory(litellm, tmp_path):
    from duraagent.services.bootstrap import create_service_runtime

    for name in ("left", "right"):
        registry = ExtensionRegistry()
        declaration = register(registry)
        runtime = await create_service_runtime(
            tmp_path / name,
            extension_registry=registry,
            extension_specs=(
                replace(declaration, config={"instances": [{"provider_id": "team"}]}),
            ),
        )
        models = await runtime.models()
        assert [model.name for model in models] == [
            "team/openai/gpt-4.1",
            "team/anthropic/claude-sonnet-4",
        ]
        await runtime.close()
