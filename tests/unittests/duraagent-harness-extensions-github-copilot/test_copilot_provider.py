"""GitHub Copilot model provider request mapping and response translation."""

import asyncio
import json
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import pairwise
from typing import Any, cast

import httpx
import pytest

from duraagent.harness.domain import (
    CallAttemptFailedEvent,
    CallOrigin,
    ContentBlock,
    Event,
    ModelResultEvent,
    ModelSettings,
    ModelToolCall,
    SessionChoices,
    ToolCallRequestEvent,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.extensions.api import BoundProvider, BoundTool, Extension, Json, ToolContext
from duraagent.harness.extensions.github_copilot import (
    GitHubCopilotProvider,
)
from duraagent.harness.runtime import EphemeralUpdate, create_runtime
from duraagent.services.testing import create_store
from tests._support.copilot import (
    MODEL,
    TOOL,
    model_context,
    model_entry,
    observed,
    output,
    wire_calls,
)
from tests._support.copilot import authenticated as authenticated
from tests._support.copilot import completion as completion
from tests._support.copilot import litellm as litellm
from tests._support.spec import spec


@pytest.fixture
def catalog_http(authenticated, monkeypatch):
    requests, responses = [], []

    async def send(client, request, **kwargs):
        requests.append(request)
        assert responses, "Unexpected catalog request"
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        response.request = request
        return response

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return requests, responses


@spec(
    given="authenticated catalog HTTP",
    when="listing models",
    then="it queries without invoking",
)
async def test_catalog_queries_authenticated_endpoint_and_refreshes_without_invocation(
    catalog_http, authenticated, monkeypatch
):
    requests, responses = catalog_http
    responses.extend(
        httpx.Response(200, json={"data": [model_entry(model)]})
        for model in ("gpt-4.1", "new-model")
    )

    async def no_completion(**kwargs):
        raise AssertionError("Catalog discovery must not invoke a model")

    monkeypatch.setattr(authenticated, "acompletion", no_completion)
    provider = GitHubCopilotProvider(instance_id="work")
    first, second = await provider.models(), await provider.models()
    assert [model.name for model in first] == ["work/openai/gpt-4.1"]
    assert [model.name for model in second] == ["work/openai/new-model"]
    assert second[0].provider_type == "github-copilot"
    assert len(requests) == 2
    assert all(str(request.url) == "https://api.githubcopilot.com/models" for request in requests)
    assert all(request.method == "GET" for request in requests)
    assert all(
        request.headers["Authorization"] == "Bearer offline-test-token" for request in requests
    )
    assert all("copilot-integration-id" in request.headers for request in requests)


@spec(
    given="mixed catalog entries",
    when="listing per instance",
    then="chat models stay scoped",
)
async def test_catalog_separates_instances_and_keeps_non_picker_chat_models(catalog_http):
    _, responses = catalog_http
    data = [
        model_entry(model_picker_enabled=False),
        model_entry("disabled", policy={"state": "disabled"}),
        model_entry("embedding", capabilities={"type": "embeddings"}),
        model_entry("responses", supported_endpoints=["/responses"]),
    ]
    responses.extend(httpx.Response(200, json={"data": data}) for _ in range(2))
    work = await GitHubCopilotProvider(instance_id="work").models()
    personal = await GitHubCopilotProvider(instance_id="personal").models()
    assert [model.name for model in work] == ["work/openai/gpt-4.1"]
    assert [model.name for model in personal] == ["personal/openai/gpt-4.1"]
    assert work[0].provider_type == personal[0].provider_type == "github-copilot"


@spec(
    given="empty or endpoint-omitted catalog data",
    when="listing models",
    then="both succeed",
)
async def test_catalog_allows_empty_availability_and_optional_endpoint_metadata(catalog_http):
    _, responses = catalog_http
    entry = model_entry()
    del entry["supported_endpoints"]
    responses.extend(
        (httpx.Response(200, json={"data": []}), httpx.Response(200, json={"data": [entry]}))
    )
    provider = GitHubCopilotProvider()
    assert await provider.models() == ()
    assert [model.name for model in await provider.models()] == [MODEL]


@spec(
    given="rich catalog metadata",
    when="listing models",
    then="limits and efforts are parsed",
)
async def test_catalog_extracts_display_name_reasoning_efforts_and_token_limits(catalog_http):
    _, responses = catalog_http
    data = [
        model_entry(
            "claude-sonnet-4.6",
            vendor="Anthropic",
            name="Claude Sonnet 4.6",
            capabilities={
                "type": "chat",
                "supports": {"reasoning_effort": ["low", "medium", "high"]},
                "limits": {
                    "max_context_window_tokens": 200_000,
                    "max_output_tokens": 64_000,
                },
            },
        ),
        model_entry(
            "gpt-4o",
            vendor="Azure OpenAI",
            name="GPT-4o",
            capabilities={
                "type": "chat",
                "supports": {"tool_calls": True},
                "limits": {"max_context_window_tokens": 128_000},
            },
        ),
    ]
    responses.append(httpx.Response(200, json={"data": data}))
    models = await GitHubCopilotProvider().models()
    assert len(models) == 2

    sonnet, gpt4o = models
    assert sonnet.display_name == "Claude Sonnet 4.6"
    assert sonnet.reasoning_efforts == ("low", "medium", "high")
    assert sonnet.max_context_window_tokens == 200_000
    assert sonnet.max_output_tokens == 64_000

    assert gpt4o.display_name == "GPT-4o"
    assert gpt4o.vendor == "azure openai"
    assert gpt4o.name == "github-copilot/azure%20openai/gpt-4o"
    assert gpt4o.reasoning_efforts == ()
    assert gpt4o.max_context_window_tokens == 128_000
    assert gpt4o.max_output_tokens is None


@spec(
    given="malformed or duplicate catalog entries",
    when="listing models",
    then="ValueError raises",
)
@pytest.mark.parametrize(
    "data",
    [
        None,
        {},
        [None],
        [model_entry(vendor="")],
        [model_entry(model="")],
        [model_entry(capabilities=None)],
        [model_entry(capabilities={"type": 7})],
        [model_entry(policy={})],
        [model_entry(supported_endpoints="/chat/completions")],
        [model_entry(supported_endpoints=[7])],
        [model_entry(), model_entry()],
    ],
)
async def test_malformed_or_duplicate_catalog_fails_explicitly(catalog_http, data):
    requests, responses = catalog_http
    responses.append(httpx.Response(200, json={"data": data}))
    with pytest.raises(ValueError):
        await GitHubCopilotProvider().models()
    assert len(requests) == 1


@spec(
    given="invalid JSON catalog bodies",
    when="listing models",
    then="ValueError is raised",
)
@pytest.mark.parametrize("body", ['{"data":[],"data":[]}', '{"data": NaN}', "not json", "{}"])
async def test_catalog_rejects_invalid_json_without_fallback(catalog_http, body):
    _, responses = catalog_http
    responses.append(httpx.Response(200, text=body))
    with pytest.raises(ValueError):
        await GitHubCopilotProvider().models()


@spec(
    given="catalog HTTP error statuses",
    when="listing models",
    then="matching errors raise once",
)
@pytest.mark.parametrize(
    ("status", "error"),
    [
        (401, PermissionError),
        (403, PermissionError),
        (429, ConnectionError),
        (503, ConnectionError),
        (302, ValueError),
        (404, ValueError),
    ],
)
async def test_catalog_http_failures_are_not_empty_success_or_retried(catalog_http, status, error):
    requests, responses = catalog_http
    responses.append(httpx.Response(status, headers={"Location": "https://untrusted.example"}))
    with pytest.raises(error):
        await GitHubCopilotProvider().models()
    assert len(requests) == 1


@spec(
    given="catalog transport errors",
    when="listing models",
    then="typed errors keep their cause",
)
@pytest.mark.parametrize(
    ("failure", "error"),
    [
        (httpx.ReadTimeout("timeout"), TimeoutError),
        (httpx.ConnectError("unavailable"), ConnectionError),
    ],
)
async def test_catalog_transport_failures_keep_their_cause(catalog_http, failure, error):
    requests, responses = catalog_http
    responses.append(failure)
    with pytest.raises(error) as caught:
        await GitHubCopilotProvider().models()
    assert caught.value.__cause__ is failure
    assert len(requests) == 1


@spec(
    given="an untrusted API endpoint",
    when="listing models",
    then="it fails before any request",
)
@pytest.mark.parametrize(
    "endpoint",
    [
        "http://api.githubcopilot.com",
        "https://untrusted.example",
        "https://api.githubcopilot.com.evil",
        "https://user@api.githubcopilot.com",
        "https://api.githubcopilot.com:8000",
        "https://api.githubcopilot.com/path",
        "https://api.githubcopilot.com?query",
    ],
)
async def test_catalog_does_not_send_credentials_to_an_invalid_endpoint(
    catalog_http, monkeypatch, endpoint
):
    from litellm.llms.github_copilot.authenticator import Authenticator

    requests, _ = catalog_http
    monkeypatch.setattr(Authenticator, "get_api_base", lambda self: endpoint)
    with pytest.raises(ValueError, match="API endpoint"):
        await GitHubCopilotProvider().models()
    assert requests == []


@spec(
    given="a mismatched model identity",
    when="completing",
    then="ValueError raises without remap",
)
@pytest.mark.parametrize(
    "identity", ["personal/openai/gpt-4.1", "work/anthropic/gpt-4.1", "work/openai/missing"]
)
async def test_invocation_never_remaps_instance_vendor_or_model(
    catalog_http, authenticated, monkeypatch, identity
):
    requests, responses = catalog_http
    responses.append(httpx.Response(200, json={"data": [model_entry()]}))

    async def no_completion(**kwargs):
        raise AssertionError("Unresolved model identity must not reach completion")

    monkeypatch.setattr(authenticated, "acompletion", no_completion)
    with pytest.raises(ValueError):
        await GitHubCopilotProvider(instance_id="work").complete(
            model_context(settings=ModelSettings(name=identity)),
            session_id="session",
            call_id="call",
        )
    assert len(requests) == (0 if identity.startswith("personal/") else 1)


@spec(
    given="a 429 Retry-After on one instance",
    when="another lists models",
    then="it throttles",
)
async def test_catalog_retry_after_throttles_another_instance(catalog_http):
    requests, responses = catalog_http
    responses.extend(
        (httpx.Response(429, headers={"Retry-After": "2"}), httpx.Response(200, json={"data": []}))
    )
    started = asyncio.get_running_loop().time()
    with pytest.raises(ConnectionError, match="rate limited"):
        await GitHubCopilotProvider(instance_id="work").models()
    assert await GitHubCopilotProvider(instance_id="personal").models() == ()
    assert asyncio.get_running_loop().time() - started >= 2
    assert len(requests) == 2


@spec(
    given="blank or None instance_id",
    when="constructing provider",
    then="ValueError is raised",
)
@pytest.mark.parametrize("instance_id", ["", " ", None])
def test_provider_instance_identity_must_be_nonblank(instance_id):
    with pytest.raises(ValueError):
        GitHubCopilotProvider(instance_id=instance_id)


@spec(
    given="a plain completion request",
    when="completing",
    then="inputs stay intact and direct",
)
async def test_plain_completion_preserves_input_and_has_no_hidden_execution(litellm, completion):
    calls, responses = completion
    responses.append(output(litellm))
    request = model_context(
        settings=ModelSettings(name=MODEL, reasoning_effort="high"), tools=(TOOL,)
    )
    result = await GitHubCopilotProvider().complete(
        request, session_id="session", call_id="current"
    )
    assert result.content == "done" and result.definitive
    assert (result.session_id, result.call_id) == ("session", "current")
    sent = calls[0]
    assert sent["messages"] == [
        {"role": "system", "content": "System instructions"},
        {"role": "user", "content": "Hello"},
    ]
    assert sent["model"] == "github_copilot/gpt-4.1" and sent["reasoning_effort"] == "high"
    assert sent["n"] == 1 and sent["stream"] is False
    assert sent["num_retries"] == 0 and sent["fallbacks"] == []
    assert sent["drop_params"] is False and sent["caching"] is False
    assert sent["tools"][0]["function"]["parameters"] == TOOL.input_schema
    sent["tools"][0]["function"]["parameters"]["required"].clear()
    assert request.tools[0].input_schema["required"] == ["value"]
    assert litellm.disable_copilot_system_to_assistant is True


@spec(
    given="a standalone prompt without events",
    when="completing",
    then="only that prompt sends",
)
async def test_child_prompt_is_sent_without_root_conversation(litellm, completion):
    calls, responses = completion
    responses.append(output(litellm))
    await GitHubCopilotProvider().complete(
        model_context(events=(), prompt="Only this task", system=""),
        session_id="session",
        call_id="current",
    )
    assert calls[0]["messages"] == [{"role": "user", "content": "Only this task"}]
    assert calls[0]["tools"] is None


@spec(
    given="same or different sessions",
    when="completing",
    then="idempotency is session-scoped",
)
async def test_idempotency_uses_session_scoped_call_identity(litellm, completion):
    calls, responses = completion
    responses.extend(output(litellm) for _ in range(3))
    original = model_context(events=(), prompt="Work")
    for session_id in ("session", "session", "other"):
        await GitHubCopilotProvider().complete(
            deepcopy(original), session_id=session_id, call_id="current"
        )
    keys = [call["extra_headers"]["Idempotency-Key"] for call in calls]
    assert keys[0] == keys[1] and keys[0] != keys[2]


@spec(
    given="blank session_id or call_id",
    when="completing",
    then="ValueError raises before calls",
)
@pytest.mark.parametrize("fault", ["session_id", "call_id"])
async def test_provider_requires_nonblank_execution_identity(completion, fault):
    calls, _ = completion
    identities = {"session_id": "session", "call_id": "current"}
    identities[fault] = ""
    with pytest.raises(ValueError, match="nonblank"):
        await GitHubCopilotProvider().complete(model_context(), **identities)
    assert calls == []


@spec(
    given="repeated tool call IDs and failures",
    when="completing",
    then="IDs pair and errors stay",
)
async def test_history_pairs_response_scoped_ids_and_preserves_failures(litellm, completion):
    calls, responses = completion
    responses.append(output(litellm))
    events: list[Event] = [UserInputEvent(session_id="session", content="Calculate")]
    for model_call in ("first", "second"):
        events.extend(
            (
                ModelResultEvent(
                    session_id="session",
                    call_id=model_call,
                    content="",
                    tool_calls=(
                        ModelToolCall(tool_call_id="same", name="add", arguments={"value": 2}),
                    ),
                ),
                ToolCallRequestEvent(
                    session_id="session",
                    call_id=f"tool-{model_call}",
                    name="add",
                    arguments={"value": 2},
                    origin=CallOrigin(
                        call_id=model_call, status="completed", point="result", key="same"
                    ),
                ),
                ToolResultEvent(
                    session_id="session",
                    call_id=f"tool-{model_call}",
                    outcome="failed",
                    result="Rejected",
                ),
            )
        )
    events.append(
        ModelResultEvent(
            session_id="session", call_id="failed", outcome="failed", error="Previous failure"
        )
    )
    await GitHubCopilotProvider().complete(
        model_context(events=tuple(events)), session_id="session", call_id="current"
    )
    messages = calls[0]["messages"]
    first, second = messages[2]["tool_calls"][0]["id"], messages[4]["tool_calls"][0]["id"]
    assert first != second and len(first) <= 64
    assert messages[3]["tool_call_id"] == first and messages[5]["tool_call_id"] == second
    assert json.loads(messages[3]["content"]) == {"outcome": "failed", "result": "Rejected"}
    assert json.loads(messages[6]["content"]) == {"outcome": "failed", "error": "Previous failure"}


@spec(
    given="an ExternalInputEvent",
    when="completing",
    then="it projects as JSON user content",
)
async def test_external_input_event_projects_as_deterministic_user_message(litellm, completion):
    from duraagent.harness.domain import ExternalInputEvent

    calls, responses = completion
    responses.append(output(litellm))
    external = ExternalInputEvent(
        session_id="session",
        source="webhook",
        name="deploy.finished",
        value={"ok": True, "count": 2},
    )
    await GitHubCopilotProvider().complete(
        model_context(events=(external,)), session_id="session", call_id="current"
    )
    messages = calls[0]["messages"]
    user_messages = [message for message in messages if message["role"] == "user"]
    assert len(user_messages) == 1
    assert json.loads(user_messages[0]["content"]) == {
        "source": "webhook",
        "name": "deploy.finished",
        "value": {"ok": True, "count": 2},
    }


@spec(
    given="inputs during open tool calls",
    when="completing",
    then="they defer after tool results",
)
async def test_interleaved_inputs_during_open_tool_calls_are_deferred_after_tool_results(
    litellm, completion
):
    from duraagent.harness.domain import ExternalInputEvent

    calls, responses = completion
    responses.append(output(litellm))
    events = (
        UserInputEvent(session_id="session", content="Run checks"),
        ModelResultEvent(
            session_id="session",
            call_id="model-1",
            content="",
            tool_calls=(
                ModelToolCall(tool_call_id="tc-1", name="add", arguments={"value": 1}),
                ModelToolCall(tool_call_id="tc-2", name="add", arguments={"value": 2}),
            ),
        ),
        ToolCallRequestEvent(
            session_id="session",
            call_id="tool-1",
            name="add",
            arguments={"value": 1},
            origin=CallOrigin(call_id="model-1", status="completed", point="result", key="tc-1"),
        ),
        ExternalInputEvent(
            session_id="session",
            source="webhook",
            name="ci.update",
            value={"status": "running"},
        ),
        ToolResultEvent(session_id="session", call_id="tool-1", outcome="succeeded", result=1),
        UserInputEvent(session_id="session", content="Also check logs"),
        ToolCallRequestEvent(
            session_id="session",
            call_id="tool-2",
            name="add",
            arguments={"value": 2},
            origin=CallOrigin(call_id="model-1", status="completed", point="result", key="tc-2"),
        ),
        ToolResultEvent(session_id="session", call_id="tool-2", outcome="succeeded", result=2),
    )
    await GitHubCopilotProvider().complete(
        model_context(events=events), session_id="session", call_id="current"
    )
    messages = calls[0]["messages"]
    roles = [message["role"] for message in messages]
    assert roles == ["system", "user", "assistant", "tool", "tool", "user", "user"]
    assert messages[1]["content"] == "Run checks"
    assert json.loads(messages[3]["content"]) == {"outcome": "succeeded", "result": 1}
    assert json.loads(messages[4]["content"]) == {"outcome": "succeeded", "result": 2}
    assert json.loads(messages[5]["content"]) == {
        "source": "webhook",
        "name": "ci.update",
        "value": {"status": "running"},
    }
    assert messages[6]["content"] == "Also check logs"


@spec(
    given="a tool_calls response",
    when="completing",
    then="tool calls return as proposals",
)
async def test_tool_calls_are_proposals_not_effects(litellm, completion):
    _, responses = completion
    responses.append(
        output(litellm, content=cast(Any, None), reason="tool_calls", calls=wire_calls())
    )
    result = await GitHubCopilotProvider().complete(
        model_context(tools=(TOOL,)), session_id="session", call_id="current"
    )
    assert result.definitive and result.content == ""
    assert result.tool_calls == (
        ModelToolCall(tool_call_id="proposal", name="add", arguments={"value": 2}),
    )


@spec(
    given="a non-stop finish reason",
    when="completing",
    then="the result is non-definitive",
)
@pytest.mark.parametrize("reason", ["length", "content_filter", "unknown"])
async def test_incomplete_response_never_becomes_a_definitive_result(litellm, completion, reason):
    _, responses = completion
    responses.append(output(litellm, content="Partial", reason=reason))
    result = await GitHubCopilotProvider().complete(
        model_context(), session_id="session", call_id="current"
    )
    assert result.content == "Partial" and result.stop_reason == reason
    assert not result.definitive
    with pytest.raises(ValueError):
        result.final_result()


@spec(
    given="invalid tool call arguments",
    when="completing",
    then="ValueError is raised",
)
@pytest.mark.parametrize(
    "arguments",
    [
        "{",
        "[]",
        '{"value":NaN}',
        '{"value":2,"value":3}',
        '{"value":"2"}',
        '{"other":2}',
    ],
)
async def test_invalid_tool_arguments_are_rejected(litellm, completion, arguments):
    _, responses = completion
    responses.append(output(litellm, reason="tool_calls", calls=wire_calls(arguments=arguments)))
    with pytest.raises(ValueError):
        await GitHubCopilotProvider().complete(
            model_context(tools=(TOOL,)), session_id="session", call_id="current"
        )


@spec(
    given="malformed completion payloads",
    when="completing",
    then="ValueError is raised",
)
@pytest.mark.parametrize(
    "fault",
    [
        "no-choice",
        "multiple-choices",
        "missing-reason",
        "missing-content",
        "no-tool",
        "unexpected-tool",
        "duplicate-id",
        "wrong-finish",
    ],
)
async def test_malformed_responses_are_not_success_shaped(litellm, completion, fault):
    _, responses = completion
    result = output(litellm)
    if fault == "no-choice":
        result.choices.clear()
    elif fault == "multiple-choices":
        result.choices *= 2
    elif fault == "missing-reason":
        result.choices[0].finish_reason = None
    elif fault == "missing-content":
        result.choices[0].message.content = None
    elif fault == "no-tool":
        result.choices[0].finish_reason = "tool_calls"
    elif fault == "unexpected-tool":
        result = output(litellm, reason="tool_calls", calls=wire_calls(name="shell"))
    elif fault == "duplicate-id":
        result = output(litellm, reason="tool_calls", calls=wire_calls() * 2)
    elif fault == "wrong-finish":
        result = output(litellm, reason="stop", calls=wire_calls())
    responses.append(result)
    with pytest.raises(ValueError):
        await GitHubCopilotProvider().complete(
            model_context(tools=(TOOL,)), session_id="session", call_id="current"
        )


@spec(
    given="a model refusal response",
    when="completing",
    then="outcome is failed with reason",
)
async def test_refusal_is_an_explicit_failure(litellm, completion):
    _, responses = completion
    responses.append(output(litellm, content=cast(Any, None), refusal="Cannot comply"))
    result = await GitHubCopilotProvider().complete(
        model_context(), session_id="session", call_id="current"
    )
    assert result.outcome == "failed" and result.error == "Cannot comply"


@spec(
    given="unsupported model settings",
    when="completing",
    then="ValueError raises before calls",
)
@pytest.mark.parametrize(
    "settings",
    [
        ModelSettings(),
        ModelSettings(name="openai/gpt-4.1"),
        ModelSettings(name="github-copilot/openai/"),
        ModelSettings(name=MODEL, context_window_tokens=4096),
    ],
)
async def test_unsupported_configuration_fails_before_network(completion, settings):
    calls, _ = completion
    with pytest.raises(ValueError):
        await GitHubCopilotProvider().complete(
            model_context(settings=settings), session_id="session", call_id="current"
        )
    assert calls == []


@spec(
    given="invalid timeout values",
    when="constructing provider",
    then="ValueError is raised",
)
@pytest.mark.parametrize("timeout", [0, -1, True, float("inf"), float("nan")])
def test_invalid_timeout_is_rejected(timeout):
    with pytest.raises(ValueError):
        GitHubCopilotProvider(timeout=timeout)


@spec(
    given="LiteLLM errors",
    when="completing",
    then="mapped errors raise once without retry",
)
@pytest.mark.parametrize(
    "error_type",
    [
        "AuthenticationError",
        "RateLimitError",
        "Timeout",
        "APIConnectionError",
        "InternalServerError",
        "ServiceUnavailableError",
    ],
)
async def test_litellm_errors_have_explicit_retryability_without_retry(
    litellm, completion, error_type
):
    calls, responses = completion
    error = getattr(litellm, error_type)(
        message="failure", model=MODEL, llm_provider="github_copilot"
    )
    responses.append(error)
    expected = (
        type(error)
        if error_type == "AuthenticationError"
        else TimeoutError
        if error_type == "Timeout"
        else ConnectionError
    )
    with pytest.raises(expected) as raised:
        await GitHubCopilotProvider().complete(
            model_context(), session_id="session", call_id="current"
        )
    if error_type == "AuthenticationError":
        assert raised.value is error
    else:
        assert raised.value.__cause__ is error
        assert "failure" not in str(raised.value)
    assert len(calls) == 1


@spec(
    given="a 429 Retry-After",
    when="completing again",
    then="cooldown applies without retry",
)
async def test_rate_limit_cooldown_is_shared_without_automatic_retry(litellm, completion):
    calls, responses = completion
    responses.extend(
        (
            litellm.RateLimitError(
                message="Rate limited",
                model=MODEL,
                llm_provider="github_copilot",
                response=httpx.Response(429, headers={"Retry-After": "2"}),
            ),
            output(litellm),
        )
    )
    start = asyncio.get_running_loop().time()
    with pytest.raises(ConnectionError, match="rate limited"):
        await GitHubCopilotProvider().complete(
            model_context(), session_id="session", call_id="current"
        )
    assert len(calls) == 1
    await GitHubCopilotProvider().complete(model_context(), session_id="session", call_id="current")
    assert asyncio.get_running_loop().time() - start >= 2.0
    assert len(calls) == 2


@spec(
    given="concurrent provider calls",
    when="completing",
    then="execution is serial and paced",
)
async def test_instances_share_copilot_rate_limit_and_serial_execution(litellm, monkeypatch):
    running = 0
    maximum = 0
    periods = []
    loop = asyncio.get_running_loop()

    async def complete(**kwargs):
        nonlocal running, maximum
        start = loop.time()
        running += 1
        maximum = max(maximum, running)
        await asyncio.sleep(0.01)
        running -= 1
        periods.append((start, loop.time()))
        return observed(kwargs, output(litellm))

    monkeypatch.setattr(litellm, "acompletion", complete)
    await asyncio.gather(
        *(
            GitHubCopilotProvider().complete(
                model_context(), session_id="session", call_id="current"
            )
            for _ in range(3)
        )
    )
    assert maximum == 1
    assert all(later[0] - earlier[1] >= 1.0 for earlier, later in pairwise(periods))


@spec(
    given="a queued call that times out",
    when="waiting",
    then="the active request stays running",
)
async def test_waiting_timeout_does_not_cancel_the_active_request(litellm, monkeypatch):
    entered, release = asyncio.Event(), asyncio.Event()

    async def complete(**kwargs):
        entered.set()
        await release.wait()
        return observed(kwargs, output(litellm))

    monkeypatch.setattr(litellm, "acompletion", complete)
    active = asyncio.create_task(
        GitHubCopilotProvider().complete(model_context(), session_id="session", call_id="current")
    )
    try:
        await asyncio.wait_for(entered.wait(), 2)
        with pytest.raises(TimeoutError):
            await GitHubCopilotProvider(timeout=0.01).complete(
                model_context(), session_id="session", call_id="current"
            )
        assert not active.done()
    finally:
        release.set()
        await active


@spec(
    given="a hung completion",
    when="timing out",
    then="transport cancels and the gate releases",
)
async def test_timeout_cancels_transport_and_releases_gate(litellm, monkeypatch):
    cancelled = asyncio.Event()

    async def complete(**kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(litellm, "acompletion", complete)
    with pytest.raises(TimeoutError):
        await GitHubCopilotProvider(timeout=0.01).complete(
            model_context(), session_id="session", call_id="current"
        )
    assert cancelled.is_set()

    async def recovered(**kwargs):
        return observed(kwargs, output(litellm))

    monkeypatch.setattr(litellm, "acompletion", recovered)
    assert (
        await GitHubCopilotProvider(timeout=2).complete(
            model_context(), session_id="session", call_id="current"
        )
    ).definitive


@spec(
    given="raw provider payloads",
    when="completing",
    then="metadata comes from raw responses",
)
@pytest.mark.parametrize(
    "original",
    [
        {"choices": [{"finish_reason": "stop"}]},
        {
            "choices": [{"finish_reason": "stop"}],
            "id": "actual",
            "model": "actual",
            "usage": {"prompt_tokens": 0, "completion_tokens": 9},
        },
        {
            "stop_reason": "end_turn",
            "id": "anthropic-id",
            "model": "actual",
            "usage": {
                "input_tokens": 10,
                "cache_read_input_tokens": 4,
                "cache_creation_input_tokens": 2,
                "output_tokens": 8,
            },
        },
    ],
)
async def test_metadata_comes_from_original_provider_response_not_sdk_defaults(
    litellm, monkeypatch, original
):

    async def complete(**kwargs):
        kwargs["logger_fn"](
            {"log_event_type": "post_api_call", "original_response": json.dumps(original)}
        )
        return output(litellm)

    monkeypatch.setattr(litellm, "acompletion", complete)
    result = await GitHubCopilotProvider().complete(
        model_context(), session_id="session", call_id="current"
    )
    assert result.metadata.response_id == original.get("id")
    assert result.metadata.model == original.get("model")
    if "usage" not in original:
        assert result.metadata.input_tokens is None and result.metadata.output_tokens is None
    elif "stop_reason" in original:
        assert result.metadata.input_tokens == 16 and result.metadata.output_tokens == 8
    else:
        assert result.metadata.input_tokens == 0 and result.metadata.output_tokens == 9


@spec(
    given="malformed raw response metadata",
    when="completing",
    then="ValueError is raised",
)
@pytest.mark.parametrize(
    "metadata",
    [
        {"id": 1},
        {"model": ""},
        {"usage": []},
        {"usage": {"prompt_tokens": True}},
        {"usage": {"completion_tokens": -1}},
        {"usage": {"completion_tokens": 1.5}},
    ],
)
async def test_malformed_provider_metadata_is_rejected_without_coercion(
    litellm, monkeypatch, metadata
):

    async def complete(**kwargs):
        original = {"choices": [{"finish_reason": "stop"}], **metadata}
        kwargs["logger_fn"]({"log_event_type": "post_api_call", "original_response": original})
        return output(litellm)

    monkeypatch.setattr(litellm, "acompletion", complete)
    with pytest.raises(ValueError):
        await GitHubCopilotProvider().complete(
            model_context(), session_id="session", call_id="current"
        )


@spec(
    given="context events from another session",
    when="completing",
    then="ValueError raises",
)
async def test_context_cannot_mix_session_owners(completion):
    calls, _ = completion
    with pytest.raises(ValueError):
        await GitHubCopilotProvider().complete(
            model_context(), session_id="another", call_id="current"
        )
    assert calls == []


@spec(
    given="no raw provider response logged",
    when="completing",
    then="ValueError is raised",
)
async def test_litellm_missing_original_response_is_rejected(litellm, monkeypatch):

    async def complete(**kwargs):
        return output(litellm)

    monkeypatch.setattr(litellm, "acompletion", complete)
    with pytest.raises(ValueError, match="original execution response"):
        await GitHubCopilotProvider().complete(
            model_context(), session_id="session", call_id="current"
        )


@spec(
    given="user input with text, file, and image content blocks",
    when="GitHubCopilotProvider completes",
    then="content blocks translate to OpenAI-compatible multimodal message parts",
)
async def test_user_content_blocks_translate_to_multimodal_messages(litellm, completion):
    calls, responses = completion
    responses.extend((output(litellm, content="Got it."), output(litellm, content="Image only.")))
    provider = GitHubCopilotProvider()

    first_context = model_context(
        events=(
            UserInputEvent(
                session_id="session",
                content="Inspect these",
                content_blocks=(
                    ContentBlock(type="text", text="Extra note"),
                    ContentBlock(
                        type="file",
                        name="a.txt",
                        media_type="text/plain",
                        text="line 1",
                    ),
                    ContentBlock(
                        type="file",
                        name="raw.bin",
                        media_type="application/octet-stream",
                        data="QUJD",
                    ),
                    ContentBlock(
                        type="image",
                        name="b.png",
                        media_type="image/png",
                        data="AAAA",
                    ),
                ),
            ),
        )
    )
    first = await provider.complete(first_context, session_id="session", call_id="m1")
    assert first.content == "Got it."
    user_msg = calls[0]["messages"][-1]
    assert user_msg["role"] == "user"
    assert isinstance(user_msg["content"], list)
    assert user_msg["content"][0] == {"type": "text", "text": "Inspect these"}
    assert user_msg["content"][1] == {"type": "text", "text": "Extra note"}
    assert "a.txt" in user_msg["content"][2]["text"]
    assert "line 1" in user_msg["content"][2]["text"]
    assert "raw.bin" in user_msg["content"][3]["text"]
    assert "base64" in user_msg["content"][3]["text"]
    assert user_msg["content"][4] == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,AAAA"},
    }

    image_only_context = model_context(
        events=(
            UserInputEvent(
                session_id="session",
                content="",
                content_blocks=(
                    ContentBlock(
                        type="image",
                        name="only.png",
                        media_type="image/png",
                        data="BBBB",
                    ),
                ),
            ),
        )
    )
    second = await provider.complete(image_only_context, session_id="session", call_id="m2")
    assert second.content == "Image only."
    assert calls[1]["messages"][-1] == {
        "role": "user",
        "content": [
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,BBBB"},
            }
        ],
    }


async def _async_chunks(chunks):
    for chunk in chunks:
        yield chunk


async def _run_copilot_session(
    tmp_path,
    session_id: str,
    *,
    subscribe: bool = True,
    tools: tuple[BoundTool[Any], ...] = (),
) -> tuple[list[EphemeralUpdate], Exception | None, tuple[Event, ...]]:
    ext = Extension(
        id=f"test.copilot-stream-{session_id}",
        version="1",
        providers=(
            BoundProvider(
                provider_id="github-copilot",
                provider_type="github-copilot",
                provider=GitHubCopilotProvider(),
            ),
        ),
        tools=tools,
    )
    store = create_store(location=tmp_path / session_id, now=lambda: datetime.now(UTC))
    await store.initialize()
    runtime = create_runtime(store=store, tool_executions=store, extensions=(ext,))
    deltas: list[EphemeralUpdate] = []
    unsub = runtime.subscribe_ephemeral(session_id, deltas.append) if subscribe else None
    error: Exception | None = None
    try:
        await runtime.create_session(
            session_id=session_id,
            config=SessionChoices(model=ModelSettings(name=MODEL), max_operations_per_run=4),
        )
        await runtime.submit_message(session_id=session_id, content="hi")
        try:
            await runtime.run(session_id=session_id)
        except Exception as exc:
            error = exc
    finally:
        if unsub is not None:
            unsub()
    return deltas, error, (await runtime.restore(session_id=session_id)).history


@spec(
    given="an ephemeral subscriber on Runtime",
    when="GitHubCopilotProvider completes a turn",
    then=(
        "it requests stream=True, emits model_delta updates, and assembles metadata; "
        "without subscribers it uses stream=False"
    ),
)
async def test_streaming_emits_ephemeral_deltas_and_assembles_result_when_subscribed(
    litellm, monkeypatch, tmp_path
):
    seen_kwargs: list[dict[str, Any]] = []

    async def complete(**kwargs):
        seen_kwargs.append(deepcopy(kwargs))
        if kwargs.get("stream") is True:
            return _async_chunks(
                [
                    {
                        "id": "chatcmpl-stream-1",
                        "model": "gpt-4.1",
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}}],
                    },
                    {
                        "id": "chatcmpl-stream-1",
                        "model": "gpt-4.1",
                        "choices": [{"index": 0, "delta": {"content": "lo!"}}],
                    },
                    {
                        "id": "chatcmpl-stream-1",
                        "model": "gpt-4.1",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    },
                ]
            )
        return observed(kwargs, output(litellm, content="Non-stream"))

    monkeypatch.setattr(litellm, "acompletion", complete)

    deltas, error, history = await _run_copilot_session(tmp_path, "s-stream", subscribe=True)
    assert error is None
    assert seen_kwargs[0]["stream"] is True
    assert [u.text for u in deltas if u.kind == "model_delta"] == ["Hel", "lo!"]
    streamed = next(e for e in reversed(history) if isinstance(e, ModelResultEvent))
    assert streamed.content == "Hello!"
    assert streamed.metadata.response_id == "chatcmpl-stream-1"
    assert streamed.metadata.model == "gpt-4.1"
    assert streamed.metadata.input_tokens == 10
    assert streamed.metadata.output_tokens == 5

    no_deltas, plain_error, plain_history = await _run_copilot_session(
        tmp_path, "s-plain", subscribe=False
    )
    assert plain_error is None
    assert seen_kwargs[1]["stream"] is False
    assert no_deltas == []
    non_streamed = next(e for e in reversed(plain_history) if isinstance(e, ModelResultEvent))
    assert non_streamed.content == "Non-stream"


@spec(
    given="a streaming Copilot response with fragmented tool calls, refusal, or truncation",
    when="GitHubCopilotProvider completes with an ephemeral subscriber",
    then="tool call fragments assemble into proposals and refusals or truncated stops fail",
)
async def test_streaming_assembles_tool_calls_and_rejects_refusal_or_incomplete(
    litellm, monkeypatch, tmp_path
):
    @dataclass(frozen=True)
    class AddArgs:
        value: int

    streams = [
        [
            {
                "id": "chatcmpl-tc",
                "model": "gpt-4.1",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "tc1",
                                    "type": "function",
                                    "function": {"name": "add", "arguments": '{"val'},
                                }
                            ],
                        },
                    }
                ],
            },
            {
                "id": "chatcmpl-tc",
                "model": "gpt-4.1",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [{"index": 0, "function": {"arguments": 'ue": 2}'}}]
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            },
        ],
        [
            {
                "id": "chatcmpl-done",
                "model": "gpt-4.1",
                "choices": [
                    {"index": 0, "delta": {"content": "sum is 3"}, "finish_reason": "stop"}
                ],
            }
        ],
        [
            {
                "id": "chatcmpl-refusal",
                "model": "gpt-4.1",
                "choices": [
                    {"index": 0, "delta": {"refusal": "Cannot comply"}, "finish_reason": "stop"}
                ],
            }
        ],
        [
            {
                "id": "chatcmpl-len",
                "model": "gpt-4.1",
                "choices": [
                    {"index": 0, "delta": {"content": "partial"}, "finish_reason": "length"}
                ],
            }
        ],
    ]

    async def complete(**kwargs):
        assert kwargs.get("stream") is True
        return _async_chunks(streams.pop(0))

    monkeypatch.setattr(litellm, "acompletion", complete)

    async def add_handler(arguments: AddArgs, context: ToolContext) -> Json:
        return {"sum": arguments.value + 1}

    _, tc_error, tc_history = await _run_copilot_session(
        tmp_path,
        "s-tc",
        tools=(BoundTool(definition=TOOL, arguments_type=AddArgs, handler=add_handler),),
    )
    assert tc_error is None
    tc_results = [e for e in tc_history if isinstance(e, ModelResultEvent)]
    assert tc_results[0].tool_calls == (
        ModelToolCall(tool_call_id="tc1", name="add", arguments={"value": 2}),
    )
    assert tc_results[1].content == "sum is 3"

    _, refusal_error, refusal_history = await _run_copilot_session(tmp_path, "s-refusal")
    assert refusal_error is None
    refusal_results = [e for e in refusal_history if isinstance(e, ModelResultEvent)]
    assert len(refusal_results) == 1
    assert refusal_results[0].outcome == "failed"
    assert refusal_results[0].error == "Cannot comply"

    _, len_error, len_history = await _run_copilot_session(tmp_path, "s-len")
    assert len_error is not None and "not definitive" in str(len_error)
    assert any(isinstance(e, CallAttemptFailedEvent) for e in len_history)
    assert not any(
        isinstance(e, ModelResultEvent) and e.outcome == "succeeded" for e in len_history
    )
