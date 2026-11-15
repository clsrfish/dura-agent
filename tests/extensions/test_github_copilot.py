import asyncio
import json
import logging
import runpy
from argparse import Namespace
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

import httpx
import pytest

from duraagent.harness.codec import decode_event, encode_event
from duraagent.harness.domain import (
    CallOrigin,
    CallStartedEvent,
    ModelResponseMetadata,
    ModelResultEvent,
    ModelSettings,
    ModelToolCall,
    SessionChoices,
    ToolCallRequestEvent,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.extensions.api import (
    BoundTool,
    CallContributions,
    Extension,
    ExtensionRegistry,
    ToolDefinition,
)
from duraagent.harness.extensions.github_copilot import _extension as extension_module
from duraagent.harness.extensions.github_copilot import auth, github_copilot, register
from duraagent.harness.extensions.github_copilot._provider import (
    GitHubCopilotProvider,
    _wire_id,
)
from duraagent.harness.runtime import ModelDescriptor, ModelInput, create_runtime
from duraagent.services.infrastructure.storage.sqlite import SqliteStore

MODEL = "github-copilot/openai/gpt-4.1"
TOOL = ToolDefinition(
    name="add",
    description="Add one to an integer.",
    input_schema={
        "type": "object",
        "properties": {"value": {"type": "integer"}},
        "required": ["value"],
        "additionalProperties": False,
    },
)


@pytest.mark.parametrize(
    "config",
    [
        {"instances": []},
        {"instances": None},
        {"instances": [{"provider_id": ""}]},
        {"instances": [{"provider_id": "work"}, {"provider_id": "work"}]},
        {"instances": [{"provider_id": "work", "timeout": True}]},
        {"instances": [{"provider_id": "work", "timeout": 0}]},
        {"instances": [{"provider_id": "work", "timeout": -1.0}]},
        {"instances": [{"provider_id": "work", "timeout": "30"}]},
        {"instances": [{"provider_id": "work", "timeout": float("inf")}]},
        {"instances": [{"provider_id": "work", "credential": "not-a-real-token"}]},
        {"credentials": "not-a-real-token"},
    ],
)
def test_invalid_provider_configuration_is_rejected_before_any_adapter_construction(
    config, monkeypatch
):
    def forbidden(**kwargs):
        pytest.fail("Invalid configuration reached an adapter constructor")

    monkeypatch.setattr(extension_module, "GitHubCopilotProvider", forbidden)
    registry = ExtensionRegistry()
    declaration = register(registry)
    with pytest.raises(ValueError) as caught:
        registry.resolve_all((replace(declaration, config=config),))
    assert "not-a-real-token" not in str(caught.value)


def test_typed_multiple_instance_configuration_constructs_only_stateless_adapters(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Factory allocated a network client")

    monkeypatch.setattr(httpx, "Client", forbidden)
    monkeypatch.setattr(httpx, "AsyncClient", forbidden)
    registry = ExtensionRegistry()
    declaration = register(registry)
    extension = registry.resolve(
        replace(
            declaration,
            config={
                "instances": [
                    {"provider_id": "work", "timeout": 10},
                    {"provider_id": "personal", "timeout": 45.0},
                ]
            },
        )
    )
    assert extension.config == {
        "instances": [
            {"provider_id": "work", "timeout": 10},
            {"provider_id": "personal", "timeout": 45.0},
        ]
    }
    assert [item.provider_id for item in extension.providers] == ["work", "personal"]
    assert [item.provider.timeout for item in extension.providers] == [10.0, 45.0]


def model_entry(model="gpt-4.1", vendor="OpenAI", **fields):
    return {
        "id": model,
        "vendor": vendor,
        "capabilities": {"type": "chat"},
        "supported_endpoints": ["/chat/completions"],
        **fields,
    }


@pytest.fixture
def authenticated(monkeypatch, tmp_path):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path / "credentials"))

    def no_network(*args, **kwargs):
        raise AssertionError("Offline provider acceptance must not access the network")

    monkeypatch.setattr(httpx.Client, "send", no_network)
    monkeypatch.setattr(httpx.AsyncClient, "send", no_network)
    import litellm
    from litellm.llms.github_copilot.authenticator import Authenticator

    monkeypatch.setattr(Authenticator, "get_api_key", lambda self: "offline-test-token")
    monkeypatch.setattr(Authenticator, "get_api_base", lambda self: "https://api.githubcopilot.com")

    return litellm


@pytest.fixture
def litellm(authenticated, monkeypatch):
    async def models(self):
        return tuple(
            ModelDescriptor(
                provider_id=self.instance_id,
                provider_type="github-copilot",
                vendor=vendor,
                model_id=model,
            )
            for vendor, model in (("openai", "gpt-4.1"), ("anthropic", "claude-sonnet-4"))
        )

    monkeypatch.setattr(GitHubCopilotProvider, "models", models)
    return authenticated


def wire_calls(*, arguments='{"value":2}', name="add", identity="proposal"):
    return [
        {
            "id": identity,
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }
    ]


def output(litellm, *, content="done", reason="stop", calls=None, refusal=None):
    response = litellm.ModelResponse(
        model="gpt-4.1",
        choices=[
            {
                "index": 0,
                "finish_reason": reason,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": calls,
                    "refusal": refusal,
                },
            }
        ],
    )
    response.choices[0].finish_reason = reason
    return response


def observed(kwargs, response):
    kwargs["logger_fn"](
        {
            "log_event_type": "post_api_call",
            "original_response": response.model_dump(),
        }
    )
    return response


@pytest.fixture
def completion(litellm, monkeypatch):
    calls = []
    responses = []

    async def complete(**kwargs):
        calls.append(deepcopy(kwargs))
        assert responses, "Unexpected model invocation"
        result = responses.pop(0)
        if isinstance(result, BaseException):
            raise result
        return observed(kwargs, result)

    monkeypatch.setattr(litellm, "acompletion", complete)
    return calls, responses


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


@pytest.mark.parametrize("body", ['{"data":[],"data":[]}', '{"data": NaN}', "not json", "{}"])
async def test_catalog_rejects_invalid_json_without_fallback(catalog_http, body):
    _, responses = catalog_http
    responses.append(httpx.Response(200, text=body))
    with pytest.raises(ValueError):
        await GitHubCopilotProvider().models()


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
            model_input(settings=ModelSettings(name=identity)),
            session_id="session",
            call_id="call",
        )
    assert len(requests) == (0 if identity.startswith("personal/") else 1)


async def test_discovery_and_real_completion_share_rate_limit_across_instances(
    authenticated, monkeypatch
):
    periods = []
    active = maximum = 0
    loop = asyncio.get_running_loop()

    async def send(client, request, **kwargs):
        nonlocal active, maximum
        start = loop.time()
        active += 1
        maximum = max(maximum, active)
        await asyncio.sleep(0.01)
        active -= 1
        periods.append((start, loop.time(), request.url.path))
        data = (
            {"data": [model_entry()]}
            if request.url.path == "/models"
            else output(authenticated).model_dump()
        )
        if request.url.path != "/models":
            assert request.url.path == "/chat/completions"
            assert json.loads(request.content)["model"] == "gpt-4.1"
            assert request.headers["Idempotency-Key"] == _wire_id("session", "current")
        return httpx.Response(200, json=data, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    catalog, response = await asyncio.gather(
        GitHubCopilotProvider(instance_id="personal").models(),
        GitHubCopilotProvider(instance_id="work").complete(
            model_input(settings=ModelSettings(name="work/openai/gpt-4.1")),
            session_id="session",
            call_id="current",
        ),
    )
    assert catalog[0].name == "personal/openai/gpt-4.1"
    assert response.definitive
    assert maximum == 1 and len(periods) == 3
    assert all(later[0] - earlier[1] >= 1.0 for earlier, later in pairwise(periods))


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


@pytest.mark.parametrize("instance_id", ["", " ", None])
def test_provider_instance_identity_must_be_nonblank(instance_id):
    with pytest.raises(ValueError):
        GitHubCopilotProvider(instance_id=instance_id)


def model_input(*, events=None, tools=(), settings=None, prompt=None, system="System instructions"):
    return ModelInput(
        events=(UserInputEvent(session_id="session", content="Hello"),)
        if events is None
        else events,
        model=settings or ModelSettings(name=MODEL),
        tools=tools,
        prompt=prompt,
        system_prompt=system,
    )


async def test_plain_completion_preserves_input_and_has_no_hidden_execution(litellm, completion):
    calls, responses = completion
    responses.append(output(litellm))
    request = model_input(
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


async def test_child_prompt_is_sent_without_root_conversation(litellm, completion):
    calls, responses = completion
    responses.append(output(litellm))
    await GitHubCopilotProvider().complete(
        model_input(events=(), prompt="Only this task", system=""),
        session_id="session",
        call_id="current",
    )
    assert calls[0]["messages"] == [{"role": "user", "content": "Only this task"}]
    assert calls[0]["tools"] is None


async def test_idempotency_uses_session_scoped_call_identity(litellm, completion):
    calls, responses = completion
    responses.extend(output(litellm) for _ in range(3))
    original = model_input(events=(), prompt="Work")
    for session_id in ("session", "session", "other"):
        await GitHubCopilotProvider().complete(
            deepcopy(original), session_id=session_id, call_id="current"
        )
    keys = [call["extra_headers"]["Idempotency-Key"] for call in calls]
    assert keys[0] == keys[1] and keys[0] != keys[2]


@pytest.mark.parametrize("fault", ["session_id", "call_id"])
async def test_provider_requires_nonblank_execution_identity(completion, fault):
    calls, _ = completion
    identities = {"session_id": "session", "call_id": "current"}
    identities[fault] = ""
    with pytest.raises(ValueError, match="nonblank"):
        await GitHubCopilotProvider().complete(model_input(), **identities)
    assert calls == []


async def test_history_pairs_response_scoped_ids_and_preserves_failures(litellm, completion):
    calls, responses = completion
    responses.append(output(litellm))
    events = [UserInputEvent(session_id="session", content="Calculate")]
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
        model_input(events=tuple(events)), session_id="session", call_id="current"
    )
    messages = calls[0]["messages"]
    first, second = messages[2]["tool_calls"][0]["id"], messages[4]["tool_calls"][0]["id"]
    assert first != second and len(first) <= 64
    assert messages[3]["tool_call_id"] == first and messages[5]["tool_call_id"] == second
    assert json.loads(messages[3]["content"]) == {"outcome": "failed", "result": "Rejected"}
    assert json.loads(messages[6]["content"]) == {"outcome": "failed", "error": "Previous failure"}


async def test_tool_calls_are_proposals_not_effects(litellm, completion):
    _, responses = completion
    responses.append(output(litellm, content=None, reason="tool_calls", calls=wire_calls()))
    result = await GitHubCopilotProvider().complete(
        model_input(tools=(TOOL,)), session_id="session", call_id="current"
    )
    assert result.definitive and result.content == ""
    assert result.tool_calls == (
        ModelToolCall(tool_call_id="proposal", name="add", arguments={"value": 2}),
    )


@pytest.mark.parametrize("reason", ["length", "content_filter", "unknown"])
async def test_incomplete_response_never_becomes_a_definitive_result(litellm, completion, reason):
    _, responses = completion
    responses.append(output(litellm, content="Partial", reason=reason))
    result = await GitHubCopilotProvider().complete(
        model_input(), session_id="session", call_id="current"
    )
    assert result.content == "Partial" and result.stop_reason == reason
    assert not result.definitive
    with pytest.raises(ValueError):
        result.final_result()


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
            model_input(tools=(TOOL,)), session_id="session", call_id="current"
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
            model_input(tools=(TOOL,)), session_id="session", call_id="current"
        )


async def test_refusal_is_an_explicit_failure(litellm, completion):
    _, responses = completion
    responses.append(output(litellm, content=None, refusal="Cannot comply"))
    result = await GitHubCopilotProvider().complete(
        model_input(), session_id="session", call_id="current"
    )
    assert result.outcome == "failed" and result.error == "Cannot comply"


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
            model_input(settings=settings), session_id="session", call_id="current"
        )
    assert calls == []


@pytest.mark.parametrize("timeout", [0, -1, True, float("inf"), float("nan")])
def test_invalid_timeout_is_rejected(timeout):
    with pytest.raises(ValueError):
        GitHubCopilotProvider(timeout=timeout)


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
            model_input(), session_id="session", call_id="current"
        )
    if error_type == "AuthenticationError":
        assert raised.value is error
    else:
        assert raised.value.__cause__ is error
        assert "failure" not in str(raised.value)
    assert len(calls) == 1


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
            model_input(), session_id="session", call_id="current"
        )
    assert len(calls) == 1
    await GitHubCopilotProvider().complete(model_input(), session_id="session", call_id="current")
    assert asyncio.get_running_loop().time() - start >= 2.0
    assert len(calls) == 2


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
            GitHubCopilotProvider().complete(model_input(), session_id="session", call_id="current")
            for _ in range(3)
        )
    )
    assert maximum == 1
    assert all(later[0] - earlier[1] >= 1.0 for earlier, later in pairwise(periods))


async def test_waiting_timeout_does_not_cancel_the_active_request(litellm, monkeypatch):
    entered, release = asyncio.Event(), asyncio.Event()

    async def complete(**kwargs):
        entered.set()
        await release.wait()
        return observed(kwargs, output(litellm))

    monkeypatch.setattr(litellm, "acompletion", complete)
    active = asyncio.create_task(
        GitHubCopilotProvider().complete(model_input(), session_id="session", call_id="current")
    )
    try:
        await asyncio.wait_for(entered.wait(), 2)
        with pytest.raises(TimeoutError):
            await GitHubCopilotProvider(timeout=0.01).complete(
                model_input(), session_id="session", call_id="current"
            )
        assert not active.done()
    finally:
        release.set()
        await active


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
            model_input(), session_id="session", call_id="current"
        )
    assert cancelled.is_set()

    async def recovered(**kwargs):
        return observed(kwargs, output(litellm))

    monkeypatch.setattr(litellm, "acompletion", recovered)
    assert (
        await GitHubCopilotProvider(timeout=2).complete(
            model_input(), session_id="session", call_id="current"
        )
    ).definitive


@pytest.mark.parametrize("reason", ["tool_calls", "length", "unknown", "error", None])
async def test_real_litellm_serialization_over_mock_http(litellm, monkeypatch, reason):
    requests = []

    async def send(client, request, **kwargs):
        assert request.url.host == "api.githubcopilot.com"
        assert request.headers["Idempotency-Key"] == _wire_id("session", "current")
        assert request.headers["Authorization"] == "Bearer offline-test-token"
        for header in (
            "copilot-integration-id",
            "editor-version",
            "editor-plugin-version",
            "openai-intent",
            "x-github-api-version",
        ):
            assert request.headers[header]
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "offline-response",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4.1",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": reason,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": wire_calls(),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    if reason is None:
        with pytest.raises(ValueError, match="finish reason"):
            await GitHubCopilotProvider().complete(
                model_input(tools=(TOOL,)), session_id="session", call_id="current"
            )
    else:
        result = await GitHubCopilotProvider().complete(
            model_input(tools=(TOOL,)), session_id="session", call_id="current"
        )
        assert result.tool_calls[0].arguments == {"value": 2}
        assert result.stop_reason == reason
        assert result.definitive == (reason == "tool_calls")
        assert result.metadata == ModelResponseMetadata(
            response_id="offline-response", model="gpt-4.1", input_tokens=1, output_tokens=1
        )
    assert len(requests) == 1
    assert requests[0]["messages"][0]["role"] == "system"
    assert requests[0]["tools"][0]["function"]["name"] == "add"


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
        model_input(), session_id="session", call_id="current"
    )
    assert result.metadata.response_id == original.get("id")
    assert result.metadata.model == original.get("model")
    if "usage" not in original:
        assert result.metadata.input_tokens is None and result.metadata.output_tokens is None
    elif "stop_reason" in original:
        assert result.metadata.input_tokens == 16 and result.metadata.output_tokens == 8
    else:
        assert result.metadata.input_tokens == 0 and result.metadata.output_tokens == 9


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
            model_input(), session_id="session", call_id="current"
        )


@dataclass(frozen=True)
class Arguments:
    value: int


@pytest.mark.parametrize("incomplete", [False, True])
async def test_runtime_keeps_tool_execution_and_recovery_ownership(
    litellm, completion, tmp_path, incomplete
):
    calls, responses = completion
    effects = []

    async def add(arguments, *, session_id, call_id):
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
        assert restored.history[-1].outcome == "failed"
        assert not any(
            isinstance(event, CallStartedEvent) and event.result_spec is not None
            for event in restored.history
        )
    else:
        assert restored.active_call is None and effects == [2]
        assert len(calls) == 2 and restored.history[-1].content == "3"
        assert json.loads(calls[1]["messages"][-1]["content"]) == {
            "outcome": "succeeded",
            "result": 3,
        }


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
        message = {"role": "assistant", "content": "unaccepted-partial-content"}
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

    async def add(arguments, **kwargs):
        effects.append(arguments.value)
        return arguments.value + 1

    def observe(context):
        return outcomes.append

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    store = SqliteStore(location=tmp_path / "store", now=lambda: datetime.now(UTC))
    extensions = (
        github_copilot(),
        Extension(
            id="arithmetic",
            version="1",
            tools=(BoundTool(definition=TOOL, arguments_type=Arguments, handler=add),),
        ),
        Extension(id="observe", version="1", model_call=CallContributions(invocation=(observe,))),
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
    assert final.metadata == outcomes[0].report.metadata == metadata
    assert final.stop_reason == outcomes[0].report.stop_reason == reason
    assert decode_event(encode_event(final)) == final
    assert not any(isinstance(event, ToolCallRequestEvent) for event in session.history)
    if reason != "stop":
        assert final.outcome == outcomes[0].report.outcome == "failed"
        assert final.content is outcomes[0].report.content is None
        assert final.tool_calls == outcomes[0].report.tool_calls == ()
        assert outcomes[0].error_type is not None and not outcomes[0].cancelled
        assert "unaccepted-partial-content" not in encode_event(final) + repr(outcomes)
    else:
        assert final.outcome == "succeeded" and outcomes[0].error_type is None
    await rebuilt.run(session_id="s")
    assert len(requests) == len(outcomes) == 1


async def test_context_cannot_mix_session_owners(completion):
    calls, _ = completion
    with pytest.raises(ValueError):
        await GitHubCopilotProvider().complete(
            model_input(), session_id="another", call_id="current"
        )
    assert calls == []


async def test_litellm_missing_original_response_is_rejected(litellm, monkeypatch):
    async def complete(**kwargs):
        return output(litellm)

    monkeypatch.setattr(litellm, "acompletion", complete)
    with pytest.raises(ValueError, match="original execution response"):
        await GitHubCopilotProvider().complete(
            model_input(), session_id="session", call_id="current"
        )


async def test_real_litellm_preserves_truncated_anthropic_tool_output(litellm, monkeypatch):
    async def send(client, request, **kwargs):
        assert request.url.host == "api.githubcopilot.com"
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "native",
                "model": "claude-sonnet-4",
                "type": "message",
                "role": "assistant",
                "stop_reason": "max_tokens",
                "content": [
                    {"type": "tool_use", "id": "proposal", "name": "add", "input": {"value": 2}}
                ],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    result = await GitHubCopilotProvider().complete(
        model_input(
            settings=ModelSettings(name="github-copilot/anthropic/claude-sonnet-4"), tools=(TOOL,)
        ),
        session_id="session",
        call_id="current",
    )
    assert result.stop_reason == "length" and not result.definitive
    assert result.tool_calls[0].arguments == {"value": 2}


async def test_real_litellm_does_not_retry_rate_limited_completions(litellm, monkeypatch):
    requests = []

    async def send(client, request, **kwargs):
        assert request.url.host == "api.githubcopilot.com"
        requests.append(request)
        return httpx.Response(
            429, request=request, json={"error": {"message": "Rate limited", "type": "rate_limit"}}
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    with pytest.raises(ConnectionError, match="rate limited") as raised:
        await GitHubCopilotProvider().complete(
            model_input(), session_id="session", call_id="current"
        )
    assert isinstance(raised.value.__cause__, litellm.RateLimitError)
    assert len(requests) == 1


async def test_example_uses_real_runtime_and_resumes_without_new_model_work(
    litellm, completion, tmp_path, capsys
):
    calls, responses = completion
    responses.extend(
        (
            output(
                litellm, reason="tool_calls", calls=wire_calls(arguments='{"left":2,"right":3}')
            ),
            output(litellm, content="5"),
        )
    )
    example = runpy.run_path(
        str(Path(__file__).resolve().parents[2] / "examples" / "github_copilot.py")
    )
    args = Namespace(
        model="work/openai/gpt-4.1",
        provider_id="work",
        store=tmp_path / "example",
        session="example",
        message="Add 2 and 3",
        input_id="input",
    )
    await example["run"](args)
    assert capsys.readouterr().out.strip() == "5"
    args.message = None
    await example["run"](args)
    assert capsys.readouterr().out.strip() == "5"
    assert len(calls) == 2
    assert json.loads(calls[1]["messages"][-1]["content"])["result"] == 5


async def test_host_provider_identity_does_not_depend_on_runtime_names(litellm, tmp_path):
    from duraagent.services.bootstrap import create_runtimes

    locations = {name: tmp_path / name for name in ("left", "right")}
    for _ in range(2):
        registry = ExtensionRegistry()
        declaration = register(registry)
        runtimes = await create_runtimes(
            locations,
            extension_registry=registry,
            extension_specs=(
                replace(declaration, config={"instances": [{"provider_id": "team"}]}),
            ),
        )
        for runtime in runtimes.values():
            models = await runtime.models()
            assert [model.name for model in models] == [
                "team/openai/gpt-4.1",
                "team/anthropic/claude-sonnet-4",
            ]
            await runtime.close()


def test_login_is_separate_and_does_not_print_the_credential(
    litellm, monkeypatch, capsys, caplog, tmp_path
):
    from litellm.llms.github_copilot.authenticator import Authenticator

    def login(self):
        Path(self.access_token_file).write_text("offline-login-token")
        return "offline-login-token"

    monkeypatch.setattr(Authenticator, "get_access_token", login)
    assert auth.main(["login"]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == {"authentication": "cached", "model_access_verified": False}
    assert "offline-login-token" not in output.out
    assert output.err == "" and caplog.records == []


@pytest.mark.parametrize(
    "failure",
    [
        ValueError("Invalid authentication response"),
        LookupError("Missing authentication data"),
        OSError("Credentials unavailable"),
        TimeoutError(),
    ],
)
def test_login_failures_are_logged_without_success_output(failure, monkeypatch, capsys, caplog):
    def login():
        raise failure

    monkeypatch.setattr(auth, "login", login)
    assert auth.main(["login"]) == 1
    assert caplog.record_tuples == [
        (auth.__name__, logging.ERROR, f"error: {str(failure) or type(failure).__name__}")
    ]
    assert capsys.readouterr() == ("", "")
