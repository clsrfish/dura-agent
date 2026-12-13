"""GitHub Copilot SDK wire adaptation and streaming response handling."""

import asyncio
import json
from itertools import pairwise

import httpx
import pytest

from duraagent.harness.domain import (
    ModelResponseMetadata,
    ModelSettings,
)
from duraagent.harness.extensions.github_copilot import (
    GitHubCopilotProvider,
)
from tests._support.copilot import TOOL, model_context, model_entry, output, wire_calls
from tests._support.copilot import authenticated as authenticated
from tests._support.copilot import litellm as litellm
from tests._support.spec import spec


@spec(
    given="two providers calling models and complete",
    when="concurrent",
    then="rate limit holds",
)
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
            assert request.headers["Idempotency-Key"].strip()
        return httpx.Response(200, json=data, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    catalog, response = await asyncio.gather(
        GitHubCopilotProvider(instance_id="personal").models(),
        GitHubCopilotProvider(instance_id="work").complete(
            model_context(settings=ModelSettings(name="work/openai/gpt-4.1")),
            session_id="session",
            call_id="current",
        ),
    )
    assert catalog[0].name == "personal/openai/gpt-4.1"
    assert response.definitive
    assert maximum == 1 and len(periods) == 3
    assert all(later[0] - earlier[1] >= 1.0 for earlier, later in pairwise(periods))


@spec(
    given="mock Copilot responses",
    when="completing via LiteLLM",
    then="headers and flags match",
)
@pytest.mark.parametrize("reason", ["tool_calls", "length", "unknown", "error", None])
async def test_real_litellm_serialization_over_mock_http(litellm, monkeypatch, reason):
    requests = []

    async def send(client, request, **kwargs):
        assert request.url.host == "api.githubcopilot.com"
        assert request.headers["Idempotency-Key"].strip()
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
                model_context(tools=(TOOL,)), session_id="session", call_id="current"
            )
    else:
        result = await GitHubCopilotProvider().complete(
            model_context(tools=(TOOL,)), session_id="session", call_id="current"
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


@spec(
    given="Anthropic max_tokens tool_use",
    when="completing",
    then="length and args are preserved",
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
        model_context(
            settings=ModelSettings(name="github-copilot/anthropic/claude-sonnet-4"), tools=(TOOL,)
        ),
        session_id="session",
        call_id="current",
    )
    assert result.stop_reason == "length" and not result.definitive
    assert result.tool_calls[0].arguments == {"value": 2}


@spec(
    given="a 429 HTTP response",
    when="completing via LiteLLM",
    then="it fails after one request",
)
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
            model_context(), session_id="session", call_id="current"
        )
    assert isinstance(raised.value.__cause__, litellm.RateLimitError)
    assert len(requests) == 1
