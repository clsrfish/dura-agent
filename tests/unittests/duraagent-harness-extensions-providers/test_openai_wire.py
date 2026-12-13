"""Unit tests for OpenAI and OpenAI-compatible provider adapters."""

from __future__ import annotations

import json

import httpx
import pytest

from duraagent.harness.domain import (
    CallOrigin,
    ExternalInputEvent,
    ModelResultEvent,
    ModelSettings,
    ModelToolCall,
    ToolCallRequestEvent,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.extensions.api import ToolDefinition
from duraagent.harness.extensions.providers import (
    OpenAICompatibleConfig,
    OpenAIConfig,
    OpenAIProvider,
    ProviderHTTPError,
)
from duraagent.harness.runtime import ModelContext
from tests._support.spec import spec


@spec(
    given="static or dynamic config",
    when="listing models",
    then="OpenAI resolves both",
)
async def test_openai_models_discovery_static_and_dynamic():
    static_provider = OpenAIProvider(
        OpenAIConfig(provider_id="my-openai", api_key="sk-test", models=["gpt-4o", "gpt-4.1"]),
    )
    models = await static_provider.models()
    assert [m.name for m in models] == [
        "my-openai/openai/gpt-4o",
        "my-openai/openai/gpt-4.1",
    ]
    assert all(m.provider_type == "openai" for m in models)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert str(request.url) == "https://api.openai.com/v1/models"
        assert request.headers["authorization"] == "Bearer sk-dynamic"
        return httpx.Response(200, json={"data": [{"id": "gpt-4o-mini"}]})

    dynamic_provider = OpenAIProvider(
        OpenAIConfig(api_key="sk-dynamic"),
        transport=httpx.MockTransport(handler),
    )
    discovered = await dynamic_provider.models()
    assert [m.name for m in discovered] == ["openai/openai/gpt-4o-mini"]


@spec(
    given="tools and interleaved input",
    when="OpenAI completes",
    then="order and usage match",
)
async def test_openai_complete_handles_tools_interleaved_inputs_and_metadata():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "https://api.openai.com/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer sk-test"
        assert request.headers["idempotency-key"].startswith("call_")
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-123",
                "model": "gpt-4o-2025-05-01",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "tc-1",
                                    "type": "function",
                                    "function": {
                                        "name": "lookup",
                                        "arguments": '{"query":"dura"}',
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 42, "completion_tokens": 11},
            },
        )

    provider = OpenAIProvider(
        OpenAIConfig(api_key="sk-test", models=["gpt-4o"]),
        transport=httpx.MockTransport(handler),
    )
    tool = ToolDefinition(
        name="lookup",
        description="Search index",
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    )
    origin = CallOrigin(call_id="m1", status="completed", point="result", key="t1")
    model_context = ModelContext(
        system_prompt="Be concise.",
        model=ModelSettings(name="openai/openai/gpt-4o", reasoning_effort="low"),
        tools=(tool,),
        events=(
            UserInputEvent(session_id="s1", content="Start"),
            ModelResultEvent(
                session_id="s1",
                call_id="m1",
                content="",
                tool_calls=(
                    ModelToolCall(tool_call_id="t1", name="lookup", arguments={"query": "a"}),
                ),
            ),
            ToolCallRequestEvent(
                session_id="s1",
                call_id="tc-req-1",
                name="lookup",
                arguments={"query": "a"},
                origin=origin,
            ),
            # Interleaved external input while tool call is open must be deferred after tool result.
            ExternalInputEvent(session_id="s1", source="webhook", name="ping", value={"ok": True}),
            ToolResultEvent(session_id="s1", call_id="tc-req-1", result={"hits": 1}),
        ),
    )

    response = await provider.complete(model_context, session_id="s1", call_id="m2")
    assert response.outcome == "succeeded"
    assert response.stop_reason == "tool_calls"
    assert response.metadata.response_id == "chatcmpl-123"
    assert response.metadata.model == "gpt-4o-2025-05-01"
    assert response.metadata.input_tokens == 42
    assert response.metadata.output_tokens == 11
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].name == "lookup"
    assert response.tool_calls[0].arguments == {"query": "dura"}

    roles = [msg["role"] for msg in captured[0]["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "user"]
    assert captured[0]["reasoning_effort"] == "low"


@spec(
    given="keyless compatible config",
    when="completing",
    then="custom headers pass through",
)
async def test_openai_compatible_works_without_api_key_and_custom_headers():

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://127.0.0.1:11434/v1/chat/completions"
        assert "authorization" not in request.headers
        assert request.headers["x-custom"] == "yes"
        return httpx.Response(
            200,
            json={
                "id": "ollama-1",
                "model": "llama3.2",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Hello from local"},
                    }
                ],
            },
        )

    provider = OpenAIProvider(
        OpenAICompatibleConfig(
            provider_id="local-ollama",
            vendor="ollama",
            base_url="http://127.0.0.1:11434/v1",
            models=["llama3.2"],
            headers={"X-Custom": "yes"},
        ),
        provider_type="openai-compatible",
        require_api_key=False,
        transport=httpx.MockTransport(handler),
    )
    model_context = ModelContext(
        model=ModelSettings(name="local-ollama/ollama/llama3.2"),
        events=(UserInputEvent(session_id="s1", content="Hi"),),
    )
    response = await provider.complete(model_context, session_id="s1", call_id="m1")
    assert response.content == "Hello from local"
    assert response.metadata.input_tokens is None
    assert response.metadata.output_tokens is None


@spec(
    given="HTTP 429 or read timeout",
    when="completing",
    then="structured errors are raised",
)
async def test_openai_raises_structured_http_error_and_transport_errors():

    def rate_limit(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "7"},
            json={"error": {"message": "Rate limit exceeded"}},
        )

    provider = OpenAIProvider(
        OpenAIConfig(api_key="sk-test", models=["gpt-4o"]),
        transport=httpx.MockTransport(rate_limit),
    )
    model_context = ModelContext(
        model=ModelSettings(name="openai/openai/gpt-4o"),
        events=(UserInputEvent(session_id="s1", content="Hi"),),
    )
    with pytest.raises(ProviderHTTPError) as exc_info:
        await provider.complete(model_context, session_id="s1", call_id="m1")
    assert exc_info.value.status_code == 429
    assert exc_info.value.retry_after == "7"
    assert "Rate limit exceeded" in str(exc_info.value)

    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    timeout_provider = OpenAIProvider(
        OpenAIConfig(api_key="sk-test", models=["gpt-4o"]),
        transport=httpx.MockTransport(timeout_handler),
    )
    with pytest.raises(TimeoutError):
        await timeout_provider.complete(model_context, session_id="s1", call_id="m1")


@spec(
    given="wrong provider or unknown model",
    when="completing",
    then="ValueError is raised",
)
async def test_openai_rejects_mismatched_selector_and_unavailable_model():
    provider = OpenAIProvider(OpenAIConfig(api_key="sk-test", models=["gpt-4o"]))
    wrong_provider = ModelContext(
        model=ModelSettings(name="other/openai/gpt-4o"),
        events=(UserInputEvent(session_id="s1", content="Hi"),),
    )
    with pytest.raises(ValueError, match="provider instance"):
        await provider.complete(wrong_provider, session_id="s1", call_id="m1")

    missing_model = ModelContext(
        model=ModelSettings(name="openai/openai/gpt-unknown"),
        events=(UserInputEvent(session_id="s1", content="Hi"),),
    )
    with pytest.raises(ValueError, match="not available"):
        await provider.complete(missing_model, session_id="s1", call_id="m1")


@spec(
    given="file and image blocks",
    when="OpenAI completes",
    then="they translate to messages",
)
async def test_openai_complete_translates_user_content_blocks():
    from duraagent.harness.domain import ContentBlock

    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-attach",
                "model": "gpt-4o",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Got it."},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    provider = OpenAIProvider(
        OpenAIConfig(api_key="sk-test", models=["gpt-4o"]),
        transport=httpx.MockTransport(handler),
    )
    model_context = ModelContext(
        model=ModelSettings(name="openai/openai/gpt-4o"),
        events=(
            UserInputEvent(
                session_id="s1",
                content="Inspect these",
                content_blocks=(
                    ContentBlock(type="file", name="a.txt", media_type="text/plain", text="line 1"),
                    ContentBlock(type="image", name="b.png", media_type="image/png", data="AAAA"),
                ),
            ),
        ),
    )
    result = await provider.complete(model_context, session_id="s1", call_id="m1")
    assert result.content == "Got it."
    user_msg = captured[0]["messages"][0]
    assert user_msg["role"] == "user"
    assert isinstance(user_msg["content"], list)
    assert user_msg["content"][0] == {"type": "text", "text": "Inspect these"}
    assert "a.txt" in user_msg["content"][1]["text"]
    assert user_msg["content"][2] == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,AAAA"},
    }
