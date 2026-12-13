"""Unit tests for the Anthropic Messages API provider adapter."""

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
    AnthropicConfig,
    AnthropicProvider,
    ProviderHTTPError,
)
from duraagent.harness.runtime import ModelContext
from tests._support.spec import spec


@spec(
    given="events and tools",
    when="Anthropic completes",
    then="messages and usage map cleanly",
)
async def test_anthropic_complete_maps_messages_tools_and_cached_usage():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "https://api.anthropic.com/v1/messages"
        assert request.headers["x-api-key"] == "sk-ant-test"
        assert request.headers["anthropic-version"] == "2023-06-01"
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "msg_01abc",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-20250514",
                "stop_reason": "tool_use",
                "content": [
                    {"type": "text", "text": "Checking now."},
                    {
                        "type": "tool_use",
                        "id": "toolu_01",
                        "name": "read_doc",
                        "input": {"path": "README.md"},
                    },
                ],
                "usage": {
                    "input_tokens": 100,
                    "cache_read_input_tokens": 40,
                    "cache_creation_input_tokens": 10,
                    "output_tokens": 25,
                },
            },
        )

    provider = AnthropicProvider(
        AnthropicConfig(api_key="sk-ant-test", models=["claude-sonnet-4-20250514"]),
        transport=httpx.MockTransport(handler),
    )
    tool = ToolDefinition(
        name="read_doc",
        description="Read a document",
        input_schema={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    )
    origin = CallOrigin(call_id="m1", status="completed", point="result", key="tu1")
    model_context = ModelContext(
        system_prompt="Follow specs.",
        model=ModelSettings(name="anthropic/anthropic/claude-sonnet-4-20250514"),
        tools=(tool,),
        events=(
            UserInputEvent(session_id="s1", content="Read docs"),
            ModelResultEvent(
                session_id="s1",
                call_id="m1",
                content="Calling tool",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tu1", name="read_doc", arguments={"path": "SPEC.md"}
                    ),
                ),
            ),
            ToolCallRequestEvent(
                session_id="s1",
                call_id="tc1",
                name="read_doc",
                arguments={"path": "SPEC.md"},
                origin=origin,
            ),
            ExternalInputEvent(session_id="s1", source="ci", name="build", value="green"),
            ToolResultEvent(session_id="s1", call_id="tc1", result="spec text"),
        ),
    )

    response = await provider.complete(model_context, session_id="s1", call_id="m2")
    assert response.outcome == "succeeded"
    assert response.content == "Checking now."
    assert response.stop_reason == "tool_calls"
    assert response.metadata.response_id == "msg_01abc"
    assert response.metadata.model == "claude-sonnet-4-20250514"
    assert response.metadata.input_tokens == 150
    assert response.metadata.output_tokens == 25
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].arguments == {"path": "README.md"}

    body = captured[0]
    assert body["system"] == "Follow specs."
    assert body["max_tokens"] == 4096
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    # Tool result and deferred external input are merged into the single user message.
    user_blocks = body["messages"][2]["content"]
    assert user_blocks[0]["type"] == "tool_result"
    assert user_blocks[1]["type"] == "text"
    assert '"source":"ci"' in user_blocks[1]["text"]


@spec(
    given="an HTTP 529 response",
    when="completing",
    then="ProviderHTTPError exposes retry",
)
async def test_anthropic_raises_structured_http_error_on_overload():

    def overloaded(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            529,
            headers={"Retry-After": "4"},
            json={"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
        )

    provider = AnthropicProvider(
        AnthropicConfig(api_key="sk-ant-test", models=["claude-sonnet-4-20250514"]),
        transport=httpx.MockTransport(overloaded),
    )
    model_context = ModelContext(
        model=ModelSettings(name="anthropic/anthropic/claude-sonnet-4-20250514"),
        events=(UserInputEvent(session_id="s1", content="Hello"),),
    )
    with pytest.raises(ProviderHTTPError) as exc_info:
        await provider.complete(model_context, session_id="s1", call_id="m1")
    assert exc_info.value.status_code == 529
    assert exc_info.value.retry_after == "4"


@spec(
    given="empty event text",
    when="Anthropic completes",
    then="empty text blocks are omitted",
)
async def test_anthropic_omits_empty_text_blocks_for_assistant_and_user_events():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "msg_empty_guard",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-20250514",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "ok"}],
            },
        )

    provider = AnthropicProvider(
        AnthropicConfig(api_key="sk-ant-test", models=["claude-sonnet-4-20250514"]),
        transport=httpx.MockTransport(handler),
    )
    model_context = ModelContext(
        model=ModelSettings(name="anthropic/anthropic/claude-sonnet-4-20250514"),
        events=(
            UserInputEvent(session_id="s1", content="First"),
            ModelResultEvent(session_id="s1", call_id="m1", content="", tool_calls=()),
            UserInputEvent(session_id="s1", content=""),
            UserInputEvent(session_id="s1", content="Second"),
        ),
    )

    response = await provider.complete(model_context, session_id="s1", call_id="m2")
    assert response.content == "ok"
    messages = captured[0]["messages"]
    assert messages == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "First"},
                {"type": "text", "text": "Second"},
            ],
        }
    ]
    for msg in messages:
        for block in msg["content"]:
            if block["type"] == "text":
                assert block["text"] != ""


@spec(
    given="paginated models with a repeated cursor",
    when="listing",
    then="pagination halts",
)
async def test_anthropic_models_paginates_and_guards_against_repeated_cursor():
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if request.url.params.get("after_id") is None:
            return httpx.Response(
                200,
                json={
                    "data": [{"id": "claude-sonnet-4-20250514"}],
                    "has_more": True,
                    "last_id": "claude-sonnet-4-20250514",
                },
            )
        if request.url.params.get("after_id") == "claude-sonnet-4-20250514":
            return httpx.Response(
                200,
                json={
                    "data": [{"id": "claude-opus-4-20250514"}],
                    "has_more": True,
                    # Repeated cursor must terminate pagination rather than loop forever.
                    "last_id": "claude-sonnet-4-20250514",
                },
            )
        raise AssertionError(f"Unexpected request URL: {request.url}")

    provider = AnthropicProvider(
        AnthropicConfig(api_key="sk-ant-test"),
        transport=httpx.MockTransport(handler),
    )
    discovered = await provider.models()
    assert [m.name for m in discovered] == [
        "anthropic/anthropic/claude-sonnet-4-20250514",
        "anthropic/anthropic/claude-opus-4-20250514",
    ]
    assert seen_urls == [
        "https://api.anthropic.com/v1/models?limit=1000",
        "https://api.anthropic.com/v1/models?limit=1000&after_id=claude-sonnet-4-20250514",
    ]


@spec(
    given="file and image blocks",
    when="Anthropic completes",
    then="they translate to API",
)
async def test_anthropic_complete_translates_user_content_blocks():
    from duraagent.harness.domain import ContentBlock

    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "msg_attach",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-20250514",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "Seen."}],
            },
        )

    provider = AnthropicProvider(
        AnthropicConfig(api_key="sk-ant-test", models=["claude-sonnet-4-20250514"]),
        transport=httpx.MockTransport(handler),
    )
    model_context = ModelContext(
        model=ModelSettings(name="anthropic/anthropic/claude-sonnet-4-20250514"),
        events=(
            UserInputEvent(
                session_id="s1",
                content="Look here",
                content_blocks=(
                    ContentBlock(type="file", name="a.txt", media_type="text/plain", text="hello"),
                    ContentBlock(type="image", name="b.png", media_type="image/png", data="AAAA"),
                ),
            ),
        ),
    )
    result = await provider.complete(model_context, session_id="s1", call_id="m1")
    assert result.content == "Seen."
    blocks = captured[0]["messages"][0]["content"]
    assert blocks[0] == {"type": "text", "text": "Look here"}
    assert "a.txt" in blocks[1]["text"]
    assert blocks[2] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
    }
