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
from duraagent.harness.runtime import ModelInput


@pytest.mark.requirement("MOD-001", "MOD-002", "MOD-003", "MOD-004")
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
    model_input = ModelInput(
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

    response = await provider.complete(model_input, session_id="s1", call_id="m2")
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
    model_input = ModelInput(
        model=ModelSettings(name="anthropic/anthropic/claude-sonnet-4-20250514"),
        events=(UserInputEvent(session_id="s1", content="Hello"),),
    )
    with pytest.raises(ProviderHTTPError) as exc_info:
        await provider.complete(model_input, session_id="s1", call_id="m1")
    assert exc_info.value.status_code == 529
    assert exc_info.value.retry_after == "4"
