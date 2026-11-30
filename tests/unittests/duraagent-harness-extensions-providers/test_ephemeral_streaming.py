"""Unit tests for OpenAI and Anthropic SSE ephemeral token streaming."""

from __future__ import annotations

import json

import httpx
import pytest

from duraagent.harness.domain import ModelSettings, UserInputEvent
from duraagent.harness.extensions.providers import (
    AnthropicConfig,
    AnthropicProvider,
    OpenAIConfig,
    OpenAIProvider,
    ProviderHTTPError,
)
from duraagent.harness.runtime import EphemeralUpdate, ModelInput
from duraagent.harness.runtime._ephemeral import _bind_ephemeral_hub, _EphemeralHub


def _sse_body(*events: tuple[str | None, str]) -> bytes:
    lines: list[str] = []
    for event_name, data in events:
        if event_name is not None:
            lines.append(f"event: {event_name}")
        lines.append(f"data: {data}")
        lines.append("")
    return "\n".join(lines).encode("utf-8")


async def test_openai_provider_streams_sse_deltas_when_subscribed_and_assembles_result():
    seen_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append(body)
        if body.get("stream") is True:
            sse = _sse_body(
                (
                    None,
                    json.dumps(
                        {
                            "id": "chatcmpl-1",
                            "model": "gpt-4o",
                            "choices": [
                                {"index": 0, "delta": {"role": "assistant", "content": "Hel"}}
                            ],
                        }
                    ),
                ),
                (
                    None,
                    json.dumps(
                        {
                            "id": "chatcmpl-1",
                            "model": "gpt-4o",
                            "choices": [{"index": 0, "delta": {"content": "lo!"}}],
                        }
                    ),
                ),
                (
                    None,
                    json.dumps(
                        {
                            "id": "chatcmpl-1",
                            "model": "gpt-4o",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                        }
                    ),
                ),
                (None, "[DONE]"),
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream; charset=utf-8"},
                content=sse,
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-nonstream",
                "model": "gpt-4o",
                "choices": [
                    {"finish_reason": "stop", "message": {"role": "assistant", "content": "plain"}}
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            },
        )

    provider = OpenAIProvider(
        OpenAIConfig(
            provider_id="openai",
            api_key="sk-test",
            base_url="https://api.openai.test/v1",
            models=["gpt-4o"],
        ),
        transport=httpx.MockTransport(handler),
    )
    model_input = ModelInput(
        system_prompt="",
        model=ModelSettings(name="openai/openai/gpt-4o"),
        tools=(),
        events=(UserInputEvent(session_id="s1", content="say hi"),),
    )

    hub = _EphemeralHub()
    deltas: list[EphemeralUpdate] = []
    unsub = hub.subscribe("s1", deltas.append)
    try:
        with _bind_ephemeral_hub(hub):
            response = await provider.complete(model_input, session_id="s1", call_id="c1")
    finally:
        unsub()

    assert seen_requests[0]["stream"] is True
    assert [u.text for u in deltas] == ["Hel", "lo!"]
    assert all(
        u.kind == "model_delta" and u.session_id == "s1" and u.call_id == "c1" for u in deltas
    )
    assert response.content == "Hello!"
    assert response.metadata is not None
    assert response.metadata.input_tokens == 5
    assert response.metadata.output_tokens == 2

    # Without an ephemeral subscriber, OpenAIProvider keeps stream=False
    with _bind_ephemeral_hub(hub):
        plain = await provider.complete(model_input, session_id="s1", call_id="c2")
    assert seen_requests[1]["stream"] is False
    assert plain.content == "plain"


async def test_anthropic_provider_streams_sse_deltas_when_subscribed_and_assembles_result():
    seen_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append(body)
        if body.get("stream") is True:
            sse = _sse_body(
                (
                    "message_start",
                    json.dumps(
                        {
                            "type": "message_start",
                            "message": {
                                "id": "msg_1",
                                "model": "claude-3-7-sonnet",
                                "role": "assistant",
                                "usage": {"input_tokens": 7},
                            },
                        }
                    ),
                ),
                (
                    "content_block_start",
                    json.dumps(
                        {
                            "type": "content_block_start",
                            "index": 0,
                            "content_block": {"type": "text", "text": ""},
                        }
                    ),
                ),
                (
                    "content_block_delta",
                    json.dumps(
                        {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {"type": "text_delta", "text": "Bon"},
                        }
                    ),
                ),
                (
                    "content_block_delta",
                    json.dumps(
                        {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {"type": "text_delta", "text": "jour"},
                        }
                    ),
                ),
                (
                    "message_delta",
                    json.dumps(
                        {
                            "type": "message_delta",
                            "delta": {"stop_reason": "end_turn"},
                            "usage": {"output_tokens": 4},
                        }
                    ),
                ),
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse,
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_plain",
                "model": "claude-3-7-sonnet",
                "role": "assistant",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "plain"}],
                "usage": {"input_tokens": 2, "output_tokens": 1},
            },
        )

    provider = AnthropicProvider(
        AnthropicConfig(
            provider_id="anthropic",
            api_key="ant-test",
            base_url="https://api.anthropic.test/v1",
            models=["claude-3-7-sonnet"],
        ),
        transport=httpx.MockTransport(handler),
    )
    model_input = ModelInput(
        system_prompt="",
        model=ModelSettings(name="anthropic/anthropic/claude-3-7-sonnet"),
        tools=(),
        events=(UserInputEvent(session_id="s2", content="greet me"),),
    )

    hub = _EphemeralHub()
    deltas: list[EphemeralUpdate] = []
    unsub = hub.subscribe("s2", deltas.append)
    try:
        with _bind_ephemeral_hub(hub):
            response = await provider.complete(model_input, session_id="s2", call_id="c1")
    finally:
        unsub()

    assert seen_requests[0]["stream"] is True
    assert [u.text for u in deltas] == ["Bon", "jour"]
    assert response.content == "Bonjour"
    assert response.metadata is not None
    assert response.metadata.input_tokens == 7
    assert response.metadata.output_tokens == 4

    with _bind_ephemeral_hub(hub):
        plain = await provider.complete(model_input, session_id="s2", call_id="c2")
    assert seen_requests[1].get("stream") is not True
    assert plain.content == "plain"


async def test_openai_provider_gracefully_handles_json_fallback_when_stream_requested():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "id": "chatcmpl-fallback",
                "model": "gpt-4o",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "fallback ok"},
                    }
                ],
            },
        )

    provider = OpenAIProvider(
        OpenAIConfig(
            provider_id="openai",
            api_key="sk-test",
            base_url="https://api.openai.test/v1",
            models=["gpt-4o"],
        ),
        transport=httpx.MockTransport(handler),
    )
    model = ModelSettings(name="openai/openai/gpt-4o")
    hub = _EphemeralHub()
    unsub = hub.subscribe("s3", lambda _u: None)
    try:
        with _bind_ephemeral_hub(hub):
            response = await provider.complete(
                ModelInput(
                    system_prompt="",
                    model=model,
                    tools=(),
                    events=(UserInputEvent(session_id="s3", content="hi"),),
                ),
                session_id="s3",
                call_id="c1",
            )
    finally:
        unsub()
    assert response.content == "fallback ok"


async def test_openai_provider_raises_on_mid_stream_sse_error_frame():
    def handler(request: httpx.Request) -> httpx.Response:
        sse = _sse_body(
            (
                None,
                json.dumps(
                    {
                        "id": "chatcmpl-err",
                        "model": "gpt-4o",
                        "choices": [{"index": 0, "delta": {"content": "partial"}}],
                    }
                ),
            ),
            (
                None,
                json.dumps(
                    {
                        "error": {
                            "type": "rate_limit_error",
                            "message": "Rate limit exceeded mid-stream",
                        }
                    }
                ),
            ),
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=sse,
        )

    provider = OpenAIProvider(
        OpenAIConfig(
            provider_id="openai",
            api_key="sk-test",
            base_url="https://api.openai.test/v1",
            models=["gpt-4o"],
        ),
        transport=httpx.MockTransport(handler),
    )
    model_input = ModelInput(
        system_prompt="",
        model=ModelSettings(name="openai/openai/gpt-4o"),
        tools=(),
        events=(UserInputEvent(session_id="s-err", content="hi"),),
    )

    hub = _EphemeralHub()
    unsub = hub.subscribe("s-err", lambda _u: None)
    try:
        with _bind_ephemeral_hub(hub), pytest.raises(ProviderHTTPError) as exc_info:
            await provider.complete(model_input, session_id="s-err", call_id="c1")
    finally:
        unsub()

    assert exc_info.value.status_code == 429
    assert exc_info.value.provider_id == "openai"
    assert "rate_limit_error" in str(exc_info.value)
    assert "Rate limit exceeded mid-stream" in str(exc_info.value)


async def test_anthropic_provider_raises_on_mid_stream_sse_error_frame():
    def handler(request: httpx.Request) -> httpx.Response:
        sse = _sse_body(
            (
                "message_start",
                json.dumps(
                    {
                        "type": "message_start",
                        "message": {
                            "id": "msg_err",
                            "model": "claude-3-7-sonnet",
                            "role": "assistant",
                            "usage": {"input_tokens": 5},
                        },
                    }
                ),
            ),
            (
                "error",
                json.dumps(
                    {
                        "type": "error",
                        "error": {
                            "type": "overloaded_error",
                            "message": "Overloaded",
                        },
                    }
                ),
            ),
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse,
        )

    provider = AnthropicProvider(
        AnthropicConfig(
            provider_id="anthropic",
            api_key="ant-test",
            base_url="https://api.anthropic.test/v1",
            models=["claude-3-7-sonnet"],
        ),
        transport=httpx.MockTransport(handler),
    )
    model_input = ModelInput(
        system_prompt="",
        model=ModelSettings(name="anthropic/anthropic/claude-3-7-sonnet"),
        tools=(),
        events=(UserInputEvent(session_id="s-err2", content="hi"),),
    )

    hub = _EphemeralHub()
    unsub = hub.subscribe("s-err2", lambda _u: None)
    try:
        with _bind_ephemeral_hub(hub), pytest.raises(ProviderHTTPError) as exc_info:
            await provider.complete(model_input, session_id="s-err2", call_id="c1")
    finally:
        unsub()

    assert exc_info.value.status_code == 529
    assert exc_info.value.provider_id == "anthropic"
    assert "overloaded_error" in str(exc_info.value)
    assert "Overloaded" in str(exc_info.value)
