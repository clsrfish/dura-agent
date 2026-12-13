"""Unit tests for OpenAI and Anthropic SSE ephemeral token streaming."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import httpx
import pytest

from duraagent.harness.domain import ModelResultEvent, ModelSettings, SessionChoices
from duraagent.harness.extensions.api import BoundProvider, Extension
from duraagent.harness.extensions.providers import (
    AnthropicConfig,
    AnthropicProvider,
    OpenAIConfig,
    OpenAIProvider,
    ProviderHTTPError,
)
from duraagent.harness.runtime import EphemeralUpdate, create_runtime
from duraagent.services.testing import create_store
from tests._support.spec import spec


async def _run_turn(
    tmp_path,
    *,
    provider_id: str,
    provider,
    model_name: str,
    session_id: str,
    prompt: str,
    subscribe: bool = True,
) -> tuple[list[EphemeralUpdate], ModelResultEvent | None]:
    ext = Extension(
        id="test.streaming-provider",
        version="1",
        providers=(
            BoundProvider(
                provider_id=provider_id,
                provider_type=provider_id,
                provider=provider,
            ),
        ),
    )
    store = create_store(location=tmp_path / session_id, now=lambda: datetime.now(UTC))
    await store.initialize()
    runtime = create_runtime(store=store, tool_executions=store, extensions=(ext,))
    deltas: list[EphemeralUpdate] = []
    unsub = runtime.subscribe_ephemeral(session_id, deltas.append) if subscribe else None
    try:
        await runtime.create_session(
            session_id=session_id,
            config=SessionChoices(model=ModelSettings(name=model_name), max_operations_per_run=4),
        )
        await runtime.submit_message(session_id=session_id, content=prompt)
        await runtime.run(session_id=session_id)
    finally:
        if unsub is not None:
            unsub()
    session = await runtime.restore(session_id=session_id)
    result = next(
        (e for e in reversed(session.history) if isinstance(e, ModelResultEvent)),
        None,
    )
    return deltas, result


def _sse_body(*events: tuple[str | None, str]) -> bytes:
    lines: list[str] = []
    for event_name, data in events:
        if event_name is not None:
            lines.append(f"event: {event_name}")
        lines.append(f"data: {data}")
        lines.append("")
    return "\n".join(lines).encode("utf-8")


@spec(
    given="an ephemeral subscriber on Runtime",
    when="OpenAIProvider completes a turn",
    then=(
        "it requests stream=True and emits model_delta updates; without subscribers it uses "
        "stream=False"
    ),
)
async def test_openai_provider_streams_sse_deltas_when_subscribed_and_assembles_result(tmp_path):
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
    deltas, response = await _run_turn(
        tmp_path,
        provider_id="openai",
        provider=provider,
        model_name="openai/openai/gpt-4o",
        session_id="s1",
        prompt="say hi",
        subscribe=True,
    )

    assert seen_requests[0]["stream"] is True
    assert [u.text for u in deltas] == ["Hel", "lo!"]
    assert all(u.kind == "model_delta" and u.session_id == "s1" for u in deltas)
    assert response is not None
    assert response.content == "Hello!"
    assert response.metadata is not None
    assert response.metadata.input_tokens == 5
    assert response.metadata.output_tokens == 2

    # Without an ephemeral subscriber, OpenAIProvider keeps stream=False
    _, plain = await _run_turn(
        tmp_path,
        provider_id="openai",
        provider=provider,
        model_name="openai/openai/gpt-4o",
        session_id="s1-plain",
        prompt="say hi",
        subscribe=False,
    )
    assert seen_requests[1]["stream"] is False
    assert plain is not None and plain.content == "plain"


@spec(
    given="an ephemeral subscriber on Runtime",
    when="AnthropicProvider completes a turn",
    then=(
        "it requests stream=True and emits model_delta updates; without subscribers it stays non- "
        "streaming"
    ),
)
async def test_anthropic_provider_streams_sse_deltas_when_subscribed_and_assembles_result(tmp_path):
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
    deltas, response = await _run_turn(
        tmp_path,
        provider_id="anthropic",
        provider=provider,
        model_name="anthropic/anthropic/claude-3-7-sonnet",
        session_id="s2",
        prompt="greet me",
        subscribe=True,
    )

    assert seen_requests[0]["stream"] is True
    assert [u.text for u in deltas] == ["Bon", "jour"]
    assert response is not None
    assert response.content == "Bonjour"
    assert response.metadata is not None
    assert response.metadata.input_tokens == 7
    assert response.metadata.output_tokens == 4

    _, plain = await _run_turn(
        tmp_path,
        provider_id="anthropic",
        provider=provider,
        model_name="anthropic/anthropic/claude-3-7-sonnet",
        session_id="s2-plain",
        prompt="greet me",
        subscribe=False,
    )
    assert seen_requests[1].get("stream") is not True
    assert plain is not None and plain.content == "plain"


@spec(
    given="an ephemeral subscriber",
    when="OpenAI returns JSON instead of SSE",
    then="OpenAIProvider parses it cleanly",
)
async def test_openai_provider_gracefully_handles_json_fallback_when_stream_requested(tmp_path):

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
    _, response = await _run_turn(
        tmp_path,
        provider_id="openai",
        provider=provider,
        model_name="openai/openai/gpt-4o",
        session_id="s3",
        prompt="hi",
        subscribe=True,
    )
    assert response is not None and response.content == "fallback ok"


@spec(
    given="an OpenAI SSE stream containing an error frame",
    when="the provider streams it",
    then="it raises ProviderHTTPError",
)
async def test_openai_provider_raises_on_mid_stream_sse_error_frame(tmp_path):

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
    with pytest.raises(ProviderHTTPError) as exc_info:
        await _run_turn(
            tmp_path,
            provider_id="openai",
            provider=provider,
            model_name="openai/openai/gpt-4o",
            session_id="s-err",
            prompt="hi",
            subscribe=True,
        )
    exc = exc_info.value
    assert exc.status_code == 429
    assert exc.provider_id == "openai"
    assert "rate_limit_error" in str(exc)
    assert "Rate limit exceeded mid-stream" in str(exc)


@spec(
    given="an Anthropic SSE stream containing an error frame",
    when="the provider streams it",
    then="it raises ProviderHTTPError",
)
async def test_anthropic_provider_raises_on_mid_stream_sse_error_frame(tmp_path):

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
    with pytest.raises(ProviderHTTPError) as exc_info:
        await _run_turn(
            tmp_path,
            provider_id="anthropic",
            provider=provider,
            model_name="anthropic/anthropic/claude-3-7-sonnet",
            session_id="s-err2",
            prompt="hi",
            subscribe=True,
        )
    exc = exc_info.value
    assert exc.status_code == 529
    assert exc.provider_id == "anthropic"
    assert "overloaded_error" in str(exc)
    assert "Overloaded" in str(exc)
