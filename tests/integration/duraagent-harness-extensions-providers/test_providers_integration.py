"""End-to-end Runtime integration tests for LLM providers and builtin.retry."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import timedelta

import httpx
import pytest

from duraagent.harness.domain import (
    CallAttemptFailedEvent,
    CallRetryScheduledEvent,
    ExternalInputEvent,
    ModelResultEvent,
    ModelSettings,
    SessionChoices,
)
from duraagent.harness.extensions.api import BoundTool, Extension, Json, ToolContext, ToolDefinition
from duraagent.harness.extensions.builtin.retry import RetryConfig, retry
from duraagent.harness.extensions.providers import (
    AnthropicConfig,
    OpenAICompatibleConfig,
    OpenAIConfig,
    ProviderHTTPError,
    anthropic,
    openai,
    openai_compatible,
)
from duraagent.harness.runtime import create_runtime
from tests._support.spec import spec


@dataclass(frozen=True)
class EchoArgs:
    text: str


def _echo_extension() -> Extension:
    async def handle(arguments: EchoArgs, context: ToolContext) -> Json:
        return {"echo": arguments.text.upper()}

    return Extension(
        id="tools.echo",
        version="1",
        tools=(
            BoundTool(
                definition=ToolDefinition(
                    name="echo",
                    description="Uppercase echo tool",
                    input_schema={
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                        "required": ["text"],
                        "additionalProperties": False,
                    },
                ),
                arguments_type=EchoArgs,
                handler=handle,
            ),
        ),
    )


@spec(
    given="OpenAI tool calls and external input",
    when="run",
    then="the final reply completes",
)
async def test_openai_end_to_end_tool_calling_and_external_input(make_store):
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "model": "gpt-4o",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "tc-1",
                                        "type": "function",
                                        "function": {
                                            "name": "echo",
                                            "arguments": '{"text":"hello"}',
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-2",
                "model": "gpt-4o",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Result: HELLO"},
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 6},
            },
        )

    store = make_store("openai-tools")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            openai(
                OpenAIConfig(api_key="sk-test", models=["gpt-4o"]),
                transport=httpx.MockTransport(handler),
            ),
            _echo_extension(),
        ),
        default_session_config=SessionChoices(model=ModelSettings(name="openai/openai/gpt-4o")),
    )
    await runtime.initialize()
    try:
        await runtime.submit_message(session_id="s-openai", content="Run echo")
        await runtime.submit_event(
            ExternalInputEvent(session_id="s-openai", source="ci", name="status", value="ok")
        )
        await runtime.run(session_id="s-openai")
        session = await runtime.restore(session_id="s-openai")
        assert session.quiescent
        last = session.history[-1]
        assert isinstance(last, ModelResultEvent)
        assert last.content == "Result: HELLO"
        assert last.metadata.input_tokens == 20
        assert len(calls) == 2
    finally:
        await runtime.close()


@spec(
    given="Anthropic tool_use and cached usage",
    when="run",
    then="tool result and tokens persist",
)
async def test_anthropic_end_to_end_tool_calling(make_store):
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(
                200,
                json={
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-20250514",
                    "stop_reason": "tool_use",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "echo",
                            "input": {"text": "claude"},
                        }
                    ],
                    "usage": {"input_tokens": 15, "output_tokens": 8},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_2",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-20250514",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "Done: CLAUDE"}],
                "usage": {
                    "input_tokens": 20,
                    "cache_read_input_tokens": 5,
                    "output_tokens": 7,
                },
            },
        )

    store = make_store("anthropic-tools")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            anthropic(
                AnthropicConfig(api_key="sk-ant-test", models=["claude-sonnet-4-20250514"]),
                transport=httpx.MockTransport(handler),
            ),
            _echo_extension(),
        ),
        default_session_config=SessionChoices(
            model=ModelSettings(name="anthropic/anthropic/claude-sonnet-4-20250514")
        ),
    )
    await runtime.initialize()
    try:
        await runtime.submit_message(session_id="s-ant", content="Use echo")
        await runtime.run(session_id="s-ant")
        session = await runtime.restore(session_id="s-ant")
        assert session.quiescent
        last = session.history[-1]
        assert isinstance(last, ModelResultEvent)
        assert last.content == "Done: CLAUDE"
        assert last.metadata.input_tokens == 25
        assert len(calls) == 2
    finally:
        await runtime.close()


@spec(
    given="429 and 503 with retry enabled",
    when="restarted after backoff",
    then="it recovers",
)
async def test_builtin_retry_schedules_durable_429_backoff_and_recovers_across_restart(
    make_store, storage_clock
):
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "10"},
                json={"error": {"message": "Rate limited"}},
            )
        if attempts == 2:
            return httpx.Response(
                503,
                json={"error": {"message": "Temporarily unavailable"}},
            )
        return httpx.Response(
            200,
            json={
                "id": "ollama-ok",
                "model": "llama3.2",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Recovered automatically"},
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)
    config = OpenAICompatibleConfig(
        provider_id="local",
        vendor="ollama",
        base_url="http://127.0.0.1:11434/v1",
        models=["llama3.2"],
    )
    retry_config = RetryConfig(
        max_attempts=3,
        initial_delay_seconds=2.0,
        max_delay_seconds=30.0,
        multiplier=2.0,
    )
    store = make_store("retry-recovery")

    def build_runtime():
        return create_runtime(
            store=store,
            tool_executions=store,
            extensions=(
                openai_compatible(config, transport=transport),
                retry(retry_config),
            ),
            default_session_config=SessionChoices(
                model=ModelSettings(name="local/ollama/llama3.2")
            ),
        )

    runtime1 = build_runtime()
    await runtime1.initialize()
    try:
        await runtime1.submit_message(session_id="s-retry", content="Work")
        with pytest.raises(ProviderHTTPError) as first_err:
            await runtime1.run(session_id="s-retry")
        assert first_err.value.status_code == 429

        after_first = await runtime1.restore(session_id="s-retry")
        retries = [e for e in after_first.history if isinstance(e, CallRetryScheduledEvent)]
        assert len(retries) == 1
        assert retries[0].retry_at == storage_clock.current + timedelta(seconds=10)

        # Before retry_at, running does not invoke the provider.
        await runtime1.run(session_id="s-retry")
        assert attempts == 1

        # Advance clock to retry_at: retries automatically without ResumeRequestedEvent.
        storage_clock.current = retries[0].retry_at
        with pytest.raises(ProviderHTTPError) as second_err:
            await runtime1.run(session_id="s-retry")
        assert second_err.value.status_code == 503

        after_second = await runtime1.restore(session_id="s-retry")
        retries = [e for e in after_second.history if isinstance(e, CallRetryScheduledEvent)]
        assert len(retries) == 2
        # Attempt 2 exponential backoff: 2.0 * 2^(2-1) = 4.0s
        assert retries[1].retry_at == storage_clock.current + timedelta(seconds=4)
    finally:
        await runtime1.close()

    # Simulate process crash/restart by constructing a fresh Runtime over the same durable store.
    runtime2 = build_runtime()
    await runtime2.initialize()
    try:
        storage_clock.current = retries[1].retry_at
        await runtime2.run(session_id="s-retry")
        settled = await runtime2.restore(session_id="s-retry")
        assert settled.quiescent
        assert attempts == 3
        last = settled.history[-1]
        assert isinstance(last, ModelResultEvent)
        assert last.content == "Recovered automatically"
    finally:
        await runtime2.close()


@spec(
    given="a 400 error or exhausted 503 retries",
    when="run",
    then="the call fails definitively",
)
async def test_builtin_retry_fails_immediately_on_non_retryable_400_and_exhausted_503(
    make_store, storage_clock
):
    store = make_store("retry-terminal")

    def bad_request(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "Invalid prompt"}})

    runtime_400 = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            openai(
                OpenAIConfig(api_key="sk-test", models=["gpt-4o"]),
                transport=httpx.MockTransport(bad_request),
            ),
            retry(RetryConfig(max_attempts=3, initial_delay_seconds=1.0)),
        ),
        default_session_config=SessionChoices(model=ModelSettings(name="openai/openai/gpt-4o")),
    )
    await runtime_400.initialize()
    try:
        await runtime_400.submit_message(session_id="s-400", content="Bad")
        with pytest.raises(ProviderHTTPError) as err_400:
            await runtime_400.run(session_id="s-400")
        assert err_400.value.status_code == 400
        session_400 = await runtime_400.restore(session_id="s-400")
        assert session_400.quiescent
        assert not any(isinstance(e, CallRetryScheduledEvent) for e in session_400.history)
        last = session_400.history[-1]
        assert isinstance(last, ModelResultEvent) and last.outcome == "failed"
    finally:
        await runtime_400.close()

    def always_503(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "Down"}})

    store_503 = make_store("retry-exhausted")
    runtime_503 = create_runtime(
        store=store_503,
        tool_executions=store_503,
        extensions=(
            openai(
                OpenAIConfig(api_key="sk-test", models=["gpt-4o"]),
                transport=httpx.MockTransport(always_503),
            ),
            retry(RetryConfig(max_attempts=2, initial_delay_seconds=1.0)),
        ),
        default_session_config=SessionChoices(model=ModelSettings(name="openai/openai/gpt-4o")),
    )
    await runtime_503.initialize()
    try:
        await runtime_503.submit_message(session_id="s-503", content="Down")
        with pytest.raises(ProviderHTTPError):
            await runtime_503.run(session_id="s-503")
        after_first = await runtime_503.restore(session_id="s-503")
        retries = [e for e in after_first.history if isinstance(e, CallRetryScheduledEvent)]
        assert len(retries) == 1
        storage_clock.current = retries[0].retry_at
        # Attempt 2 hits max_attempts=2 and fails definitively without scheduling another retry.
        with pytest.raises(ProviderHTTPError) as err_503:
            await runtime_503.run(session_id="s-503")
        assert err_503.value.status_code == 503
        settled = await runtime_503.restore(session_id="s-503")
        assert settled.quiescent
        failures = [e for e in settled.history if isinstance(e, CallAttemptFailedEvent)]
        assert len(failures) == 2
        assert "exhausted (2/2)" in failures[1].reason
        assert sum(isinstance(e, CallRetryScheduledEvent) for e in settled.history) == 1
        last = settled.history[-1]
        assert isinstance(last, ModelResultEvent) and last.outcome == "failed"
    finally:
        await runtime_503.close()
