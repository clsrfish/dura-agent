"""Integration tests for live mid-session config updates across Runtime, HTTP, WS, and CLI."""

from __future__ import annotations

import asyncio
import json
import os
import sys

import pytest

from duraagent.clients.cli.transport import HttpConnection
from duraagent.harness.domain import SessionConfigUpdatedEvent, TurnLimitReachedEvent
from duraagent.harness.runtime import ModelDescriptor, ModelResponse
from duraagent.harness.testing import MockModelProvider
from duraagent.services.protocol import RequestError
from tests._support.spec import spec

TOKEN = "test-only-service-token-not-a-credential"

CATALOG = (
    ModelDescriptor(
        provider_id="mock",
        provider_type="mock",
        vendor="mock",
        model_id="alpha",
        display_name="Alpha",
        reasoning_efforts=("low", "medium"),
        max_context_window_tokens=128_000,
    ),
    ModelDescriptor(
        provider_id="mock",
        provider_type="mock",
        vendor="mock",
        model_id="beta-reasoning",
        display_name="Beta Reasoning",
        reasoning_efforts=("low", "medium", "high"),
        max_context_window_tokens=200_000,
    ),
    ModelDescriptor(
        provider_id="mock",
        provider_type="mock",
        vendor="mock",
        model_id="gamma-basic",
        display_name="Gamma Basic",
        reasoning_efforts=None,
        max_context_window_tokens=32_000,
    ),
)

MODEL_A = CATALOG[0].name
MODEL_B = CATALOG[1].name
MODEL_C = CATALOG[2].name


def _client(url: str) -> HttpConnection:
    return HttpConnection(url, token=TOKEN)


async def _run_cli(url: str, *args: str) -> tuple[int, str, str]:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "duraagent.clients.cli",
        "--url",
        url,
        *args,
        env={**os.environ, "DURA_AGENT_TOKEN": TOKEN},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(process.communicate(), timeout=15)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    return process.returncode or 0, out.decode(), err.decode()


@spec(
    given="a live Session",
    when="session config is updated mid-session",
    then="apply changes to subsequent turns and persist them across Runtime restarts",
)
async def test_live_session_config_update_applies_to_next_turn_and_persists_across_restart(
    make_runtime, make_store, serve
):
    shared_store = make_store("live-config-restart")
    provider = MockModelProvider(
        [
            ModelResponse(session_id="t", call_id="t", content="Turn 1 reply"),
            ModelResponse(session_id="t", call_id="t", content="Turn 2 reply"),
            ModelResponse(session_id="t", call_id="t", content="Turn 3 reply"),
        ],
        models=CATALOG,
    )
    runtime, store = await make_runtime(provider, store=shared_store)
    url = await serve(runtime)
    client = _client(url)

    created = await client.create(
        session_id="cfg-s1",
        model=MODEL_A,
        reasoning_effort="low",
        context_window_tokens=64_000,
        max_operations_per_run=5,
    )
    assert created["config"]["model"]["name"] == MODEL_A
    assert created["config"]["model"]["reasoning_effort"] == "low"
    assert created["config"]["max_operations_per_run"] == 5

    # Turn 1 runs with initial config
    await client.send(session_id="cfg-s1", content="First turn")
    await runtime.wait_idle(session_id="cfg-s1")
    assert len(provider.requests) == 1
    assert provider.requests[0].model.name == MODEL_A
    assert provider.requests[0].model.reasoning_effort == "low"
    assert provider.requests[0].model.context_window_tokens == 64_000

    # Subscribe to Runtime WS and Session WS to verify live broadcasts
    received_runtime_obs = []
    received_session_events = []

    async with (
        client.runtime_events() as runtime_stream,
        client.events(session_id="cfg-s1") as session_stream,
    ):
        updated = await client.update_config(
            session_id="cfg-s1",
            model=MODEL_B,
            reasoning_effort="high",
            context_window_tokens=160_000,
            max_operations_per_run=10,
            event_id="cfg-evt-1",
        )
        assert updated["config"]["model"]["name"] == MODEL_B
        assert updated["config"]["model"]["reasoning_effort"] == "high"
        assert updated["config"]["model"]["context_window_tokens"] == 160_000
        assert updated["config"]["max_operations_per_run"] == 10

        # Idempotent retry with same event_id does not duplicate history
        retried = await client.update_config(
            session_id="cfg-s1",
            model=MODEL_B,
            reasoning_effort="high",
            context_window_tokens=160_000,
            max_operations_per_run=10,
            event_id="cfg-evt-1",
        )
        assert retried["version"] == updated["version"]

        async for obs in runtime_stream:
            received_runtime_obs.append(obs)
            if obs["kind"] == "session_config_updated":
                break
        async for evt in session_stream:
            received_session_events.append(evt)
            record = evt["event"]["record"]
            if isinstance(record, dict) and record["type"] == "SessionConfigUpdatedEvent":
                break

    assert any(
        obs["kind"] == "session_config_updated" and obs["summary"]["model"] == MODEL_B
        for obs in received_runtime_obs
    )
    assert any(
        evt["event"]["record"]["type"] == "SessionConfigUpdatedEvent"
        for evt in received_session_events
    )

    # Turn 2 runs with updated config
    await client.send(session_id="cfg-s1", content="Second turn")
    await runtime.wait_idle(session_id="cfg-s1")
    assert len(provider.requests) == 2
    assert provider.requests[1].model.name == MODEL_B
    assert provider.requests[1].model.reasoning_effort == "high"
    assert provider.requests[1].model.context_window_tokens == 160_000

    # Switching to non-reasoning, smaller-context model clears incompatible inherited values
    switched = await client.update_config(session_id="cfg-s1", model=MODEL_C)
    assert switched["config"]["model"]["name"] == MODEL_C
    assert switched["config"]["model"]["reasoning_effort"] is None
    assert switched["config"]["model"]["context_window_tokens"] is None
    assert switched["config"]["max_operations_per_run"] == 10

    await client.send(session_id="cfg-s1", content="Third turn")
    await runtime.wait_idle(session_id="cfg-s1")
    assert provider.requests[2].model.name == MODEL_C
    assert provider.requests[2].model.reasoning_effort is None
    assert provider.requests[2].model.context_window_tokens is None

    # Verify history contains immutable SessionConfigUpdatedEvents
    history = await store.read_history(session_id="cfg-s1")
    config_events = [e.event for e in history if isinstance(e.event, SessionConfigUpdatedEvent)]
    assert len(config_events) == 2

    await runtime.close()

    # Restart Runtime over same store and verify updated config persists
    restarted, _ = await make_runtime(
        MockModelProvider([], models=CATALOG),
        store=make_store("live-config-restart"),
    )
    restored = await restarted.restore(session_id="cfg-s1")
    assert restored.config.model.name == MODEL_C
    assert restored.config.model.reasoning_effort is None
    assert restored.config.max_operations_per_run == 10
    await restarted.close()


@spec(
    given="a live Session",
    when="invalid models, unsupported reasoning levels, or bad budgets are submitted",
    then="reject them via dynamic validation",
)
async def test_live_session_config_validation_rejects_invalid_capabilities(make_runtime, serve):
    provider = MockModelProvider([], models=CATALOG)
    runtime, _ = await make_runtime(provider)
    url = await serve(runtime)
    client = _client(url)

    await client.create(session_id="cfg-val", model=MODEL_A, reasoning_effort="low")

    # Unknown model in catalog
    with pytest.raises(RequestError) as exc_unknown:
        await client.update_config(
            session_id="cfg-val",
            model="mock/mock/does-not-exist",
        )
    assert exc_unknown.value.code == "invalid_request"

    # Unsupported reasoning effort for MODEL_A (only low, medium)
    with pytest.raises(RequestError) as exc_effort:
        await client.update_config(session_id="cfg-val", reasoning_effort="high")
    assert exc_effort.value.code == "invalid_request"

    # Reasoning effort on non-reasoning model MODEL_C
    with pytest.raises(RequestError) as exc_non_reasoning:
        await client.update_config(session_id="cfg-val", model=MODEL_C, reasoning_effort="low")
    assert exc_non_reasoning.value.code == "invalid_request"

    # Context window exceeding MODEL_A's max_context_window_tokens (128_000)
    with pytest.raises(RequestError) as exc_ctx:
        await client.update_config(session_id="cfg-val", context_window_tokens=256_000)
    assert exc_ctx.value.code == "invalid_request"

    # Unknown session -> session_not_found
    with pytest.raises(RequestError) as exc_missing:
        await client.update_config(session_id="no-such-session", max_operations_per_run=5)
    assert exc_missing.value.code == "session_not_found"

    # Original config remained completely untouched
    status = await client.status(session_id="cfg-val")
    assert status["config"]["model"]["name"] == MODEL_A
    assert status["config"]["model"]["reasoning_effort"] == "low"


@spec(
    given="a Service Session",
    when="CLI `session config` updates settings in plain text and JSON modes",
    then="persist the updates and enforce the new turn budget",
)
async def test_live_session_config_cli_plain_text_and_json_and_turn_limit(make_runtime, serve):
    provider = MockModelProvider(
        [ModelResponse(session_id="t", call_id="t", content="ok")],
        models=CATALOG,
    )
    runtime, store = await make_runtime(provider)
    url = await serve(runtime)
    client = _client(url)

    await client.create(session_id="cfg-cli", model=MODEL_A, max_operations_per_run=5)

    # Plain-text output (no ANSI escapes)
    rc, out, err = await _run_cli(
        url,
        "session",
        "config",
        "cfg-cli",
        "--model",
        MODEL_B,
        "--reasoning-effort",
        "high",
        "--max-operations-per-run",
        "1",
    )
    assert rc == 0, err
    assert "\x1b" not in out
    assert f"cfg-cli model={MODEL_B} reasoning=high" in out
    assert "max_ops=1" in out

    # JSON output clearing reasoning_effort with null
    rc, out, err = await _run_cli(
        url,
        "session",
        "config",
        "cfg-cli",
        "--reasoning-effort",
        "null",
        "--json",
    )
    assert rc == 0, err
    parsed = json.loads(out)
    assert parsed["session_id"] == "cfg-cli"
    assert parsed["config"]["model"]["name"] == MODEL_B
    assert parsed["config"]["model"]["reasoning_effort"] is None
    assert parsed["config"]["max_operations_per_run"] == 1

    # Missing all flags fails cleanly
    rc, _out, err = await _run_cli(url, "session", "config", "cfg-cli")
    assert rc != 0
    assert "Specify at least one" in err

    # Verify lowered max_operations_per_run=1 is active on next turn
    await client.send(session_id="cfg-cli", content="trigger")
    await runtime.wait_idle(session_id="cfg-cli")
    assert provider.requests[0].model.name == MODEL_B
    assert provider.requests[0].model.reasoning_effort is None
    history = await store.read_history(session_id="cfg-cli")
    # Lowered max_operations_per_run=1 triggers TurnLimitReachedEvent with limit=1
    assert any(isinstance(e.event, TurnLimitReachedEvent) and e.event.limit == 1 for e in history)
