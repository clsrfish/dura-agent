"""Integration tests for explicit event-sourced Session binding upgrades."""

from __future__ import annotations

from dataclasses import dataclass

import aiohttp
import pytest

from duraagent.harness.domain import ModelSettings, SessionBindingUpdatedEvent, SessionChoices
from duraagent.harness.extensions.api import (
    BoundProvider,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
    Json,
)
from duraagent.harness.runtime import (
    Continue,
    ModelDescriptor,
    ModelResponse,
    Runtime,
    SessionBindingError,
)
from duraagent.harness.testing import MockModelProvider
from tests._support.spec import spec

TOKEN = "test-only-service-token-not-a-credential"

MODEL = ModelDescriptor(
    provider_id="mock",
    provider_type="mock",
    vendor="mock",
    model_id="alpha",
    display_name="Alpha",
)


@dataclass(frozen=True)
class _PolicyConfig:
    mode: str = "v1"


class _PolicyInterceptor:
    def __init__(self, version: str, mode: str) -> None:
        self.id = "policy"
        self.version = version
        self.phases = ("before",)
        self.binding: dict[str, Json] = {"mode": mode}

    async def intercept(self, session, call_id, point, report=None):
        return Continue()


def _build_runtime(
    store,
    tool_executions,
    provider: MockModelProvider,
    *,
    policy_version: str,
    policy_mode: str,
) -> Runtime:
    registry = ExtensionRegistry()
    registry.register(
        "policy",
        policy_version,
        _PolicyConfig,
        lambda cfg: Extension(
            id="policy",
            version=policy_version,
            config={"mode": cfg.mode},
            model_call=(_PolicyInterceptor(policy_version, cfg.mode),),
        ),
    )
    provider_ext = Extension(
        id="models",
        version="1",
        providers=(
            BoundProvider(
                provider_id="mock",
                provider_type="mock",
                provider=provider,
            ),
        ),
    )
    return Runtime(
        store=store,
        tool_executions=tool_executions,
        extensions=(provider_ext,),
        extension_specs=(
            ExtensionSpec(id="policy", version=policy_version, config={"mode": policy_mode}),
        ),
        extension_registry=registry,
        default_session_config=SessionChoices(model=ModelSettings(name=MODEL.name)),
    )


@spec(
    given="a settled Session after an incompatible Runtime capability upgrade",
    when="explicit rebind is invoked over HTTP",
    then="upgrade the binding and resume cleanly",
)
async def test_session_binding_upgrade_across_incompatible_runtime_restart_and_http(
    make_store, serve
):
    store = make_store("rebind-upgrade")
    await store.initialize()

    provider_v1 = MockModelProvider(
        [ModelResponse(session_id="t", call_id="t", content="Turn 1 reply")],
        models=(MODEL,),
    )
    rt_v1 = _build_runtime(store, store, provider_v1, policy_version="1", policy_mode="strict")
    async with rt_v1:
        await rt_v1.create_session(session_id="s-rebind")
        await rt_v1.submit_message(session_id="s-rebind", content="Hello v1")
        await rt_v1.wait_idle(session_id="s-rebind")
        before = await rt_v1.inspect(session_id="s-rebind")
        assert before.binding.interceptors[0].version == "1"
        assert before.binding.interceptors[0].config == {"mode": "strict"}

    # Restart with breaking interceptor version & config change
    provider_v2 = MockModelProvider(
        [ModelResponse(session_id="t", call_id="t", content="Turn 2 reply")],
        models=(MODEL,),
    )
    rt_v2 = _build_runtime(store, store, provider_v2, policy_version="2", policy_mode="relaxed")
    async with rt_v2:
        # Without rebinding, restore rejects the breaking binding drift
        with pytest.raises(SessionBindingError):
            await rt_v2.restore(session_id="s-rebind")

        # Upgrade binding via HTTP PATCH /v1/sessions/{session_id}/binding
        url = await serve(rt_v2)
        headers = {"Authorization": f"Bearer {TOKEN}"}
        async with aiohttp.ClientSession(headers=headers) as http:
            async with http.patch(
                f"{url}/v1/sessions/s-rebind/binding",
                json={"event_id": "rebind-1"},
            ) as resp:
                assert resp.status == 200
                body = await resp.json()
                assert body["config"]["extension_config"]["policy"] == {"mode": "relaxed"}

            # Idempotent retry with the same event_id succeeds without duplicating events
            async with http.patch(
                f"{url}/v1/sessions/s-rebind/binding",
                json={"event_id": "rebind-1"},
            ) as resp:
                assert resp.status == 200

            # Conflicting payload on the same event_id is rejected
            async with http.patch(
                f"{url}/v1/sessions/s-rebind/binding",
                json={"event_id": "rebind-1", "extension_config": {"policy": {"mode": "other"}}},
            ) as resp:
                assert resp.status == 400

        # Session now restores and executes Turn 2 under v2 binding while retaining Turn 1 history
        restored = await rt_v2.restore(session_id="s-rebind")
        binding_events = [e for e in restored.history if isinstance(e, SessionBindingUpdatedEvent)]
        assert len(binding_events) == 1
        assert restored.binding.interceptors[0].version == "2"

        await rt_v2.submit_message(session_id="s-rebind", content="Hello v2")
        await rt_v2.wait_idle(session_id="s-rebind")
        assert len(provider_v2.requests) == 1
        assert any(
            getattr(item, "content", None) == "Turn 1 reply"
            for item in provider_v2.requests[0].events
        )
