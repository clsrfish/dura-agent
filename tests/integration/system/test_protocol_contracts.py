"""Live HTTP contract reconciliation between duraagent-services and CLI _wire schemas."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

import aiohttp
from aiohttp import web
from jsonschema import Draft202012Validator

from duraagent.clients.cli import _wire
from duraagent.harness.extensions.api import (
    BoundProvider,
    DiscoveredExtension,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
    reconcile_extensions,
)
from duraagent.harness.runtime import ModelDescriptor, ModelResponse, create_runtime
from duraagent.services.application.extensions import (
    EXTENSIONS_STATE_FILENAME,
    ExtensionCatalog,
)
from duraagent.services.bootstrap import create_app
from duraagent.services.testing import create_store

TOKEN = "contract-reconciliation-token-0123456789abcdef"


async def _noop() -> None:
    return None


@dataclass(frozen=True)
class _SampleConfig:
    mode: Literal["fast", "safe"] = field(default="fast")


class _GatedProvider:
    def __init__(self, entered: asyncio.Event, gate: asyncio.Event) -> None:
        self._entered = entered
        self._gate = gate

    async def models(self) -> tuple[ModelDescriptor, ...]:
        return (
            ModelDescriptor(
                provider_id="mock",
                provider_type="mock",
                vendor="vendor",
                model_id="model",
            ),
        )

    async def complete(
        self,
        model_input,
        *,
        session_id: str,
        call_id: str,
        emit_delta=None,
    ) -> ModelResponse:
        self._entered.set()
        await self._gate.wait()
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            content="done",
            stop_reason="stop",
        )


async def test_live_service_http_responses_satisfy_cli_wire_schemas(tmp_path):
    """Verify actual Service HTTP JSON payloads validate against CLI _wire schemas."""
    store = create_store(location=tmp_path / "contracts.sqlite3", now=lambda: datetime.now(UTC))
    await store.initialize()

    gate = asyncio.Event()
    entered = asyncio.Event()
    provider = _GatedProvider(entered, gate)

    def _register_sample(registry: ExtensionRegistry) -> ExtensionSpec:
        registry.register(
            "sample",
            "1",
            _SampleConfig,
            lambda cfg: Extension(
                id="sample",
                version="1",
                providers=(
                    BoundProvider(provider_id="mock", provider_type="mock", provider=provider),
                ),
                start=_noop,
            ),
        )
        return ExtensionSpec(id="sample", version="1")

    registry, active_specs, records = reconcile_extensions(
        (DiscoveredExtension(name="sample", register=_register_sample, entry_point="test:sample"),),
        {},
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extension_registry=registry,
        extension_specs=active_specs,
    )
    async with runtime:
        catalog = ExtensionCatalog(
            registry=registry,
            records=records,
            overrides={},
            active_extensions=runtime.composition.extensions,
            overrides_path=tmp_path / EXTENSIONS_STATE_FILENAME,
        )
        app = create_app(runtime, token=TOKEN, extensions=catalog)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        base_url = f"http://127.0.0.1:{port}"
        headers = {"Authorization": f"Bearer {TOKEN}"}

        try:
            async with aiohttp.ClientSession(headers=headers) as client:
                async with client.get(f"{base_url}/v1/models") as resp:
                    assert resp.status == 200
                    Draft202012Validator(_wire.MODELS_SCHEMA).validate(await resp.json())

                async with client.get(f"{base_url}/v1/extensions") as resp:
                    assert resp.status == 200
                    Draft202012Validator(_wire.EXTENSIONS_SCHEMA).validate(await resp.json())

                async with client.patch(
                    f"{base_url}/v1/extensions/sample",
                    json={"config": {"mode": "safe"}},
                ) as resp:
                    assert resp.status == 200
                    Draft202012Validator(_wire.UPDATE_EXTENSION_RESULT_SCHEMA).validate(
                        await resp.json()
                    )

                async with client.post(
                    f"{base_url}/v1/sessions",
                    json={"session_id": "s1", "model": "mock/vendor/model"},
                ) as resp:
                    assert resp.status == 201
                    Draft202012Validator(_wire.SESSION_SCHEMA).validate(await resp.json())

                async with client.get(f"{base_url}/v1/sessions") as resp:
                    assert resp.status == 200
                    Draft202012Validator(_wire.SESSIONS_SCHEMA).validate(await resp.json())

                async with client.get(f"{base_url}/v1/sessions/s1") as resp:
                    assert resp.status == 200
                    Draft202012Validator(_wire.SESSION_SCHEMA).validate(await resp.json())

                async with client.patch(
                    f"{base_url}/v1/sessions/s1/binding",
                    json={"extension_config": {}},
                ) as resp:
                    assert resp.status == 200
                    Draft202012Validator(_wire.SESSION_SCHEMA).validate(await resp.json())

                async with client.post(
                    f"{base_url}/v1/sessions/s1/messages",
                    json={"content": "first"},
                ) as resp:
                    assert resp.status == 200
                    Draft202012Validator(_wire.INPUT_RECEIPT_SCHEMA).validate(await resp.json())

                await asyncio.wait_for(entered.wait(), timeout=5.0)

                async with client.post(
                    f"{base_url}/v1/sessions/s1/messages",
                    json={"content": "queued-msg"},
                ) as resp:
                    assert resp.status == 200
                    queued = await resp.json()
                    Draft202012Validator(_wire.INPUT_RECEIPT_SCHEMA).validate(queued)

                event_id = queued["event_id"]

                async with client.patch(
                    f"{base_url}/v1/sessions/s1/inbox/{event_id}",
                    json={"content": "edited-msg"},
                ) as resp:
                    assert resp.status == 200
                    Draft202012Validator(_wire.PENDING_INPUT_UPDATED_SCHEMA).validate(
                        await resp.json()
                    )

                async with client.delete(
                    f"{base_url}/v1/sessions/s1/inbox/{event_id}",
                ) as resp:
                    assert resp.status == 200
                    Draft202012Validator(_wire.PENDING_INPUT_DELETED_SCHEMA).validate(
                        await resp.json()
                    )

                async with client.get(f"{base_url}/v1/sessions/s1/history") as resp:
                    assert resp.status == 200
                    Draft202012Validator(_wire.HISTORY_SCHEMA).validate(await resp.json())
        finally:
            gate.set()
            await runner.cleanup()
