"""Live HTTP contract reconciliation between duraagent-services and CLI HttpConnection."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

from aiohttp import web

from duraagent.clients.cli.transport import HttpConnection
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
from tests._support.spec import spec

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
        model_context,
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


@spec(
    given="a live Service HTTP server",
    when=(
        "the public CLI HttpConnection exercises models, extensions, sessions, inbox, and history "
        "endpoints"
    ),
    then="every response satisfies the wire contract",
)
async def test_live_service_http_responses_satisfy_cli_wire_contracts(tmp_path):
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
        sockets = getattr(site._server, "sockets", None)
        assert sockets
        port = sockets[0].getsockname()[1]
        connection = HttpConnection(f"http://127.0.0.1:{port}", token=TOKEN)

        try:
            models = await connection.models()
            assert any(m["name"] == "mock/vendor/model" for m in models)

            extensions = await connection.list_extensions()
            assert any(e["id"] == "sample" for e in extensions)

            updated_ext = await connection.update_extension(
                extension_id="sample", config={"mode": "safe"}
            )
            assert updated_ext["extension"] is not None
            assert updated_ext["extension"]["id"] == "sample"

            created = await connection.create(session_id="s1", model="mock/vendor/model")
            assert created["session_id"] == "s1"

            listed = await connection.sessions()
            assert any(s["session_id"] == "s1" for s in listed)

            status = await connection.status(session_id="s1")
            assert status["session_id"] == "s1"

            rebound = await connection.update_binding(session_id="s1", extension_config={})
            assert rebound["session_id"] == "s1"

            first_receipt = await connection.send(session_id="s1", content="first")
            assert first_receipt["session_id"] == "s1"

            await asyncio.wait_for(entered.wait(), timeout=5.0)

            queued = await connection.send(session_id="s1", content="queued-msg")
            event_id = queued["event_id"]

            updated_input = await connection.update_pending_input(
                session_id="s1", event_id=event_id, content="edited-msg"
            )
            assert updated_input["event_id"] == event_id

            deleted_input = await connection.delete_pending_input(
                session_id="s1", event_id=event_id
            )
            assert deleted_input["event_id"] == event_id

            history = await connection.history(session_id="s1")
            assert len(history) >= 1
        finally:
            gate.set()
            await runner.cleanup()
