"""Integration tests for /v1/extensions listing, schema-backed validation, and missing cleanup."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal

import aiohttp
from aiohttp import web

from duraagent.harness.extensions.api import (
    DiscoveredExtension,
    Extension,
    ExtensionConfigOverride,
    ExtensionRegistry,
    ExtensionSpec,
    reconcile_extensions,
)
from duraagent.harness.runtime import create_runtime
from duraagent.services.application.extensions import (
    EXTENSIONS_STATE_FILENAME,
    ExtensionCatalog,
)
from duraagent.services.bootstrap import create_app
from tests._support.spec import spec

TOKEN = "extensions-api-test-token-0123456789abcdef"


async def _noop() -> None:
    return None


@dataclass(frozen=True)
class _PolicyConfig:
    mode: Literal["strict", "relaxed"] = field(
        default="strict",
        metadata={"title": "Policy Mode", "description": "Approval strictness"},
    )
    max_retries: int = field(default=3, metadata={"minimum": 0, "maximum": 10})


def _register_policy(registry: ExtensionRegistry) -> ExtensionSpec:
    registry.register(
        "policy",
        "1",
        _PolicyConfig,
        lambda cfg: Extension(id="policy", version="1", start=_noop),
    )
    return ExtensionSpec(id="policy", version="1")


@spec(
    given="active and missing extensions",
    when="calling /v1/extensions",
    then="CRUD works",
)
async def test_extensions_http_api_lists_validates_persists_and_prunes_missing(
    make_store, tmp_path
):
    store = make_store("extensions-api")
    await store.initialize()

    overrides_path = tmp_path / EXTENSIONS_STATE_FILENAME
    initial_overrides = {
        "ghost-ext": ExtensionConfigOverride(enabled=True, config={"key": "val"}),
    }
    registry, active_specs, records = reconcile_extensions(
        (DiscoveredExtension(name="policy", register=_register_policy, entry_point="test:policy"),),
        initial_overrides,
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extension_specs=active_specs,
        extension_registry=registry,
    )
    async with runtime:
        catalog = ExtensionCatalog(
            registry=registry,
            records=records,
            overrides=initial_overrides,
            active_extensions=runtime.composition.extensions,
            overrides_path=overrides_path,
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
            async with aiohttp.ClientSession(headers=headers) as http:
                # 1. GET /v1/extensions lists both active policy (with schema) and missing ghost-ext
                async with http.get(f"{base_url}/v1/extensions") as resp:
                    assert resp.status == 200
                    body = await resp.json()
                    by_id = {item["id"]: item for item in body["extensions"]}
                    assert set(by_id) == {"policy", "ghost-ext"}
                    assert by_id["policy"]["status"] == "active"
                    assert by_id["policy"]["config_schema"]["properties"]["mode"]["enum"] == [
                        "strict",
                        "relaxed",
                    ]
                    assert by_id["policy"]["config"] == {"mode": "strict", "max_retries": 3}
                    assert by_id["policy"]["pending_restart"] is False
                    assert by_id["ghost-ext"]["status"] == "missing"
                    assert "not installed" in by_id["ghost-ext"]["warning"]

                # 2. PATCH with invalid config is rejected by extension's own config_type
                async with http.patch(
                    f"{base_url}/v1/extensions/policy",
                    json={"config": {"mode": "invalid"}},
                ) as resp:
                    assert resp.status == 400

                # 3. PATCH with valid config validates, persists to extensions.json, reports restart
                async with http.patch(
                    f"{base_url}/v1/extensions/policy",
                    json={"config": {"mode": "relaxed", "max_retries": 5}},
                ) as resp:
                    assert resp.status == 200
                    result = await resp.json()
                    assert result["removed"] is False
                    assert result["restart_required"] is True
                    assert result["extension"]["pending_restart"] is True
                    assert result["extension"]["config"] == {"mode": "relaxed", "max_retries": 5}

                persisted = json.loads(overrides_path.read_text(encoding="utf-8"))
                assert persisted["policy"] == {
                    "enabled": True,
                    "config": {"mode": "relaxed", "max_retries": 5},
                }

                # 4. Disabling a missing extension prunes its entry completely
                async with http.patch(
                    f"{base_url}/v1/extensions/ghost-ext",
                    json={"enabled": False},
                ) as resp:
                    assert resp.status == 200
                    result = await resp.json()
                    assert result["removed"] is True
                    assert result["extension"] is None

                persisted_after = json.loads(overrides_path.read_text(encoding="utf-8"))
                assert "ghost-ext" not in persisted_after

                async with http.get(f"{base_url}/v1/extensions") as resp:
                    assert resp.status == 200
                    body = await resp.json()
                    assert [item["id"] for item in body["extensions"]] == ["policy"]
        finally:
            await runner.cleanup()
