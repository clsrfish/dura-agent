"""Integration tests booting real aiohttp Service apps from declarative duraagent.toml files."""

from __future__ import annotations

import asyncio
from pathlib import Path

from aiohttp import ClientSession
from aiohttp.test_utils import TestServer

from duraagent.harness.domain import ExternalInputEvent, SessionChoices
from duraagent.harness.runtime import ModelResponse
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.bootstrap import (
    create_app,
    create_app_from_config,
    create_service_runtime,
)
from duraagent.services.config import load_toml_config, parse_toml_config
from tests._support.spec import spec

TOKEN = "test-only-service-token-not-a-credential"
ALLOWED_ORIGIN = "http://127.0.0.1:5173"


@spec(
    given="duraagent.toml",
    when="booting the app",
    then="healthz, auth, CORS, and defaults work",
)
async def test_boot_service_from_toml_config_with_healthz_auth_cors_and_provider(tmp_path: Path):
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    config_file = tmp_path / "duraagent.toml"
    config_file.write_text(
        f"""
[service]
host = "127.0.0.1"
port = 8765
allowed_origins = ["{ALLOWED_ORIGIN}"]
shutdown_timeout_seconds = 10.0

[service.auth]
token_env = "SERVICE_TOKEN"
required = true

[storage]
data_dir = "${{STORE_BASE}}/sqlite-data"

[session]
system_prompt = "configured via toml"
max_operations_per_run = 9

[approval]
require_approval = ["write_file"]

[workspace]
root = "./workspace"

[providers.local]
type = "openai-compatible"
vendor = "ollama"
base_url = "http://127.0.0.1:11434/v1"
models = ["llama3.2"]

[extensions.retry]
max_attempts = 2
""",
        encoding="utf-8",
    )
    env = {"SERVICE_TOKEN": TOKEN, "STORE_BASE": str(tmp_path)}
    service_config = load_toml_config(config_file, env=env)
    app = await create_app_from_config(service_config, env=env)

    async with TestServer(app) as server, ClientSession() as http:
        base = str(server.make_url("/")).rstrip("/")

        # /healthz and /readyz work without Bearer auth
        async with http.get(f"{base}/healthz") as resp:
            assert resp.status == 200
            body = await resp.json()
            assert body == {"status": "ok", "ready": True}

        async with http.get(f"{base}/readyz") as resp:
            assert resp.status == 200
            assert await resp.json() == {"status": "ready"}

        # /v1/models requires Bearer auth
        async with http.get(f"{base}/v1/models") as resp:
            assert resp.status == 401

        auth_headers = {"Authorization": f"Bearer {TOKEN}"}
        async with http.get(
            f"{base}/v1/models",
            headers={**auth_headers, "Origin": ALLOWED_ORIGIN},
        ) as resp:
            assert resp.status == 200
            assert resp.headers["Access-Control-Allow-Origin"] == ALLOWED_ORIGIN
            models = await resp.json()
            assert [m["name"] for m in models] == ["local/ollama/llama3.2"]

        # Creating a session inherits TOML session & extension defaults
        async with http.post(
            f"{base}/v1/sessions",
            headers=auth_headers,
            json={"session_id": "s1", "model": "local/ollama/llama3.2"},
        ) as resp:
            assert resp.status == 201
            session = await resp.json()
            assert session["config"]["system_prompt"] == "configured via toml"
            assert session["config"]["max_operations_per_run"] == 9
            assert session["config"]["extension_config"]["builtin"] == {
                "require_approval": ["write_file"],
                "default_action": "allow",
                "rules": [],
            }
            assert session["config"]["extension_config"]["workspace"]["root"] == str(
                workspace_dir.resolve()
            )
            assert "builtin.retry" in session["config"]["extension_config"]

    assert (tmp_path / "sqlite-data").is_dir()


@spec(
    given="a multi-profile TOML",
    when="booting with profile='beta'",
    then="only beta loads",
)
async def test_boot_named_profile_from_multi_profile_toml(tmp_path: Path):
    config_file = tmp_path / "duraagent.toml"
    config_file.write_text(
        """
[service]
default_profile = "alpha"

[profiles.alpha.storage]
data_dir = "./alpha-store"

[profiles.alpha.providers.alpha_llm]
type = "openai-compatible"
vendor = "vllm"
base_url = "http://127.0.0.1:8000/v1"
models = ["alpha-model"]

[profiles.beta.storage]
data_dir = "./beta-store"

[profiles.beta.providers.beta_llm]
type = "openai-compatible"
vendor = "vllm"
base_url = "http://127.0.0.1:8001/v1"
models = ["beta-model"]
""",
        encoding="utf-8",
    )
    service_config = load_toml_config(config_file, env={})
    app = await create_app_from_config(service_config, profile="beta", env={})

    async with TestServer(app) as server, ClientSession() as http:
        base = str(server.make_url("/")).rstrip("/")
        async with http.get(f"{base}/v1/models") as resp:
            assert resp.status == 200
            models = await resp.json()
            assert [m["name"] for m in models] == ["beta_llm/vllm/beta-model"]

    assert (tmp_path / "beta-store").is_dir()
    assert not (tmp_path / "alpha-store").exists()


@spec(
    given="a Service configured from TOML with [inbox] debounce_seconds and max_wait_seconds",
    when="a burst of external events arrives over HTTP",
    then="coalesce the burst into a single model invocation in FIFO order",
)
async def test_service_http_external_events_coalesce_with_toml_inbox_policy(tmp_path: Path):
    cfg = parse_toml_config(
        """
[storage]
data_dir = "./store"

[inbox]
debounce_seconds = 0.15
max_wait_seconds = 0.5
""",
        base_dir=tmp_path,
        env={},
    )
    profile = cfg.select_profile()
    provider = MockModelProvider(
        [ModelResponse(session_id="mock", call_id="mock", content="Handled burst")]
    )
    runtime = await create_service_runtime(
        profile.data_dir,
        extensions=(provider.extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
        inbox_batch_policy=profile.inbox,
    )
    app = create_app(runtime, token=TOKEN)
    auth_headers = {"Authorization": f"Bearer {TOKEN}"}

    async with TestServer(app) as server, ClientSession() as http:
        base = str(server.make_url("/")).rstrip("/")
        async with http.post(
            f"{base}/v1/sessions",
            headers=auth_headers,
            json={"session_id": "s-proactive", "model": MOCK_MODEL.name},
        ) as resp:
            assert resp.status == 201

        for seq in range(1, 4):
            async with http.post(
                f"{base}/v1/sessions/s-proactive/events/external",
                headers=auth_headers,
                json={
                    "source": "webhook",
                    "name": "ci_alert",
                    "value": {"seq": seq},
                    "event_id": f"ext-{seq}",
                },
            ) as resp:
                assert resp.status == 200
            await asyncio.sleep(0.025)

        await asyncio.wait_for(runtime.wait_idle(session_id="s-proactive"), timeout=3.0)
        assert len(provider.requests) == 1
        seen = [
            e.event_id for e in provider.requests[0].events if isinstance(e, ExternalInputEvent)
        ]
        assert seen == ["ext-1", "ext-2", "ext-3"]


@spec(
    given="a Service configured from TOML with [[inbox.wake_rules]] marking digest events passive",
    when="passive external events arrive followed by an immediate external event over HTTP",
    then="keep passive events dormant until the immediate event wakes and consumes all of them",
)
async def test_service_http_declarative_wake_rules_defer_passive_events(tmp_path: Path):
    cfg = parse_toml_config(
        """
[storage]
data_dir = "./store"

[inbox]
debounce_seconds = 0.2

[[inbox.wake_rules]]
source = "rss"
name = "digest"
wake = "passive"

[[inbox.wake_rules]]
source = "pagerduty"
wake = "immediate"
""",
        base_dir=tmp_path,
        env={},
    )
    profile = cfg.select_profile()
    provider = MockModelProvider(
        [ModelResponse(session_id="mock", call_id="mock", content="Handled incident with digests")]
    )
    runtime = await create_service_runtime(
        profile.data_dir,
        extensions=(provider.extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
        inbox_batch_policy=profile.inbox,
    )
    app = create_app(runtime, token=TOKEN)
    auth_headers = {"Authorization": f"Bearer {TOKEN}"}

    async with TestServer(app) as server, ClientSession() as http:
        base = str(server.make_url("/")).rstrip("/")
        async with http.post(
            f"{base}/v1/sessions",
            headers=auth_headers,
            json={"session_id": "s-wake", "model": MOCK_MODEL.name},
        ) as resp:
            assert resp.status == 201

        async with http.post(
            f"{base}/v1/sessions/s-wake/events/external",
            headers=auth_headers,
            json={"source": "rss", "name": "digest", "value": {"id": 1}, "event_id": "dig-1"},
        ) as resp:
            assert resp.status == 200

        await asyncio.sleep(0.15)
        assert provider.requests == []

        async with http.post(
            f"{base}/v1/sessions/s-wake/events/external",
            headers=auth_headers,
            json={
                "source": "pagerduty",
                "name": "alert",
                "value": {"sev": 1},
                "event_id": "pd-1",
            },
        ) as resp:
            assert resp.status == 200

        await asyncio.wait_for(runtime.wait_idle(session_id="s-wake"), timeout=3.0)
        assert len(provider.requests) == 1
        seen = [
            e.event_id for e in provider.requests[0].events if isinstance(e, ExternalInputEvent)
        ]
        assert seen == ["dig-1", "pd-1"]
