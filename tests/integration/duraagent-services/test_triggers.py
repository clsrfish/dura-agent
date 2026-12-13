"""Integration tests for Service HTTP endpoints, webhook delivery, and CLI trigger management."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from aiohttp import ClientSession
from aiohttp.test_utils import TestServer

from duraagent.clients.cli import execute, parser
from duraagent.clients.cli.transport import HttpConnection
from duraagent.harness.domain import ExternalInputEvent, SessionChoices
from duraagent.harness.extensions.builtin.triggers import (
    TriggersConfig,
    compute_webhook_signature,
    triggers,
)
from duraagent.harness.runtime import ModelResponse, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.bootstrap import create_app
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from tests._support.spec import spec

TOKEN = "test-only-triggers-token-1234567890abcdef"


@spec(
    given="builtin.triggers auto-discovered by the Service",
    when="CRUD, webhook, and CLI trigger commands run across namespaces",
    then="execute triggers and isolate namespaces",
)
async def test_service_and_cli_trigger_crud_webhook_and_namespace_isolation(tmp_path, capsys):
    provider = MockModelProvider(
        [ModelResponse(session_id="mock", call_id="mock", content="Webhook processed")]
    )
    store = SqliteStore(location=tmp_path / "runtime", now=lambda: datetime.now(UTC))
    await store.initialize()
    triggers_db = str(tmp_path / "triggers.db")
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            provider.extension(),
            triggers(TriggersConfig(db_path=triggers_db, namespace="tenant-1")),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    # Note: triggers is NOT passed explicitly; create_app discovers it from runtime.composition.
    app = create_app(runtime, token=TOKEN)
    async with TestServer(app) as server:
        base_url = str(server.make_url(""))
        conn = HttpConnection(base_url, token=TOKEN)
        await runtime.create_session(session_id="agent-1")

        # 1. CLI create cron trigger in tenant-1
        cli = parser()
        rc = await execute(
            cli.parse_args(
                [
                    "trigger",
                    "create",
                    "agent-1",
                    "--kind",
                    "cron",
                    "--name",
                    "daily-standup",
                    "--cron",
                    "0 9 * * 1-5",
                    "--trigger-id",
                    "cron-1",
                    "--namespace",
                    "tenant-1",
                ]
            ),
            conn,
        )
        assert rc == 0
        created_cron = json.loads(capsys.readouterr().out)
        assert created_cron["trigger_id"] == "cron-1"
        assert created_cron["status"] == "active"
        assert created_cron["namespace"] == "tenant-1"

        # 2. Pause & resume via CLI
        assert (
            await execute(
                cli.parse_args(["trigger", "pause", "cron-1", "--namespace", "tenant-1"]), conn
            )
            == 0
        )
        paused = json.loads(capsys.readouterr().out)
        assert paused["status"] == "paused"

        assert (
            await execute(
                cli.parse_args(["trigger", "resume", "cron-1", "--namespace", "tenant-1"]), conn
            )
            == 0
        )
        resumed = json.loads(capsys.readouterr().out)
        assert resumed["status"] == "active"

        # 3. Namespace isolation: tenant-2 sees zero triggers and cannot read tenant-1's trigger
        assert await conn.list_triggers(namespace="tenant-2") == []
        assert len(await conn.list_triggers(namespace="tenant-1")) == 1

        # 4. Register webhook trigger with HMAC secret (never leaked in API response)
        secret = "whsec_service_test_secret_789"
        hook = await conn.create_trigger(
            session_id="agent-1",
            kind="webhook",
            name="ci-alert",
            trigger_id="hook-1",
            namespace="tenant-1",
            event_name="ci_failed",
            webhook_secret=secret,
        )
        assert hook["has_webhook_secret"] is True
        assert "webhook_secret" not in hook

        # 5. External caller invokes POST /v1/webhooks/hook-1 WITHOUT Service bearer token
        raw_body = json.dumps({"workflow": "ci", "status": "failed"}).encode("utf-8")
        sig = compute_webhook_signature(secret, raw_body)
        webhook_url = f"{base_url}/v1/webhooks/hook-1?namespace=tenant-1"
        async with ClientSession() as http:
            # Missing / invalid signature -> 401
            async with http.post(webhook_url, data=raw_body) as bad_resp:
                assert bad_resp.status == 401

            # Valid signature -> 200 and wakes Session
            headers = {
                "Content-Type": "application/json",
                "X-DuraAgent-Signature": sig,
                "X-Idempotency-Key": "evt-ci-42",
            }
            async with http.post(webhook_url, data=raw_body, headers=headers) as ok_resp:
                assert ok_resp.status == 200
                delivery1 = await ok_resp.json()
                assert delivery1["created"] is True
                assert delivery1["deduplicated"] is False

            # Replay with same X-Idempotency-Key -> deduplicated
            async with http.post(webhook_url, data=raw_body, headers=headers) as dup_resp:
                assert dup_resp.status == 200
                delivery2 = await dup_resp.json()
                assert delivery2["created"] is False
                assert delivery2["deduplicated"] is True
                assert delivery2["event_id"] == delivery1["event_id"]

            # Paused webhook rejects delivery with 409
            await conn.pause_trigger(trigger_id="hook-1", namespace="tenant-1")
            async with http.post(webhook_url, data=raw_body, headers=headers) as paused_resp:
                assert paused_resp.status == 409

        # Verify Session actually received exactly 1 ExternalInputEvent(source="webhook")
        await runtime.wait_idle(session_id="agent-1")
        session = await runtime.inspect(session_id="agent-1")
        ext_events = [e for e in session.history if isinstance(e, ExternalInputEvent)]
        assert len(ext_events) == 1
        assert ext_events[0].source == "webhook"
        assert ext_events[0].name == "ci_failed"

        # 6. Delete via CLI
        assert (
            await execute(
                cli.parse_args(["trigger", "delete", "cron-1", "--namespace", "tenant-1"]), conn
            )
            == 0
        )
        deleted = json.loads(capsys.readouterr().out)
        assert deleted == {"trigger_id": "cron-1", "deleted": True}
