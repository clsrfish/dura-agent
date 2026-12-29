"""End-to-end integration tests for the external Webhook / Telegram channel bridge.

Spins up a real ``duraagent-services`` HTTP/WS server with ``ToolApproval`` from
``duraagent-harness-extensions-builtin`` plus local mock Webhook and Telegram Bot
API HTTP servers (no external network calls).
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

from duraagent.clients.cli.bridge import (
    BridgeConfig,
    ChannelBridge,
    JsonFileBridgeStore,
    TelegramAccountConfig,
    WebhookChannelConfig,
    compute_hmac_signature,
    verify_hmac_signature,
)
from duraagent.clients.cli.transport import HttpConnection
from duraagent.harness.domain import ModelToolCall, SessionChoices, UserInputEvent
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.runtime import InboxBatchPolicy, ModelResponse, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.application.runtime import RuntimeEndpoint
from duraagent.services.bootstrap import create_app
from duraagent.services.config import parse_toml_config
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from tests._support import local_tools
from tests._support.spec import spec


async def _wait_for(predicate: Callable[[], bool], *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("Condition not met before timeout")


@spec(
    given="a webhook bridge and gated tool",
    when="signed approval arrives",
    then="replay fails",
)
async def test_webhook_bridge_end_to_end_approval_and_replay_protection(
    tmp_path: Path, monkeypatch
) -> None:
    effects: list[tuple[int, int]] = []
    original_add = local_tools.add

    async def counted_add(arguments: Any, context: Any) -> Any:
        effects.append((arguments.left, arguments.right))
        return await original_add(arguments, context)

    monkeypatch.setattr(local_tools, "add", counted_add)

    # 1. Start real duraagent-services with ToolApproval gating `add`
    store = SqliteStore(location=tmp_path / "service", now=lambda: datetime.now(UTC))
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="add-call-1",
                        name="add",
                        arguments={"left": 20, "right": 22},
                    ),
                ),
            ),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="The sum is 42.",
            ),
        ]
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            local_tools.extension(),
            builtin(require_approval=("add",)),
            provider.extension(),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    endpoint = RuntimeEndpoint(runtime)
    service_app = create_app(runtime)

    # 2. Local mock outbound Webhook receiver
    received_webhooks: list[tuple[dict[str, str], bytes, dict[str, Any]]] = []

    async def _receive_webhook(request: web.Request) -> web.Response:
        raw = await request.read()
        received_webhooks.append((dict(request.headers), raw, json.loads(raw.decode("utf-8"))))
        return web.json_response({"received": True})

    webhook_receiver_app = web.Application()
    webhook_receiver_app.router.add_post("/hook", _receive_webhook)

    secret = "e2e-webhook-secret"
    env = {"E2E_WH_SECRET": secret}

    async with (
        TestServer(service_app) as service_server,
        TestServer(webhook_receiver_app) as receiver_server,
    ):
        service_url = str(service_server.make_url("/")).rstrip("/")
        outbound_url = str(receiver_server.make_url("/hook"))

        bridge_config = BridgeConfig(
            service_url=service_url,
            state_path=tmp_path / "bridge-state.json",
            webhooks=(
                WebhookChannelConfig(
                    channel_id="ops",
                    namespace="default",
                    signing_secret_env="E2E_WH_SECRET",
                    outbound_url=outbound_url,
                    allowed_senders=("ops-user",),
                ),
            ),
        )
        connection = HttpConnection(service_url)
        bridge_store = JsonFileBridgeStore(tmp_path / "bridge-state.json")
        bridge = ChannelBridge(
            connection=connection,
            config=bridge_config,
            store=bridge_store,
            env=env,
        )
        bridge_app = bridge.create_web_app(start_background_tasks=True)

        async with TestServer(bridge_app) as bridge_server, ClientSession() as http:
            # Verify healthz
            async with http.get(bridge_server.make_url("/healthz")) as resp:
                assert resp.status == 200
                health = await resp.json()
                assert health["status"] == "ok"

            # Create session and trigger gated tool call
            await endpoint.create(session_id="sess-wh", model="mock/vendor/model")
            await endpoint.send(session_id="sess-wh", content="Add 20 and 22")
            await runtime.wait_idle(session_id="sess-wh")

            # Bridge should observe Needs Attention and send signed outbound webhook
            await _wait_for(
                lambda: any(
                    payload.get("event_type") == "needs_attention"
                    for _, _, payload in received_webhooks
                )
            )
            headers, raw_body, notice = next(
                item for item in received_webhooks if item[2].get("event_type") == "needs_attention"
            )
            assert verify_hmac_signature(secret=secret, payload=raw_body, headers=headers)
            assert notice["session_id"] == "sess-wh"
            assert notice["kind"] == "approval"
            correlation_id = notice["correlation_id"]
            assert correlation_id
            assert effects == []

            # Invalid signature is rejected without executing tool
            approve_body = json.dumps(
                {
                    "action": "approve",
                    "correlation_id": correlation_id,
                    "sender_id": "ops-user",
                    "delivery_id": "wh-delivery-1",
                }
            ).encode("utf-8")
            ts = str(int(time.time()))
            async with http.post(
                bridge_server.make_url("/bridge/webhook/ops"),
                data=approve_body,
                headers={
                    "X-DuraAgent-Signature": "sha256=bad",
                    "X-DuraAgent-Timestamp": ts,
                },
            ) as resp:
                assert resp.status == 401
            assert effects == []

            # Valid signed approval executes gated tool and completes turn
            valid_sig = compute_hmac_signature(secret, approve_body)
            async with http.post(
                bridge_server.make_url("/bridge/webhook/ops"),
                data=approve_body,
                headers={
                    "X-DuraAgent-Signature": valid_sig,
                    "X-DuraAgent-Timestamp": ts,
                },
            ) as resp:
                assert resp.status == 200
                result = await resp.json()
                assert result["ok"] is True

            await _wait_for(lambda: effects == [(20, 22)])
            await runtime.wait_idle(session_id="sess-wh")

            # Assistant reply should also be forwarded outbound
            await _wait_for(
                lambda: any(
                    payload.get("event_type") == "assistant_reply"
                    and "42" in payload.get("text", "")
                    for _, _, payload in received_webhooks
                )
            )

            # Replaying the exact same delivery_id is rejected with 409
            async with http.post(
                bridge_server.make_url("/bridge/webhook/ops"),
                data=approve_body,
                headers={
                    "X-DuraAgent-Signature": valid_sig,
                    "X-DuraAgent-Timestamp": ts,
                },
            ) as resp:
                assert resp.status == 409
            assert effects == [(20, 22)]

    await runtime.close()


@spec(
    given="a Telegram bridge with gated tools",
    when="approving or denying",
    then="both flows work",
)
async def test_telegram_bridge_end_to_end_inline_approve_deny_and_polling(
    tmp_path: Path, monkeypatch
) -> None:
    effects: list[tuple[int, int]] = []
    original_add = local_tools.add

    async def counted_add(arguments: Any, context: Any) -> Any:
        effects.append((arguments.left, arguments.right))
        return await original_add(arguments, context)

    monkeypatch.setattr(local_tools, "add", counted_add)

    # 1. Start real duraagent-services with ToolApproval gating `add`
    store = SqliteStore(location=tmp_path / "service", now=lambda: datetime.now(UTC))
    provider = MockModelProvider(
        [
            # First session: approved
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="add-tg-1",
                        name="add",
                        arguments={"left": 7, "right": 8},
                    ),
                ),
            ),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Approved result is 15.",
            ),
            # Second session: denied
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="add-tg-2",
                        name="add",
                        arguments={"left": 100, "right": 200},
                    ),
                ),
            ),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Understood, I did not run add.",
            ),
        ]
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            local_tools.extension(),
            builtin(require_approval=("add",)),
            provider.extension(),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    endpoint = RuntimeEndpoint(runtime)
    service_app = create_app(runtime)

    # 2. Local mock Telegram Bot API server
    sent_messages: list[dict[str, Any]] = []
    answered_callbacks: list[dict[str, Any]] = []
    queued_updates: list[dict[str, Any]] = []

    async def _tg_send_message(request: web.Request) -> web.Response:
        payload = await request.json()
        sent_messages.append(payload)
        return web.json_response({"ok": True, "result": {"message_id": len(sent_messages)}})

    async def _tg_answer_callback(request: web.Request) -> web.Response:
        payload = await request.json()
        answered_callbacks.append(payload)
        return web.json_response({"ok": True, "result": True})

    async def _tg_get_updates(request: web.Request) -> web.Response:
        payload = await request.json()
        offset = int(payload.get("offset", 0))
        batch = [u for u in queued_updates if int(u["update_id"]) >= offset]
        return web.json_response({"ok": True, "result": batch})

    tg_app = web.Application()
    tg_app.router.add_post("/bot{token}/sendMessage", _tg_send_message)
    tg_app.router.add_post("/bot{token}/answerCallbackQuery", _tg_answer_callback)
    tg_app.router.add_post("/bot{token}/getUpdates", _tg_get_updates)

    env = {"TG_BOT_TOKEN": "123456:FAKE_TOKEN", "TG_WEBHOOK_SECRET": "tg-secret-123"}

    async with (
        TestServer(service_app) as service_server,
        TestServer(tg_app) as tg_server,
    ):
        service_url = str(service_server.make_url("/")).rstrip("/")
        tg_api_base = str(tg_server.make_url("/")).rstrip("/")

        bridge_config = BridgeConfig(
            service_url=service_url,
            telegram=(
                TelegramAccountConfig(
                    account_id="personal",
                    namespace="default",
                    bot_token_env="TG_BOT_TOKEN",
                    webhook_secret_env="TG_WEBHOOK_SECRET",
                    allowed_user_ids=(555,),
                    allowed_chat_ids=(777,),
                    default_chat_id=777,
                    api_base_url=tg_api_base,
                ),
            ),
        )
        connection = HttpConnection(service_url)
        bridge = ChannelBridge(connection=connection, config=bridge_config, env=env)
        bridge_app = bridge.create_web_app(start_background_tasks=True)

        async with TestServer(bridge_app) as bridge_server, ClientSession() as http:
            # --- Flow A: Telegram inline Approve via webhook ---
            await endpoint.create(session_id="sess-tg-1", model="mock/vendor/model")
            await endpoint.send(session_id="sess-tg-1", content="Add 7 and 8")
            await runtime.wait_idle(session_id="sess-tg-1")

            await _wait_for(
                lambda: any(
                    "reply_markup" in msg and "sess-tg-1" in msg.get("text", "")
                    for msg in sent_messages
                )
            )
            prompt_msg = next(
                msg
                for msg in sent_messages
                if "reply_markup" in msg and "sess-tg-1" in msg.get("text", "")
            )
            buttons = prompt_msg["reply_markup"]["inline_keyboard"][0]
            approve_data = buttons[0]["callback_data"]
            assert approve_data.startswith("approve:")

            # Unauthorized user cannot approve
            unauth_cb = {
                "update_id": 10,
                "callback_query": {
                    "id": "cb-unauth",
                    "from": {"id": 999},
                    "message": {"chat": {"id": 777}},
                    "data": approve_data,
                },
            }
            async with http.post(
                bridge_server.make_url("/bridge/telegram/personal"),
                json=unauth_cb,
                headers={"X-Telegram-Bot-Api-Secret-Token": "tg-secret-123"},
            ) as resp:
                assert resp.status == 403
            assert effects == []

            # Authorized user taps Approve
            auth_cb = {
                "update_id": 11,
                "callback_query": {
                    "id": "cb-approve-1",
                    "from": {"id": 555},
                    "message": {"chat": {"id": 777}},
                    "data": approve_data,
                },
            }
            async with http.post(
                bridge_server.make_url("/bridge/telegram/personal"),
                json=auth_cb,
                headers={"X-Telegram-Bot-Api-Secret-Token": "tg-secret-123"},
            ) as resp:
                assert resp.status == 200

            await _wait_for(lambda: effects == [(7, 8)])
            await runtime.wait_idle(session_id="sess-tg-1")
            assert any(c["callback_query_id"] == "cb-approve-1" for c in answered_callbacks)
            await _wait_for(
                lambda: any("Approved result is 15." in m.get("text", "") for m in sent_messages)
            )

            # --- Flow B: Telegram Deny via long-polling getUpdates ---
            await endpoint.create(session_id="sess-tg-2", model="mock/vendor/model")
            await endpoint.send(session_id="sess-tg-2", content="Add 100 and 200")
            await runtime.wait_idle(session_id="sess-tg-2")

            await _wait_for(
                lambda: any(
                    "reply_markup" in msg and "sess-tg-2" in msg.get("text", "")
                    for msg in sent_messages
                )
            )
            deny_msg = next(
                msg
                for msg in sent_messages
                if "reply_markup" in msg and "sess-tg-2" in msg.get("text", "")
            )
            deny_data = deny_msg["reply_markup"]["inline_keyboard"][0][1]["callback_data"]
            assert deny_data.startswith("deny:")

            queued_updates.append(
                {
                    "update_id": 50,
                    "callback_query": {
                        "id": "cb-deny-1",
                        "from": {"id": 555},
                        "message": {"chat": {"id": 777}},
                        "data": deny_data,
                    },
                }
            )
            _, results = await bridge.poll_telegram_once("personal")
            assert len(results) == 1
            assert results[0].accepted is True
            await runtime.wait_idle(session_id="sess-tg-2")
            # Tool `add` was NOT executed for sess-tg-2
            assert effects == [(7, 8)]
            await _wait_for(
                lambda: any("did not run add" in m.get("text", "") for m in sent_messages)
            )

    await runtime.close()


@spec(
    given="a shared duraagent.toml containing an optional [bridge] table",
    when="the Service config parser loads it",
    then="ignore the [bridge] section and load cleanly",
)
def test_duraagent_toml_with_bridge_section_loads_in_service_config() -> None:
    toml_text = """
[service]
host = "127.0.0.1"
port = 8765

[bridge]
port = 8766

[bridge.webhooks.ops]
signing_secret_env = "OPS_SECRET"
allowed_senders = ["ops-bot"]
"""
    service_cfg = parse_toml_config(toml_text, base_dir=Path("/tmp"))
    assert service_cfg.service.port == 8765


@spec(
    given="a Service with InboxBatchPolicy and a Telegram ChannelBridge",
    when="a user sends three rapid consecutive Telegram messages",
    then="coalesce the burst into a single model invocation in FIFO order and deliver one reply",
)
async def test_telegram_burst_messages_coalesce_via_inbox_batch_policy(tmp_path: Path) -> None:
    store = SqliteStore(location=tmp_path / "service", now=lambda: datetime.now(UTC))
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Got all three parts!",
            ),
        ]
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(provider.extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
        inbox_batch_policy=InboxBatchPolicy(
            debounce_seconds=0.15,
            max_wait_seconds=0.6,
            wake_classifier=lambda _: "batch",
        ),
    )
    await runtime.initialize()
    endpoint = RuntimeEndpoint(runtime)
    service_app = create_app(runtime)

    sent_messages: list[dict[str, Any]] = []

    async def _tg_send_message(request: web.Request) -> web.Response:
        payload = await request.json()
        sent_messages.append(payload)
        return web.json_response({"ok": True, "result": {"message_id": len(sent_messages)}})

    tg_app = web.Application()
    tg_app.router.add_post("/bot{token}/sendMessage", _tg_send_message)

    env = {"TG_BOT_TOKEN": "123456:FAKE_TOKEN", "TG_WEBHOOK_SECRET": "tg-secret-burst"}

    async with (
        TestServer(service_app) as service_server,
        TestServer(tg_app) as tg_server,
    ):
        service_url = str(service_server.make_url("/")).rstrip("/")
        tg_api_base = str(tg_server.make_url("/")).rstrip("/")
        await endpoint.create(session_id="sess-tg-burst", model="mock/vendor/model")

        bridge_config = BridgeConfig(
            service_url=service_url,
            telegram=(
                TelegramAccountConfig(
                    account_id="personal",
                    namespace="default",
                    bot_token_env="TG_BOT_TOKEN",
                    webhook_secret_env="TG_WEBHOOK_SECRET",
                    allowed_user_ids=(555,),
                    allowed_chat_ids=(777,),
                    default_chat_id=777,
                    default_session_id="sess-tg-burst",
                    api_base_url=tg_api_base,
                ),
            ),
        )
        connection = HttpConnection(service_url)
        bridge = ChannelBridge(connection=connection, config=bridge_config, env=env)
        bridge_app = bridge.create_web_app(start_background_tasks=True)

        async with TestServer(bridge_app) as bridge_server, ClientSession() as http:
            parts = ["Part 1: check logs", "Part 2: check metrics", "Part 3: summarize"]
            for idx, text in enumerate(parts, start=1):
                update = {
                    "update_id": 100 + idx,
                    "message": {
                        "message_id": idx,
                        "from": {"id": 555},
                        "chat": {"id": 777},
                        "text": text,
                    },
                }
                async with http.post(
                    bridge_server.make_url("/bridge/telegram/personal"),
                    headers={"X-Telegram-Bot-Api-Secret-Token": "tg-secret-burst"},
                    json=update,
                ) as resp:
                    assert resp.status == 200
                await asyncio.sleep(0.025)

            await _wait_for(
                lambda: any("Got all three parts!" in m.get("text", "") for m in sent_messages)
            )
            assert len(provider.requests) == 1
            seen = [e.content for e in provider.requests[0].events if isinstance(e, UserInputEvent)]
            assert seen == parts

    await runtime.close()


@spec(
    given="a Feishu ChannelBridge account connected to a DuraAgent Service",
    when="Feishu sends a URL verification challenge followed by a text message event",
    then="echo challenge, forward message to bound Session, and deliver reply via Feishu API",
)
async def test_feishu_channel_bridge_challenge_and_message_roundtrip(tmp_path: Path) -> None:
    from duraagent.clients.cli.bridge import FeishuAccountConfig

    store = SqliteStore(location=tmp_path / "service", now=lambda: datetime.now(UTC))
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Reply from DuraAgent to Feishu!",
            ),
        ]
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(provider.extension(),),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    endpoint = RuntimeEndpoint(runtime)
    service_app = create_app(runtime)

    sent_messages: list[dict[str, Any]] = []
    auth_headers_seen: list[str] = []

    async def _feishu_token(request: web.Request) -> web.Response:
        body = await request.json()
        assert body["app_id"] == "cli_test_app"
        assert body["app_secret"] == "cli_test_secret"
        return web.json_response({"code": 0, "tenant_access_token": "t-fake-token", "expire": 7200})

    async def _feishu_send_message(request: web.Request) -> web.Response:
        auth_headers_seen.append(request.headers.get("Authorization", ""))
        payload = await request.json()
        sent_messages.append(payload)
        return web.json_response({"code": 0, "data": {"message_id": f"om_{len(sent_messages)}"}})

    feishu_app = web.Application()
    feishu_app.router.add_post("/open-apis/auth/v3/tenant_access_token/internal", _feishu_token)
    feishu_app.router.add_post("/open-apis/im/v1/messages", _feishu_send_message)

    env = {
        "FEISHU_APP_ID": "cli_test_app",
        "FEISHU_APP_SECRET": "cli_test_secret",
        "FEISHU_VERIFY_TOKEN": "feishu-verify-secret",
    }

    try:
        async with (
            TestServer(service_app) as service_server,
            TestServer(feishu_app) as feishu_server,
        ):
            service_url = str(service_server.make_url("/")).rstrip("/")
            feishu_api_base = str(feishu_server.make_url("/")).rstrip("/")
            await endpoint.create(session_id="sess-feishu", model="mock/vendor/model")

            bridge_config = BridgeConfig(
                service_url=service_url,
                feishu=(
                    FeishuAccountConfig(
                        account_id="work",
                        namespace="default",
                        app_id_env="FEISHU_APP_ID",
                        app_secret_env="FEISHU_APP_SECRET",
                        verification_token_env="FEISHU_VERIFY_TOKEN",
                        allowed_open_ids=("ou_alice",),
                        allowed_chat_ids=("oc_chat1",),
                        default_chat_id="oc_chat1",
                        default_session_id="sess-feishu",
                        api_base_url=feishu_api_base,
                    ),
                ),
            )
            connection = HttpConnection(service_url)
            bridge = ChannelBridge(connection=connection, config=bridge_config, env=env)
            bridge_app = bridge.create_web_app(start_background_tasks=True)

            async with TestServer(bridge_app) as bridge_server, ClientSession() as http:
                url = bridge_server.make_url("/bridge/feishu/work")

                async with http.post(
                    url,
                    json={
                        "type": "url_verification",
                        "token": "feishu-verify-secret",
                        "challenge": "chal-123",
                    },
                ) as resp:
                    assert resp.status == 200
                    assert await resp.json() == {"challenge": "chal-123"}

                async with http.post(
                    url,
                    json={
                        "type": "url_verification",
                        "token": "wrong-token",
                        "challenge": "chal-bad",
                    },
                ) as resp:
                    assert resp.status == 401

                event_payload = {
                    "schema": "2.0",
                    "header": {
                        "event_id": "evt-feishu-1",
                        "event_type": "im.message.receive_v1",
                        "token": "feishu-verify-secret",
                    },
                    "event": {
                        "sender": {"sender_id": {"open_id": "ou_alice"}},
                        "message": {
                            "message_id": "om_in_1",
                            "chat_id": "oc_chat1",
                            "message_type": "text",
                            "content": json.dumps({"text": "Hello from Feishu"}),
                        },
                    },
                }
                async with http.post(url, json=event_payload) as resp:
                    assert resp.status == 200

                await _wait_for(
                    lambda: any(
                        "Reply from DuraAgent to Feishu!" in m.get("content", "")
                        for m in sent_messages
                    )
                )
                assert auth_headers_seen[0] == "Bearer t-fake-token"
                assert sent_messages[0]["receive_id"] == "oc_chat1"
    finally:
        await runtime.close()
