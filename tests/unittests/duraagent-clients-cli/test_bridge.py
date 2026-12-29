"""Unit tests for the external Webhook / Telegram channel bridge."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast

import pytest

from duraagent.clients.cli import parser, run
from duraagent.clients.cli.bridge import (
    BridgeConfig,
    BridgeConfigError,
    ChannelBridge,
    InMemoryBridgeStore,
    JsonFileBridgeStore,
    OutboundNotification,
    PendingCorrelation,
    SessionBinding,
    TelegramAccountConfig,
    TelegramAdapter,
    WebhookAdapter,
    WebhookChannelConfig,
    compute_hmac_signature,
    format_needs_attention_text,
    format_reply_chunks,
    parse_bridge_toml,
    parse_telegram_update,
    verify_hmac_signature,
    verify_telegram_secret_token,
    verify_timestamp_window,
)
from duraagent.clients.cli.transport import Connection
from duraagent.services.protocol import (
    CallResource,
    HistoryItem,
    InputReceipt,
    RuntimeObservationItem,
    SessionResource,
    SessionSummary,
)
from tests._support.spec import spec


class FakeConnection:
    """In-memory Connection double for unit-testing ChannelBridge contracts."""

    def __init__(self, sessions: dict[str, SessionResource] | None = None) -> None:
        self.session_map: dict[str, SessionResource] = dict(sessions or {})
        self.messages: list[tuple[str, str, str | None]] = []
        self.tool_results: list[dict[str, Any]] = []
        self.resumed: list[str] = []
        self.history_by_session: dict[str, list[HistoryItem]] = {}

    async def sessions(
        self,
        *,
        include_archived: bool = False,
        query: str | None = None,
    ) -> list[SessionSummary]:
        return [
            {
                "session_id": item["session_id"],
                "model": None,
                "metadata": item["metadata"],
                "execution_state": "waiting" if item["calls"] else "idle",
                "waiting_call_count": len(item["calls"]),
                "pending_input_count": len(item.get("pending_inputs", [])),
                "last_wake_source": None,
                "needs_attention": bool(item["calls"]),
                "can_resume": False,
                "created_at": "",
                "updated_at": "",
            }
            for item in self.session_map.values()
        ]

    async def status(self, *, session_id: str) -> SessionResource:
        return self.session_map[session_id]

    async def send(
        self,
        *,
        session_id: str,
        content: str,
        input_id: str | None = None,
    ) -> InputReceipt:
        self.messages.append((session_id, content, input_id))
        return {
            "session_id": session_id,
            "event_id": f"evt-{len(self.messages)}",
            "created": True,
        }

    async def resume(
        self,
        *,
        session_id: str,
        input_id: str | None = None,
    ) -> InputReceipt:
        self.resumed.append(session_id)
        return {"session_id": session_id, "event_id": "evt-resume", "created": True}

    async def submit_tool_result(
        self,
        *,
        session_id: str,
        call_id: str,
        outcome: str = "succeeded",
        result: Any = None,
        error: str | None = None,
        event_id: str | None = None,
    ) -> InputReceipt:
        entry = {
            "session_id": session_id,
            "call_id": call_id,
            "outcome": outcome,
            "result": result,
            "error": error,
            "event_id": event_id,
        }
        self.tool_results.append(entry)
        return {
            "session_id": session_id,
            "event_id": event_id or f"evt-tool-{len(self.tool_results)}",
            "created": True,
        }

    async def history(self, *, session_id: str) -> list[HistoryItem]:
        return list(self.history_by_session.get(session_id, []))

    @asynccontextmanager
    async def observe_runtime(self) -> AsyncIterator[AsyncIterator[RuntimeObservationItem]]:
        async def _empty() -> AsyncIterator[RuntimeObservationItem]:
            if False:
                yield  # pragma: no cover

        yield _empty()


def _make_session(
    session_id: str,
    *,
    namespace: str = "default",
    state: str = "idle",
    calls: list[CallResource] | None = None,
) -> SessionResource:
    return cast(
        SessionResource,
        {
            "session_id": session_id,
            "state": state,
            "metadata": {"namespace": namespace},
            "config": {"model": "mock/vendor/model"},
            "calls": calls or [],
            "history_length": 2,
            "archived": False,
        },
    )


def _make_waiting_approval_call(
    call_id: str = "inquire-1",
    parent_call_id: str = "tool-shell-1",
    prompt: str = "Approve running shell command `ls`?",
) -> CallResource:
    return cast(
        CallResource,
        {
            "call_id": call_id,
            "kind": "tool",
            "status": "running",
            "request": {
                "name": "inquire",
                "arguments": {"prompt": prompt},
                "parent_call_id": parent_call_id,
            },
        },
    )


# ---------------------------------------------------------------------------
# Signature & timestamp verification
# ---------------------------------------------------------------------------


class TestSignatures:
    @spec(
        given="an HMAC signature",
        when="verified with or without prefix",
        then="only valid pass",
    )
    def test_hmac_sign_and_verify_with_and_without_prefix(self) -> None:
        secret = "top-secret-key"
        body = b'{"action":"approve","correlation_id":"corr-1"}'
        sig = compute_hmac_signature(secret, body)
        assert sig.startswith("sha256=")
        assert (
            verify_hmac_signature(
                secret=secret, payload=body, headers={"X-DuraAgent-Signature": sig}
            )
            is True
        )
        assert (
            verify_hmac_signature(
                secret=secret,
                payload=body,
                headers={"x-duraagent-signature": sig.removeprefix("sha256=")},
            )
            is True
        )
        assert (
            verify_hmac_signature(
                secret=secret, payload=body + b" ", headers={"X-DuraAgent-Signature": sig}
            )
            is False
        )
        assert (
            verify_hmac_signature(
                secret="wrong-secret", payload=body, headers={"X-DuraAgent-Signature": sig}
            )
            is False
        )
        assert verify_hmac_signature(secret=secret, payload=body, headers={}) is False

    @spec(
        given="a Telegram secret header",
        when="verified",
        then="only exact matches pass",
    )
    def test_telegram_secret_token_verification(self) -> None:
        assert (
            verify_telegram_secret_token(
                secret="tg-secret",
                headers={"X-Telegram-Bot-Api-Secret-Token": "tg-secret"},
            )
            is True
        )
        assert (
            verify_telegram_secret_token(
                secret="tg-secret",
                headers={"X-Telegram-Bot-Api-Secret-Token": "wrong"},
            )
            is False
        )
        assert verify_telegram_secret_token(secret="tg-secret", headers={}) is False
        assert (
            verify_telegram_secret_token(
                secret="",
                headers={"X-Telegram-Bot-Api-Secret-Token": "tg-secret"},
            )
            is False
        )

    @spec(
        given="a timestamp and skew limit",
        when="validated",
        then="in-window or None passes",
    )
    def test_timestamp_window_validation(self) -> None:
        now = 1_700_000_000.0
        assert verify_timestamp_window(str(int(now)), max_skew_seconds=300, now=now) is True
        assert verify_timestamp_window(str(int(now - 299)), max_skew_seconds=300, now=now) is True
        assert verify_timestamp_window(str(int(now - 301)), max_skew_seconds=300, now=now) is False
        assert verify_timestamp_window("not-a-number", max_skew_seconds=300, now=now) is False
        # Missing optional timestamp header is permitted by verify_timestamp_window
        assert verify_timestamp_window(None, max_skew_seconds=300, now=now) is True


# ---------------------------------------------------------------------------
# Telegram parsing & formatting
# ---------------------------------------------------------------------------


class TestTelegramParsingAndFormatting:
    @spec(
        given="approve and deny callbacks",
        when="parsed",
        then="structured actions return",
    )
    def test_parse_callback_query_approve_and_deny(self) -> None:
        approve_update = {
            "update_id": 1001,
            "callback_query": {
                "id": "cbq-1",
                "from": {"id": 42},
                "message": {"chat": {"id": 99}},
                "data": "approve:corr-abc",
            },
        }
        action = parse_telegram_update(approve_update, account_id="personal", namespace="default")
        assert action is not None
        assert action.action == "approve"
        assert action.correlation_id == "corr-abc"
        assert action.sender_id == "42"
        assert action.external_chat_id == "99"
        assert action.delivery_id == "cb:cbq-1"
        assert action.callback_query_id == "cbq-1"

        deny_update = {
            "update_id": 1002,
            "callback_query": {
                "id": "cbq-2",
                "from": {"id": 42},
                "message": {"chat": {"id": 99}},
                "data": "deny:corr-abc",
            },
        }
        deny_action = parse_telegram_update(deny_update, account_id="personal", namespace="default")
        assert deny_action is not None
        assert deny_action.action == "deny"
        assert deny_action.correlation_id == "corr-abc"

    @spec(
        given="Telegram commands and plain text",
        when="parsed",
        then="actions match each kind",
    )
    def test_parse_text_commands_and_plain_message(self) -> None:
        cases = [
            ("/approve corr-1", "approve", "corr-1", None, None),
            ("/deny corr-2", "deny", "corr-2", None, None),
            ("/reply corr-3 yes, go ahead", "reply", "corr-3", None, "yes, go ahead"),
            ("/bind sess-9", "bind", None, "sess-9", None),
            ("/status", "status", None, None, None),
            ("hello agent", "message", None, None, "hello agent"),
        ]
        for idx, (text, kind, corr, sid, content) in enumerate(cases, start=1):
            update = {
                "update_id": 2000 + idx,
                "message": {
                    "message_id": idx,
                    "from": {"id": 7},
                    "chat": {"id": 77},
                    "text": text,
                },
            }
            action = parse_telegram_update(update, account_id="personal", namespace="default")
            assert action is not None
            assert action.action == kind
            assert action.correlation_id == corr
            assert action.session_id == sid
            assert action.text == content
            assert action.delivery_id == f"upd:{2000 + idx}"

    @spec(
        given="long text and an alert",
        when="formatted",
        then="chunks fit and alert renders",
    )
    def test_chunk_text_and_format_needs_attention(self) -> None:
        chunks = format_reply_chunks("a" * 10 + "\n" + "b" * 10, max_length=12)
        assert len(chunks) == 2
        assert all(len(c) <= 12 for c in chunks)

        text = format_needs_attention_text(
            OutboundNotification(
                namespace="default",
                session_id="sess-1",
                session_title="Deploy check",
                call_id="inquire-1",
                correlation_id="corr-xyz",
                kind="approval",
                requested_action="run_shell",
                prompt="Run rm -rf /tmp/demo?",
                timestamp="2026-04-01T00:00:00Z",
            )
        )
        assert "sess-1" in text
        assert "run_shell" in text
        assert "corr-xyz" in text
        assert "/approve corr-xyz" in text


# ---------------------------------------------------------------------------
# Configuration parsing & plaintext secret rejection
# ---------------------------------------------------------------------------


class TestBridgeConfig:
    @spec(
        given="shared bridge TOML with env vars",
        when="parsed",
        then="all settings resolve",
    )
    def test_parse_shared_duraagent_toml_with_env_expansion(self) -> None:
        toml_text = """
[service]
host = "127.0.0.1"
port = 9001

[bridge]
host = "127.0.0.1"
port = 9002
service_token_env = "DURA_AGENT_TOKEN"
state_path = "${BRIDGE_STATE_DIR:-/tmp/dura}/bridge.json"

[bridge.webhooks.ops]
namespace = "prod"
signing_secret_env = "OPS_WEBHOOK_SECRET"
outbound_url = "https://hooks.example.com/ops"
allowed_senders = ["ops-bot"]
allowed_sessions = ["sess-1"]

[bridge.telegram.personal]
namespace = "default"
bot_token_env = "TG_BOT_TOKEN"
webhook_secret_env = "TG_WEBHOOK_SECRET"
allowed_user_ids = [12345]
allowed_chat_ids = [12345]
default_chat_id = 12345
polling_enabled = true
"""
        cfg = parse_bridge_toml(
            toml_text,
            base_dir=Path("/tmp"),
            env={
                "OPS_WEBHOOK_SECRET": "wh-secret",
                "TG_BOT_TOKEN": "123:ABC",
                "TG_WEBHOOK_SECRET": "tg-sec",
                "DURA_AGENT_TOKEN": "svc-tok",
            },
        )
        assert cfg.service_url == "http://127.0.0.1:9001"
        assert cfg.host == "127.0.0.1"
        assert cfg.port == 9002
        assert cfg.resolve_service_token({"DURA_AGENT_TOKEN": "svc-tok"}) == "svc-tok"
        assert cfg.state_path == Path("/tmp/dura/bridge.json")
        assert len(cfg.webhooks) == 1
        assert cfg.webhooks[0].channel_id == "ops"
        assert cfg.webhooks[0].namespace == "prod"
        assert cfg.webhooks[0].allowed_senders == ("ops-bot",)
        assert len(cfg.telegram) == 1
        assert cfg.telegram[0].account_id == "personal"
        assert cfg.telegram[0].allowed_user_ids == (12345,)
        assert cfg.telegram[0].polling_enabled is True

    @spec(
        given="bridge TOML with plaintext secrets",
        when="parsed",
        then="config error raises",
    )
    @pytest.mark.parametrize(
        "bad_toml",
        [
            '[bridge.webhooks.ops]\nsigning_secret = "plaintext-secret"\n',
            '[bridge.telegram.personal]\nbot_token = "123:plaintext"\n',
            '[bridge.telegram.personal]\nbot_token_env = "TG"\nwebhook_secret = "plaintext"\n',
            '[bridge]\nservice_token = "plaintext"\n',
        ],
    )
    def test_rejects_plaintext_secrets_in_toml(self, bad_toml: str) -> None:
        with pytest.raises(BridgeConfigError, match="Plaintext secret"):
            parse_bridge_toml(bad_toml, base_dir=Path("/tmp"), env={})

    @spec(
        given="valid and bad bridge TOML",
        when="validating JSON",
        then="exit code matches",
    )
    async def test_cli_bridge_validate_json_output(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        config_path = tmp_path / "duraagent.toml"
        config_path.write_text(
            """
[service]
host = "127.0.0.1"
port = 8765

[bridge]
port = 8766

[bridge.webhooks.ops]
signing_secret_env = "OPS_SECRET"
allowed_senders = ["ops-bot"]
""",
            encoding="utf-8",
        )
        args = parser().parse_args(["bridge", "validate", "--config", str(config_path), "--json"])
        code = await run(args)
        assert code == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is True
        assert payload["webhooks"] == ["ops"]

        bad_path = tmp_path / "bad.toml"
        bad_path.write_text(
            '[bridge.telegram.me]\nbot_token = "hardcoded"\n',
            encoding="utf-8",
        )
        bad_args = parser().parse_args(["bridge", "validate", "--config", str(bad_path), "--json"])
        bad_code = await run(bad_args)
        assert bad_code == 1
        bad_payload = json.loads(capsys.readouterr().out)
        assert bad_payload["ok"] is False
        assert "Plaintext secret" in bad_payload["error"]

    @spec(
        given="Feishu bridge TOML with env-backed credentials and plaintext rejection",
        when="parsed with parse_bridge_toml",
        then="resolve FeishuAccountConfig and reject inline app_secret or verification_token",
    )
    def test_parse_feishu_bridge_toml_and_reject_plaintext_secrets(self) -> None:
        toml_text = """
[bridge.feishu.work]
namespace = "default"
app_id_env = "FEISHU_APP_ID"
app_secret_env = "FEISHU_APP_SECRET"
verification_token_env = "FEISHU_VERIFY_TOKEN"
allowed_open_ids = ["ou_alice"]
allowed_chat_ids = ["oc_chat1"]
default_chat_id = "oc_chat1"
default_session_id = "sess-feishu"
"""
        cfg = parse_bridge_toml(toml_text, base_dir=Path("/tmp"), env={})
        assert len(cfg.feishu) == 1
        acc = cfg.feishu[0]
        assert acc.account_id == "work"
        assert acc.namespace == "default"
        assert acc.allowed_open_ids == ("ou_alice",)
        assert acc.allowed_chat_ids == ("oc_chat1",)
        assert acc.default_chat_id == "oc_chat1"
        assert acc.default_session_id == "sess-feishu"

        for bad in (
            '[bridge.feishu.work]\napp_id_env = "ID"\napp_secret = "plain"\n',
            (
                '[bridge.feishu.work]\napp_id_env = "ID"\napp_secret_env = "SEC"\n'
                'verification_token = "plain"\n'
            ),
        ):
            with pytest.raises(BridgeConfigError, match="Plaintext secret"):
                parse_bridge_toml(bad, base_dir=Path("/tmp"), env={})

    @spec(
        given="Feishu v2 message events and interactive card approval callbacks",
        when="parsed with parse_feishu_event",
        then="produce normalized InboundAction items for commands, text, and card approvals",
    )
    def test_parse_feishu_message_and_card_callback(self) -> None:
        from duraagent.clients.cli.bridge import parse_feishu_event

        msg_event = {
            "schema": "2.0",
            "header": {
                "event_id": "evt-100",
                "event_type": "im.message.receive_v1",
                "token": "verify-tok",
            },
            "event": {
                "sender": {"sender_id": {"open_id": "ou_alice"}},
                "message": {
                    "message_id": "om_1",
                    "chat_id": "oc_chat1",
                    "message_type": "text",
                    "content": json.dumps({"text": "hello feishu"}),
                },
            },
        }
        action = parse_feishu_event(msg_event, account_id="work", namespace="default")
        assert action is not None
        assert action.channel_type == "feishu"
        assert action.action == "message"
        assert action.text == "hello feishu"
        assert action.sender_id == "ou_alice"
        assert action.external_chat_id == "oc_chat1"
        assert action.delivery_id == "feishu:evt-100"

        card_event = {
            "open_id": "ou_alice",
            "open_chat_id": "oc_chat1",
            "token": "verify-tok",
            "action": {
                "value": {"action": "approve", "correlation_id": "corr-99"},
            },
        }
        card_action = parse_feishu_event(card_event, account_id="work", namespace="default")
        assert card_action is not None
        assert card_action.channel_type == "feishu"
        assert card_action.action == "approve"
        assert card_action.correlation_id == "corr-99"
        assert card_action.sender_id == "ou_alice"
        assert card_action.external_chat_id == "oc_chat1"


# ---------------------------------------------------------------------------
# Persistence & namespace isolation
# ---------------------------------------------------------------------------


class TestBridgeStore:
    @spec(
        given="saved bridge state across namespaces",
        when="reloaded",
        then="isolation holds",
    )
    def test_json_store_persists_across_restarts_and_isolates_namespaces(
        self, tmp_path: Path
    ) -> None:
        state_file = tmp_path / "bridge-state.json"
        store1 = JsonFileBridgeStore(state_file)
        store1.set_binding(
            SessionBinding(
                namespace="team-a",
                channel_type="telegram",
                account_id="bot-a",
                external_chat_id="100",
                session_id="sess-a",
            )
        )
        store1.set_binding(
            SessionBinding(
                namespace="team-b",
                channel_type="telegram",
                account_id="bot-b",
                external_chat_id="100",
                session_id="sess-b",
            )
        )
        store1.save_correlation(
            PendingCorrelation(
                correlation_id="corr-1",
                namespace="team-a",
                channel_type="telegram",
                account_id="bot-a",
                external_chat_id="100",
                session_id="sess-a",
                call_id="call-1",
                kind="approval",
                prompt="Approve?",
                requested_action="run_shell",
            )
        )
        assert store1.record_delivery_if_new("team-a", "telegram", "bot-a", "deliv-1") is True
        assert store1.record_delivery_if_new("team-a", "telegram", "bot-a", "deliv-1") is False
        # Same delivery_id in another namespace/account is isolated.
        assert store1.record_delivery_if_new("team-b", "telegram", "bot-b", "deliv-1") is True

        # Re-instantiate from disk (simulated restart).
        store2 = JsonFileBridgeStore(state_file)
        binding_a = store2.get_binding("team-a", "telegram", "bot-a", "100")
        binding_b = store2.get_binding("team-b", "telegram", "bot-b", "100")
        assert binding_a is not None and binding_a.session_id == "sess-a"
        assert binding_b is not None and binding_b.session_id == "sess-b"
        # Replay protection survives restart.
        assert store2.record_delivery_if_new("team-a", "telegram", "bot-a", "deliv-1") is False
        corr = store2.get_correlation("team-a", "corr-1")
        assert corr is not None and corr.call_id == "call-1" and corr.resolved is False

    @spec(
        given="a session already bound to an IM channel",
        when="a second IM channel binds the same session",
        then="the store rejects the second IM binding until the first releases it",
    )
    def test_store_enforces_single_im_binding_per_session(self) -> None:
        store = InMemoryBridgeStore()
        tg = SessionBinding(
            namespace="default",
            channel_type="telegram",
            account_id="personal",
            external_chat_id="100",
            session_id="sess-1",
        )
        store.set_binding(tg)
        # Re-binding the same IM chat is idempotent.
        store.set_binding(tg)

        feishu = SessionBinding(
            namespace="default",
            channel_type="feishu",
            account_id="work",
            external_chat_id="oc_1",
            session_id="sess-1",
        )
        with pytest.raises(ValueError, match="already bound"):
            store.set_binding(feishu)

        # Moving the Telegram chat to another session releases sess-1.
        store.set_binding(
            SessionBinding(
                namespace="default",
                channel_type="telegram",
                account_id="personal",
                external_chat_id="100",
                session_id="sess-2",
            )
        )
        store.set_binding(feishu)
        bound = store.get_binding("default", "feishu", "work", "oc_1")
        assert bound is not None and bound.session_id == "sess-1"


# ---------------------------------------------------------------------------
# Authorization, replay protection, and secret hygiene on ChannelBridge
# ---------------------------------------------------------------------------


class TestBridgeSecurityAndRouting:
    @spec(
        given="a webhook channel",
        when="invalid or replayed",
        then="only valid once mutates",
    )
    async def test_webhook_rejects_bad_signature_unauthorized_sender_and_replay(self) -> None:
        secret = "webhook-secret-value"
        env = {"WH_SECRET": secret}
        session = _make_session(
            "sess-1",
            namespace="ops",
            state="waiting",
            calls=[_make_waiting_approval_call("inquire-1", "shell-1")],
        )
        conn = FakeConnection({"sess-1": session})
        config = BridgeConfig(
            webhooks=(
                WebhookChannelConfig(
                    channel_id="ops",
                    namespace="ops",
                    signing_secret_env="WH_SECRET",
                    allowed_senders=("alice",),
                ),
            )
        )
        store = InMemoryBridgeStore()
        store.save_correlation(
            PendingCorrelation(
                correlation_id="corr-1",
                namespace="ops",
                channel_type="webhook",
                account_id="ops",
                external_chat_id="ops",
                session_id="sess-1",
                call_id="inquire-1",
                kind="approval",
                prompt="Approve?",
                requested_action="run_shell",
            )
        )
        bridge = ChannelBridge(
            connection=cast(Connection, conn),
            config=config,
            store=store,
            env=env,
        )

        now_ts = str(int(time.time()))
        body = json.dumps(
            {
                "action": "approve",
                "correlation_id": "corr-1",
                "sender_id": "alice",
                "delivery_id": "deliv-100",
            }
        ).encode("utf-8")

        # 1. Invalid signature -> 401, no mutation
        res = await bridge.handle_webhook_http(
            "ops",
            body,
            {"X-DuraAgent-Signature": "sha256=deadbeef", "X-DuraAgent-Timestamp": now_ts},
        )
        assert res.http_status == 401
        assert conn.tool_results == []

        # 2. Unauthorized sender with valid signature -> 403, no mutation
        unauth_body = json.dumps(
            {
                "action": "approve",
                "correlation_id": "corr-1",
                "sender_id": "mallory",
                "delivery_id": "deliv-101",
            }
        ).encode("utf-8")
        unauth_sig = compute_hmac_signature(secret, unauth_body)
        res = await bridge.handle_webhook_http(
            "ops",
            unauth_body,
            {"X-DuraAgent-Signature": unauth_sig, "X-DuraAgent-Timestamp": now_ts},
        )
        assert res.http_status == 403
        assert conn.tool_results == []

        # 3. Valid signed approval -> 200, resolves inquiry once
        valid_sig = compute_hmac_signature(secret, body)
        res = await bridge.handle_webhook_http(
            "ops",
            body,
            {"X-DuraAgent-Signature": valid_sig, "X-DuraAgent-Timestamp": now_ts},
        )
        assert res.http_status == 200
        assert res.accepted is True
        assert len(conn.tool_results) == 1
        assert conn.tool_results[0]["call_id"] == "inquire-1"
        assert conn.tool_results[0]["result"] == {"answer": True}

        # 4. Replay same delivery_id -> 409, no duplicate mutation
        res = await bridge.handle_webhook_http(
            "ops",
            body,
            {"X-DuraAgent-Signature": valid_sig, "X-DuraAgent-Timestamp": now_ts},
        )
        assert res.http_status == 409
        assert res.status == "replayed_delivery"
        assert len(conn.tool_results) == 1

    @spec(
        given="a Telegram account",
        when="unauthorized or cross-namespace",
        then="it rejects",
    )
    async def test_telegram_rejects_unauthorized_user_and_cross_namespace_session(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        env = {"TG_TOKEN": "999999:SUPER_SECRET_BOT_TOKEN", "TG_SECRET": "tg-hook-secret"}
        sessions = {
            "sess-a": _make_session("sess-a", namespace="ns-a"),
            "sess-b": _make_session("sess-b", namespace="ns-b"),
        }
        conn = FakeConnection(sessions)
        config = BridgeConfig(
            telegram=(
                TelegramAccountConfig(
                    account_id="acct-a",
                    namespace="ns-a",
                    bot_token_env="TG_TOKEN",
                    webhook_secret_env="TG_SECRET",
                    allowed_user_ids=(1001,),
                    allowed_chat_ids=(2001,),
                ),
            )
        )
        bridge = ChannelBridge(
            connection=cast(Connection, conn),
            config=config,
            env=env,
        )

        with caplog.at_level(logging.DEBUG):
            # Wrong webhook secret -> 401
            res = await bridge.handle_telegram_http(
                "acct-a",
                b"{}",
                {"X-Telegram-Bot-Api-Secret-Token": "wrong"},
            )
            assert res.http_status == 401

            # Unauthorized Telegram user -> 403, no mutation
            unauth_update = {
                "update_id": 1,
                "message": {
                    "from": {"id": 9999},
                    "chat": {"id": 2001},
                    "text": "/bind sess-a",
                },
            }
            res = await bridge.handle_telegram_http(
                "acct-a",
                json.dumps(unauth_update).encode("utf-8"),
                {"X-Telegram-Bot-Api-Secret-Token": "tg-hook-secret"},
            )
            assert res.http_status == 403

            # Authorized user trying to bind cross-namespace session -> 403
            cross_ns_update = {
                "update_id": 2,
                "message": {
                    "from": {"id": 1001},
                    "chat": {"id": 2001},
                    "text": "/bind sess-b",
                },
            }
            res = await bridge.handle_telegram_http(
                "acct-a",
                json.dumps(cross_ns_update).encode("utf-8"),
                {"X-Telegram-Bot-Api-Secret-Token": "tg-hook-secret"},
            )
            assert res.http_status == 403
            assert conn.messages == []

            # Verify bot token never appears in any log record or adapter repr
            adapter = TelegramAdapter(config.telegram[0], env=env)
            assert "SUPER_SECRET_BOT_TOKEN" not in repr(adapter)
            for record in caplog.records:
                assert "SUPER_SECRET_BOT_TOKEN" not in record.getMessage()

    @spec(
        given="a WebhookAdapter with a secret",
        when="repr runs",
        then="the secret is hidden",
    )
    def test_webhook_adapter_repr_does_not_leak_secret(self) -> None:
        cfg = WebhookChannelConfig(
            channel_id="ops",
            signing_secret_env="SECRET_ENV",
        )
        adapter = WebhookAdapter(cfg, env={"SECRET_ENV": "super-secret-value"})
        assert "super-secret-value" not in repr(adapter)

    @spec(
        given="a FeishuAdapter without verification_token_env configured",
        when="verify_payload_token is called",
        then="it fails closed and rejects the payload",
    )
    def test_feishu_verify_payload_token_fails_closed_when_unconfigured(self) -> None:
        from duraagent.clients.cli.bridge import FeishuAccountConfig, FeishuAdapter

        adapter = FeishuAdapter(
            FeishuAccountConfig(
                account_id="work",
                app_id_env="FS_ID",
                app_secret_env="FS_SEC",
                verification_token_env=None,
            ),
            env={"FS_ID": "cli_a", "FS_SEC": "sec"},
        )
        assert adapter.verify_payload_token({"token": "anything"}) is False

    @spec(
        given="a session bound to Telegram",
        when="Feishu attempts to bind or message the same session",
        then="bridge rejects with 409 conflict until Telegram switches away",
    )
    async def test_session_allows_at_most_one_im_binding(self) -> None:
        from duraagent.clients.cli.bridge import FeishuAccountConfig

        env = {
            "TG_TOKEN": "123:TG",
            "TG_SECRET": "tg-sec",
            "FS_ID": "cli_a",
            "FS_SEC": "fs-sec",
            "FS_VER": "fs-ver",
        }
        conn = FakeConnection(
            {
                "sess-1": _make_session("sess-1", namespace="default"),
                "sess-2": _make_session("sess-2", namespace="default"),
            }
        )
        config = BridgeConfig(
            telegram=(
                TelegramAccountConfig(
                    account_id="personal",
                    namespace="default",
                    bot_token_env="TG_TOKEN",
                    webhook_secret_env="TG_SECRET",
                    allowed_user_ids=(1001,),
                    allowed_chat_ids=(2001,),
                ),
            ),
            feishu=(
                FeishuAccountConfig(
                    account_id="work",
                    namespace="default",
                    app_id_env="FS_ID",
                    app_secret_env="FS_SEC",
                    verification_token_env="FS_VER",
                    allowed_open_ids=("ou_alice",),
                    allowed_chat_ids=("oc_1",),
                    default_session_id="sess-1",
                ),
            ),
        )
        bridge = ChannelBridge(connection=cast(Connection, conn), config=config, env=env)

        # 1. Telegram binds sess-1 -> 200
        tg_bind = {
            "update_id": 10,
            "message": {"from": {"id": 1001}, "chat": {"id": 2001}, "text": "/bind sess-1"},
        }
        res = await bridge.handle_telegram_http(
            "personal",
            json.dumps(tg_bind).encode("utf-8"),
            {"X-Telegram-Bot-Api-Secret-Token": "tg-sec"},
        )
        assert res.http_status == 200
        assert res.status == "bound"

        # 2. Feishu tries to /bind sess-1 -> 409 session_already_bound
        fs_bind = {
            "schema": "2.0",
            "header": {
                "event_id": "evt-fs-1",
                "event_type": "im.message.receive_v1",
                "token": "fs-ver",
            },
            "event": {
                "sender": {"sender_id": {"open_id": "ou_alice"}},
                "message": {
                    "message_id": "om_1",
                    "chat_id": "oc_1",
                    "message_type": "text",
                    "content": json.dumps({"text": "/bind sess-1"}),
                },
            },
        }
        status, payload = await bridge.handle_feishu_http(
            "work", json.dumps(fs_bind).encode("utf-8")
        )
        assert status == 409
        assert payload["status"] == "session_already_bound"

        # 3. Feishu sends plain message targeting default_session_id=sess-1 -> 409, no send
        fs_msg = {
            "schema": "2.0",
            "header": {
                "event_id": "evt-fs-2",
                "event_type": "im.message.receive_v1",
                "token": "fs-ver",
            },
            "event": {
                "sender": {"sender_id": {"open_id": "ou_alice"}},
                "message": {
                    "message_id": "om_2",
                    "chat_id": "oc_1",
                    "message_type": "text",
                    "content": json.dumps({"text": "hello from feishu"}),
                },
            },
        }
        status, payload = await bridge.handle_feishu_http(
            "work", json.dumps(fs_msg).encode("utf-8")
        )
        assert status == 409
        assert payload["status"] == "session_already_bound"
        assert conn.messages == []

        # 4. Telegram switches to sess-2 -> releases sess-1
        tg_switch = {
            "update_id": 11,
            "message": {"from": {"id": 1001}, "chat": {"id": 2001}, "text": "/bind sess-2"},
        }
        res = await bridge.handle_telegram_http(
            "personal",
            json.dumps(tg_switch).encode("utf-8"),
            {"X-Telegram-Bot-Api-Secret-Token": "tg-sec"},
        )
        assert res.http_status == 200

        # 5. Now Feishu can bind sess-1 -> 200
        fs_bind_retry = {
            "schema": "2.0",
            "header": {
                "event_id": "evt-fs-3",
                "event_type": "im.message.receive_v1",
                "token": "fs-ver",
            },
            "event": {
                "sender": {"sender_id": {"open_id": "ou_alice"}},
                "message": {
                    "message_id": "om_3",
                    "chat_id": "oc_1",
                    "message_type": "text",
                    "content": json.dumps({"text": "/bind sess-1"}),
                },
            },
        }
        status, payload = await bridge.handle_feishu_http(
            "work", json.dumps(fs_bind_retry).encode("utf-8")
        )
        assert status == 200
        assert payload["status"] == "bound"
