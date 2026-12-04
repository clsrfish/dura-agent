"""Generic HMAC-signed Webhook and Telegram Bot channel adapters."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from aiohttp import ClientError, ClientSession, ClientTimeout

from duraagent.services.protocol import Json

from ._config import TelegramAccountConfig, WebhookChannelConfig
from ._signature import (
    DEFAULT_DELIVERY_ID_HEADER,
    DEFAULT_TIMESTAMP_HEADER,
    compute_hmac_signature,
    lookup_header,
    verify_hmac_signature,
    verify_telegram_secret_token,
    verify_timestamp_window,
)
from ._store import CorrelationKind

logger = logging.getLogger(__name__)

type ChannelType = Literal["webhook", "telegram"]
type InboundActionKind = Literal[
    "approve",
    "deny",
    "reply",
    "message",
    "external_event",
    "bind",
    "status",
]

_WEBHOOK_ACTIONS = frozenset(
    {"approve", "deny", "reply", "message", "external_event", "bind", "status"}
)


@dataclass(frozen=True)
class OutboundNotification:
    """Concise outbound Needs-Attention notification payload."""

    namespace: str
    session_id: str
    session_title: str | None
    call_id: str
    correlation_id: str
    kind: CorrelationKind
    requested_action: str
    prompt: str
    timestamp: str


@dataclass(frozen=True)
class OutboundReply:
    """Outbound assistant reply forwarded to a bound external channel."""

    namespace: str
    session_id: str
    session_title: str | None
    text: str
    history_index: int
    timestamp: str


@dataclass(frozen=True)
class InboundAction:
    """Normalized inbound action parsed from a Webhook or Telegram delivery."""

    channel_type: ChannelType
    account_id: str
    namespace: str
    delivery_id: str
    sender_id: str
    external_chat_id: str
    action: InboundActionKind
    correlation_id: str | None = None
    session_id: str | None = None
    call_id: str | None = None
    text: str | None = None
    answer: Json = None
    event_name: str | None = None
    event_value: Json = None
    callback_query_id: str | None = None


def format_needs_attention_text(notification: OutboundNotification) -> str:
    """Format a concise plain-text Needs-Attention alert."""
    header = (
        f"[Approval Needed] Session: {notification.session_id}"
        if notification.kind == "approval"
        else f"[Inquiry] Session: {notification.session_id}"
    )
    lines = [header]
    if notification.session_title:
        lines.append(f"Title: {notification.session_title}")
    lines.append(f"Action: {notification.requested_action}")
    if notification.prompt and notification.prompt != notification.requested_action:
        lines.append(f"Prompt: {notification.prompt}")
    lines.append(f"Correlation: {notification.correlation_id}")
    if notification.kind == "approval":
        lines.append(
            f"Reply with /approve {notification.correlation_id} "
            f"or /deny {notification.correlation_id}"
        )
    else:
        lines.append(f"Reply with /reply {notification.correlation_id} <answer>")
    return "\n".join(lines)


def build_approval_reply_markup(correlation_id: str) -> dict[str, Any]:
    """Build Telegram inline keyboard markup for one-tap Approve / Deny."""
    return {
        "inline_keyboard": [
            [
                {"text": "Approve", "callback_data": f"approve:{correlation_id}"},
                {"text": "Deny", "callback_data": f"deny:{correlation_id}"},
            ]
        ]
    }


def format_reply_chunks(text: str, *, max_length: int = 4096) -> list[str]:
    """Split long plain-text replies into Telegram-safe message chunks."""
    if max_length < 1:
        raise ValueError("max_length must be >= 1")
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_length:
        return [cleaned]
    chunks: list[str] = []
    remaining = cleaned
    while remaining:
        if len(remaining) <= max_length:
            chunks.append(remaining)
            break
        split_at = remaining.rfind("\n", 0, max_length)
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, max_length)
        if split_at <= 0:
            split_at = max_length
        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()
    return [chunk for chunk in chunks if chunk]


def parse_telegram_update(
    update: Mapping[str, Any],
    *,
    account_id: str,
    namespace: str,
) -> InboundAction | None:
    """Parse a Telegram Bot API ``Update`` object into a normalized ``InboundAction``."""
    update_id = update.get("update_id")

    callback = update.get("callback_query")
    if isinstance(callback, Mapping):
        callback_id = callback.get("id")
        sender = callback.get("from")
        message = callback.get("message")
        data = callback.get("data")
        if (
            not isinstance(callback_id, str)
            or not callback_id.strip()
            or not isinstance(sender, Mapping)
            or type(sender.get("id")) is not int
            or not isinstance(message, Mapping)
            or not isinstance(message.get("chat"), Mapping)
            or type(message["chat"].get("id")) is not int
            or not isinstance(data, str)
        ):
            return None
        verb, sep, corr_id = data.strip().partition(":")
        if not sep or verb not in {"approve", "deny"} or not corr_id.strip():
            return None
        action_kind: InboundActionKind = "approve" if verb == "approve" else "deny"
        return InboundAction(
            channel_type="telegram",
            account_id=account_id,
            namespace=namespace,
            delivery_id=f"cb:{callback_id.strip()}",
            sender_id=str(sender["id"]),
            external_chat_id=str(message["chat"]["id"]),
            action=action_kind,
            correlation_id=corr_id.strip(),
            callback_query_id=callback_id.strip(),
        )

    message = update.get("message")
    if not isinstance(message, Mapping):
        return None
    sender = message.get("from")
    chat = message.get("chat")
    text = message.get("text")
    if (
        not isinstance(sender, Mapping)
        or type(sender.get("id")) is not int
        or not isinstance(chat, Mapping)
        or type(chat.get("id")) is not int
        or not isinstance(text, str)
        or not text.strip()
    ):
        return None

    chat_id = str(chat["id"])
    sender_id = str(sender["id"])
    if type(update_id) is int:
        delivery_id = f"upd:{update_id}"
    elif type(message.get("message_id")) is int:
        delivery_id = f"msg:{chat_id}:{message['message_id']}"
    else:
        return None

    stripped = text.strip()
    if stripped.startswith("/"):
        parts = stripped.split(maxsplit=2)
        command = parts[0].split("@", 1)[0].lower()
        if command in {"/approve", "/deny"} and len(parts) >= 2:
            action_kind = "approve" if command == "/approve" else "deny"
            return InboundAction(
                channel_type="telegram",
                account_id=account_id,
                namespace=namespace,
                delivery_id=delivery_id,
                sender_id=sender_id,
                external_chat_id=chat_id,
                action=action_kind,
                correlation_id=parts[1].strip(),
            )
        if command == "/reply" and len(parts) >= 3:
            return InboundAction(
                channel_type="telegram",
                account_id=account_id,
                namespace=namespace,
                delivery_id=delivery_id,
                sender_id=sender_id,
                external_chat_id=chat_id,
                action="reply",
                correlation_id=parts[1].strip(),
                text=parts[2].strip(),
                answer=parts[2].strip(),
            )
        if command == "/bind" and len(parts) >= 2:
            return InboundAction(
                channel_type="telegram",
                account_id=account_id,
                namespace=namespace,
                delivery_id=delivery_id,
                sender_id=sender_id,
                external_chat_id=chat_id,
                action="bind",
                session_id=parts[1].strip(),
            )
        if command == "/status":
            return InboundAction(
                channel_type="telegram",
                account_id=account_id,
                namespace=namespace,
                delivery_id=delivery_id,
                sender_id=sender_id,
                external_chat_id=chat_id,
                action="status",
                session_id=parts[1].strip() if len(parts) >= 2 else None,
            )

    return InboundAction(
        channel_type="telegram",
        account_id=account_id,
        namespace=namespace,
        delivery_id=delivery_id,
        sender_id=sender_id,
        external_chat_id=chat_id,
        action="message",
        text=stripped,
    )


class WebhookAdapter:
    """Adapter for generic HMAC-signed outbound/inbound Webhook channels."""

    def __init__(
        self,
        config: WebhookChannelConfig,
        *,
        env: Mapping[str, str],
    ) -> None:
        self._config = config
        self._env = env

    @property
    def config(self) -> WebhookChannelConfig:
        return self._config

    def __repr__(self) -> str:
        return (
            f"WebhookAdapter(channel_id={self._config.channel_id!r}, "
            f"namespace={self._config.namespace!r})"
        )

    def _secret(self) -> str:
        return self._config.resolve_signing_secret(self._env)

    def verify_and_parse_inbound(
        self,
        raw_body: bytes,
        headers: Mapping[str, str],
        *,
        now: float | None = None,
    ) -> tuple[InboundAction | None, str | None, int]:
        """Verify HMAC signature, optional timestamp skew, sender auth, and parse payload."""
        secret = self._env.get(self._config.signing_secret_env, "")
        if not verify_hmac_signature(
            secret=secret,
            payload=raw_body,
            headers=headers,
            signature_header=self._config.signature_header,
        ):
            return None, "invalid_signature", 401

        ts_header = lookup_header(headers, DEFAULT_TIMESTAMP_HEADER)
        if not verify_timestamp_window(
            ts_header,
            now=time.time() if now is None else now,
            max_skew_seconds=self._config.max_timestamp_skew_seconds,
        ):
            return None, "stale_timestamp", 401

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, "invalid_payload", 400
        if not isinstance(payload, dict):
            return None, "invalid_payload", 400

        raw_action = payload.get("action")
        if not isinstance(raw_action, str) or raw_action not in _WEBHOOK_ACTIONS:
            return None, "invalid_action", 400
        action_kind: InboundActionKind = raw_action  # type: ignore[assignment]

        sender = payload.get("sender_id") or payload.get("sender")
        if not isinstance(sender, str) or not sender.strip():
            return None, "missing_sender", 400
        sender_id = sender.strip()
        if not self._config.allowed_senders or sender_id not in self._config.allowed_senders:
            return None, "unauthorized_sender", 403

        delivery_id = (
            lookup_header(headers, DEFAULT_DELIVERY_ID_HEADER)
            or payload.get("delivery_id")
            or payload.get("callback_id")
            or payload.get("id")
        )
        if not isinstance(delivery_id, str) or not delivery_id.strip():
            return None, "missing_delivery_id", 400

        chat_raw = payload.get("chat_id") or payload.get("channel_id") or sender_id
        external_chat_id = str(chat_raw).strip()

        correlation_id = payload.get("correlation_id")
        if correlation_id is not None and not isinstance(correlation_id, str):
            return None, "invalid_payload", 400
        session_id = payload.get("session_id")
        if session_id is not None and not isinstance(session_id, str):
            return None, "invalid_payload", 400
        call_id = payload.get("call_id")
        if call_id is not None and not isinstance(call_id, str):
            return None, "invalid_payload", 400
        text = payload.get("text")
        if text is None and isinstance(payload.get("content"), str):
            text = payload["content"]
        if text is not None and not isinstance(text, str):
            return None, "invalid_payload", 400

        answer = payload.get("answer")
        if answer is None and text is not None and action_kind == "reply":
            answer = text

        event_name = payload.get("name")
        if event_name is not None and not isinstance(event_name, str):
            return None, "invalid_payload", 400

        return (
            InboundAction(
                channel_type="webhook",
                account_id=self._config.channel_id,
                namespace=self._config.namespace,
                delivery_id=delivery_id.strip(),
                sender_id=sender_id,
                external_chat_id=external_chat_id,
                action=action_kind,
                correlation_id=correlation_id.strip() if correlation_id else None,
                session_id=session_id.strip() if session_id else None,
                call_id=call_id.strip() if call_id else None,
                text=text,
                answer=answer,
                event_name=event_name.strip() if event_name else None,
                event_value=payload.get("value"),
            ),
            None,
            200,
        )

    async def _post_signed(
        self,
        payload: Mapping[str, Any],
        *,
        session: ClientSession,
        delivery_id: str,
    ) -> bool:
        if not self._config.outbound_url:
            return False
        secret = self._secret()
        body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        signature = compute_hmac_signature(secret, body)
        headers = {
            "Content-Type": "application/json",
            self._config.signature_header: signature,
            DEFAULT_TIMESTAMP_HEADER: str(int(time.time())),
            DEFAULT_DELIVERY_ID_HEADER: delivery_id,
        }
        timeout = ClientTimeout(total=self._config.timeout_seconds)
        try:
            async with session.post(
                self._config.outbound_url,
                data=body,
                headers=headers,
                timeout=timeout,
            ) as response:
                if 200 <= response.status < 300:
                    return True
                logger.warning(
                    "Webhook outbound delivery failed channel=%s status=%d",
                    self._config.channel_id,
                    response.status,
                )
                return False
        except (ClientError, TimeoutError, OSError) as error:
            logger.warning(
                "Webhook outbound delivery error channel=%s error=%s",
                self._config.channel_id,
                type(error).__name__,
            )
            return False

    async def send_notification(
        self,
        notification: OutboundNotification,
        *,
        session: ClientSession,
        delivery_id: str,
    ) -> bool:
        payload = {
            "event_type": "needs_attention",
            "channel_id": self._config.channel_id,
            "namespace": notification.namespace,
            "session_id": notification.session_id,
            "session_title": notification.session_title,
            "call_id": notification.call_id,
            "correlation_id": notification.correlation_id,
            "kind": notification.kind,
            "requested_action": notification.requested_action,
            "prompt": notification.prompt,
            "text": format_needs_attention_text(notification),
            "timestamp": notification.timestamp,
        }
        return await self._post_signed(payload, session=session, delivery_id=delivery_id)

    async def send_reply(
        self,
        reply: OutboundReply,
        *,
        session: ClientSession,
        delivery_id: str,
    ) -> bool:
        payload = {
            "event_type": "assistant_reply",
            "channel_id": self._config.channel_id,
            "namespace": reply.namespace,
            "session_id": reply.session_id,
            "session_title": reply.session_title,
            "text": reply.text,
            "history_index": reply.history_index,
            "timestamp": reply.timestamp,
        }
        return await self._post_signed(payload, session=session, delivery_id=delivery_id)


class TelegramAdapter:
    """Adapter for a single Telegram Bot account (webhook + long-polling + outbound API)."""

    def __init__(
        self,
        config: TelegramAccountConfig,
        *,
        env: Mapping[str, str],
    ) -> None:
        self._config = config
        self._env = env

    @property
    def config(self) -> TelegramAccountConfig:
        return self._config

    def __repr__(self) -> str:
        return (
            f"TelegramAdapter(account_id={self._config.account_id!r}, "
            f"namespace={self._config.namespace!r})"
        )

    def _bot_token(self) -> str:
        return self._config.resolve_bot_token(self._env)

    def verify_webhook_secret(self, headers: Mapping[str, str]) -> bool:
        """Verify inbound Telegram webhook secret token (fail-closed if unconfigured)."""
        if self._config.webhook_secret_env is None:
            return False
        secret = self._env.get(self._config.webhook_secret_env, "")
        return verify_telegram_secret_token(secret=secret, headers=headers)

    def is_authorized(self, *, sender_id: str, external_chat_id: str) -> bool:
        """Check whether a Telegram sender and chat are explicitly authorized (fail-closed)."""
        if not self._config.allowed_user_ids:
            return False
        try:
            uid = int(sender_id)
            cid = int(external_chat_id)
        except ValueError:
            return False
        if uid not in self._config.allowed_user_ids:
            return False
        return not (self._config.allowed_chat_ids and cid not in self._config.allowed_chat_ids)

    def default_outbound_chat_id(self) -> int | None:
        if self._config.default_chat_id is not None:
            return self._config.default_chat_id
        if self._config.allowed_chat_ids:
            return self._config.allowed_chat_ids[0]
        return None

    async def _call_api(
        self,
        method: str,
        payload: Mapping[str, Any],
        *,
        session: ClientSession,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any] | None:
        token = self._bot_token()
        url = f"{self._config.api_base_url}/bot{token}/{method}"
        timeout = ClientTimeout(
            total=self._config.timeout_seconds if timeout_seconds is None else timeout_seconds
        )
        try:
            async with session.post(url, json=payload, timeout=timeout) as response:
                if response.status != 200:
                    logger.warning(
                        "Telegram API error account=%s method=%s status=%d",
                        self._config.account_id,
                        method,
                        response.status,
                    )
                    return None
                data = await response.json()
                if not isinstance(data, dict) or not data.get("ok"):
                    logger.warning(
                        "Telegram API returned ok=false account=%s method=%s",
                        self._config.account_id,
                        method,
                    )
                    return None
                return data
        except (ClientError, TimeoutError, OSError, ValueError) as error:
            # Never log the request URL because it contains the bot token.
            logger.warning(
                "Telegram API request failed account=%s method=%s error=%s",
                self._config.account_id,
                method,
                type(error).__name__,
            )
            return None

    async def send_notification(
        self,
        notification: OutboundNotification,
        *,
        chat_id: int,
        session: ClientSession,
    ) -> bool:
        body: dict[str, Any] = {
            "chat_id": chat_id,
            "text": format_needs_attention_text(notification),
        }
        if notification.kind == "approval":
            body["reply_markup"] = build_approval_reply_markup(notification.correlation_id)
        result = await self._call_api("sendMessage", body, session=session)
        return result is not None

    async def send_reply(
        self,
        reply: OutboundReply,
        *,
        chat_id: int,
        session: ClientSession,
    ) -> bool:
        chunks = format_reply_chunks(reply.text)
        if not chunks:
            return False
        delivered = True
        for chunk in chunks:
            result = await self._call_api(
                "sendMessage",
                {"chat_id": chat_id, "text": chunk},
                session=session,
            )
            if result is None:
                delivered = False
        return delivered

    async def send_text(
        self,
        chat_id: int,
        text: str,
        *,
        session: ClientSession,
    ) -> bool:
        result = await self._call_api(
            "sendMessage",
            {"chat_id": chat_id, "text": text},
            session=session,
        )
        return result is not None

    async def answer_callback_query(
        self,
        callback_query_id: str,
        text: str,
        *,
        session: ClientSession,
    ) -> bool:
        result = await self._call_api(
            "answerCallbackQuery",
            {"callback_query_id": callback_query_id, "text": text},
            session=session,
        )
        return result is not None

    async def get_updates(
        self,
        *,
        offset: int | None,
        timeout: int,
        session: ClientSession,
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {"timeout": timeout}
        if offset is not None:
            payload["offset"] = offset
        result = await self._call_api(
            "getUpdates",
            payload,
            session=session,
            timeout_seconds=max(self._config.timeout_seconds, float(timeout) + 5.0),
        )
        if result is None:
            return []
        updates = result.get("result")
        if not isinstance(updates, list):
            return []
        return [item for item in updates if isinstance(item, dict)]
