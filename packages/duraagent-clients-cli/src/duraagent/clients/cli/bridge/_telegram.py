"""Telegram Bot channel adapter (webhook, long-polling, and Bot API outbound)."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from aiohttp import ClientError, ClientSession, ClientTimeout

from ._config import TelegramAccountConfig
from ._signature import verify_telegram_secret_token
from ._types import (
    InboundAction,
    InboundActionKind,
    OutboundNotification,
    OutboundReply,
    format_needs_attention_text,
    format_reply_chunks,
    parse_chat_text_action,
)

logger = logging.getLogger(__name__)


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

    return parse_chat_text_action(
        text,
        channel_type="telegram",
        account_id=account_id,
        namespace=namespace,
        delivery_id=delivery_id,
        sender_id=sender_id,
        external_chat_id=chat_id,
    )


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

    @staticmethod
    def _coerce_chat_id(chat_id: int | str) -> int | None:
        try:
            return int(chat_id)
        except ValueError:
            return None

    async def send_notification(
        self,
        notification: OutboundNotification,
        *,
        chat_id: int | str,
        session: ClientSession,
    ) -> bool:
        numeric = self._coerce_chat_id(chat_id)
        if numeric is None:
            return False
        body: dict[str, Any] = {
            "chat_id": numeric,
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
        chat_id: int | str,
        session: ClientSession,
    ) -> bool:
        numeric = self._coerce_chat_id(chat_id)
        if numeric is None:
            return False
        chunks = format_reply_chunks(reply.text)
        if not chunks:
            return False
        delivered = True
        for chunk in chunks:
            result = await self._call_api(
                "sendMessage",
                {"chat_id": numeric, "text": chunk},
                session=session,
            )
            if result is None:
                delivered = False
        return delivered

    async def send_text(
        self,
        chat_id: int | str,
        text: str,
        *,
        session: ClientSession,
    ) -> bool:
        numeric = self._coerce_chat_id(chat_id)
        if numeric is None:
            return False
        result = await self._call_api(
            "sendMessage",
            {"chat_id": numeric, "text": text},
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
