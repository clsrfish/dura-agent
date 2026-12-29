"""Feishu/Lark Bot channel adapter (event callbacks and Open API messaging)."""

from __future__ import annotations

import hmac
import json
import logging
import time
from collections.abc import Mapping
from typing import Any

from aiohttp import ClientError, ClientSession, ClientTimeout

from ._config import FeishuAccountConfig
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


def parse_feishu_event(
    payload: Mapping[str, Any],
    *,
    account_id: str,
    namespace: str,
) -> InboundAction | None:
    """Parse a Feishu/Lark v2 event or interactive card callback into an ``InboundAction``."""
    action_block = payload.get("action")
    if isinstance(action_block, Mapping):
        value = action_block.get("value")
        if isinstance(value, Mapping):
            verb = value.get("action")
            corr_id = value.get("correlation_id")
            sender_id = payload.get("open_id")
            chat_id = payload.get("open_chat_id")
            if (
                verb in {"approve", "deny"}
                and isinstance(corr_id, str)
                and corr_id.strip()
                and isinstance(sender_id, str)
                and sender_id.strip()
                and isinstance(chat_id, str)
                and chat_id.strip()
            ):
                action_kind: InboundActionKind = "approve" if verb == "approve" else "deny"
                delivery_id = str(
                    payload.get("open_message_id")
                    or f"card:{corr_id.strip()}:{action_kind}:{sender_id.strip()}"
                )
                return InboundAction(
                    channel_type="feishu",
                    account_id=account_id,
                    namespace=namespace,
                    delivery_id=f"feishu:{delivery_id}",
                    sender_id=sender_id.strip(),
                    external_chat_id=chat_id.strip(),
                    action=action_kind,
                    correlation_id=corr_id.strip(),
                )
        return None

    header = payload.get("header")
    event = payload.get("event")
    if not isinstance(header, Mapping) or not isinstance(event, Mapping):
        return None
    if header.get("event_type") != "im.message.receive_v1":
        return None

    event_id = header.get("event_id")
    sender = event.get("sender")
    message = event.get("message")
    if (
        not isinstance(event_id, str)
        or not event_id.strip()
        or not isinstance(sender, Mapping)
        or not isinstance(message, Mapping)
    ):
        return None
    sender_ids = sender.get("sender_id")
    if not isinstance(sender_ids, Mapping):
        return None
    open_id = sender_ids.get("open_id")
    chat_id = message.get("chat_id")
    raw_content = message.get("content")
    if (
        not isinstance(open_id, str)
        or not open_id.strip()
        or not isinstance(chat_id, str)
        or not chat_id.strip()
        or not isinstance(raw_content, str)
    ):
        return None

    try:
        parsed_content = json.loads(raw_content)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed_content, Mapping):
        return None
    text = parsed_content.get("text")
    if not isinstance(text, str) or not text.strip():
        return None

    return parse_chat_text_action(
        text,
        channel_type="feishu",
        account_id=account_id,
        namespace=namespace,
        delivery_id=f"feishu:{event_id.strip()}",
        sender_id=open_id.strip(),
        external_chat_id=chat_id.strip(),
    )


class FeishuAdapter:
    """Feishu/Lark Bot channel adapter supporting event callbacks and Open API messaging."""

    def __init__(
        self,
        config: FeishuAccountConfig,
        *,
        env: Mapping[str, str],
    ) -> None:
        self._config = config
        self._env = env
        self._cached_token: str | None = None
        self._token_expires_at: float = 0.0

    @property
    def config(self) -> FeishuAccountConfig:
        return self._config

    def __repr__(self) -> str:
        return (
            f"FeishuAdapter(account_id={self._config.account_id!r}, "
            f"namespace={self._config.namespace!r})"
        )

    def verify_payload_token(self, payload: Mapping[str, Any]) -> bool:
        """Verify inbound Feishu callback token (fail-closed if unconfigured)."""
        if self._config.verification_token_env is None:
            return False
        expected = self._env.get(self._config.verification_token_env, "")
        if not expected:
            return False
        provided = payload.get("token")
        if provided is None and isinstance(payload.get("header"), Mapping):
            provided = payload["header"].get("token")
        if not isinstance(provided, str) or not provided:
            return False
        return hmac.compare_digest(expected, provided)

    def is_sender_allowed(self, open_id: str, chat_id: str) -> bool:
        if not self._config.allowed_open_ids:
            return False
        if open_id not in self._config.allowed_open_ids:
            return False
        return not (self._config.allowed_chat_ids and chat_id not in self._config.allowed_chat_ids)

    def default_outbound_chat_id(self) -> str | None:
        if self._config.default_chat_id is not None:
            return self._config.default_chat_id
        if len(self._config.allowed_chat_ids) == 1:
            return self._config.allowed_chat_ids[0]
        return None

    async def _tenant_access_token(self, *, session: ClientSession) -> str | None:
        now = time.monotonic()
        if self._cached_token is not None and now < self._token_expires_at:
            return self._cached_token
        app_id = self._env.get(self._config.app_id_env, "")
        app_secret = self._env.get(self._config.app_secret_env, "")
        if not app_id or not app_secret:
            logger.error("Feishu credentials missing for account %s", self._config.account_id)
            return None
        url = f"{self._config.api_base_url}/open-apis/auth/v3/tenant_access_token/internal"
        timeout = ClientTimeout(total=self._config.timeout_seconds)
        try:
            async with session.post(
                url,
                json={"app_id": app_id, "app_secret": app_secret},
                timeout=timeout,
            ) as resp:
                if resp.status >= 400:
                    return None
                data = await resp.json()
                if not isinstance(data, dict) or data.get("code") != 0:
                    return None
                token = data.get("tenant_access_token")
                if not isinstance(token, str) or not token:
                    return None
                expire = data.get("expire", 3600)
                ttl = max(60.0, float(expire) - 60.0) if isinstance(expire, int | float) else 3540.0
                self._cached_token = token
                self._token_expires_at = now + ttl
                return token
        except ClientError, TimeoutError, OSError, ValueError:
            logger.warning("Feishu token request failed for account %s", self._config.account_id)
            return None

    async def _send_message(
        self,
        *,
        chat_id: str,
        msg_type: str,
        content: Mapping[str, Any],
        session: ClientSession,
    ) -> bool:
        token = await self._tenant_access_token(session=session)
        if token is None:
            return False
        url = f"{self._config.api_base_url}/open-apis/im/v1/messages?receive_id_type=chat_id"
        timeout = ClientTimeout(total=self._config.timeout_seconds)
        try:
            async with session.post(
                url,
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "receive_id": chat_id,
                    "msg_type": msg_type,
                    "content": json.dumps(content, ensure_ascii=False),
                },
                timeout=timeout,
            ) as resp:
                if resp.status >= 400:
                    return False
                data = await resp.json()
                return isinstance(data, dict) and data.get("code") == 0
        except ClientError, TimeoutError, OSError, ValueError:
            logger.warning("Feishu sendMessage failed for account %s", self._config.account_id)
            return False

    async def send_notification(
        self,
        notification: OutboundNotification,
        *,
        chat_id: str,
        session: ClientSession,
    ) -> bool:
        return await self.send_text(
            chat_id, format_needs_attention_text(notification), session=session
        )

    async def send_reply(
        self,
        reply: OutboundReply,
        *,
        chat_id: str,
        session: ClientSession,
    ) -> bool:
        chunks = format_reply_chunks(reply.text)
        if not chunks:
            return False
        results = [await self.send_text(chat_id, chunk, session=session) for chunk in chunks]
        return all(results)

    async def send_text(
        self,
        chat_id: str,
        text: str,
        *,
        session: ClientSession,
    ) -> bool:
        return await self._send_message(
            chat_id=chat_id,
            msg_type="text",
            content={"text": text},
            session=session,
        )
