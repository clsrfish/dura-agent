"""Generic HMAC-signed Webhook channel adapter."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping
from typing import Any, get_args

from aiohttp import ClientError, ClientSession, ClientTimeout

from ._config import WebhookChannelConfig
from ._signature import (
    DEFAULT_DELIVERY_ID_HEADER,
    DEFAULT_TIMESTAMP_HEADER,
    compute_hmac_signature,
    lookup_header,
    verify_hmac_signature,
    verify_timestamp_window,
)
from ._types import (
    InboundAction,
    InboundActionKind,
    OutboundNotification,
    OutboundReply,
    format_needs_attention_text,
)

logger = logging.getLogger(__name__)

_WEBHOOK_ACTIONS = frozenset(get_args(InboundActionKind.__value__))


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
        except UnicodeDecodeError, json.JSONDecodeError:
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
