"""External channel bridge orchestrator connecting Webhook/Telegram adapters to Service APIs."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

from aiohttp import ClientSession, web

from duraagent.services.protocol import (
    CallResource,
    Json,
    RequestError,
    RuntimeObservationItem,
    SessionResource,
)

from .._format import unwrap_codec_value
from ..transport import Connection
from ._config import BridgeConfig
from ._feishu import FeishuAdapter, parse_feishu_event
from ._store import (
    IM_CHANNEL_TYPES,
    BridgeStore,
    CorrelationKind,
    InMemoryBridgeStore,
    PendingCorrelation,
    SessionBinding,
)
from ._telegram import TelegramAdapter, parse_telegram_update
from ._types import (
    ChannelType,
    InboundAction,
    OutboundNotification,
    OutboundReply,
)
from ._webhook import WebhookAdapter

logger = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _session_namespace(metadata: Mapping[str, Json]) -> str:
    raw = metadata.get("namespace")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return "default"


def _session_title(metadata: Mapping[str, Json]) -> str | None:
    raw = metadata.get("title")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _unpack_event(event: Mapping[str, Json]) -> tuple[str | None, Mapping[str, Json]]:
    """Unpack either a wire-encoded Event (``{version, record: {type, fields}}``) or flat dict."""
    record = event.get("record")
    if isinstance(record, Mapping):
        event_type = record.get("type")
        fields = record.get("fields")
        if isinstance(fields, Mapping):
            return (event_type if isinstance(event_type, str) else None), fields
    raw_type = event.get("type")
    return (raw_type if isinstance(raw_type, str) else None), event


def _summarize_waiting_call(
    call: CallResource,
    all_calls: list[CallResource],
) -> tuple[CorrelationKind, str, str]:
    """Extract (kind, requested_action, prompt) from a waiting tool call."""
    _, request = _unpack_event(call["request"])
    tool_name = str(request.get("name", "unknown"))
    arguments = unwrap_codec_value(request.get("arguments"))
    prompt = ""
    if isinstance(arguments, dict):
        raw_prompt = arguments.get("prompt")
        if isinstance(raw_prompt, str):
            prompt = raw_prompt

    parent_call_id = request.get("parent_call_id")
    if isinstance(parent_call_id, str) and parent_call_id:
        parent = next((item for item in all_calls if item["call_id"] == parent_call_id), None)
        if parent is not None:
            _, parent_req = _unpack_event(parent["request"])
            parent_name = str(parent_req.get("name", tool_name))
            parent_args = unwrap_codec_value(parent_req.get("arguments"))
            args_summary = (
                json.dumps(parent_args, sort_keys=True) if isinstance(parent_args, dict) else ""
            )
            if len(args_summary) > 200:
                args_summary = args_summary[:197] + "..."
            requested_action = f"{parent_name}({args_summary})" if args_summary else parent_name
            return "approval", requested_action, prompt or f"Approve {requested_action}?"

    lower_prompt = prompt.lower()
    if tool_name == "inquire" and (
        "json boolean: true or false" in lower_prompt or "allow tool" in lower_prompt
    ):
        return "approval", prompt or tool_name, prompt or tool_name

    requested_action = prompt or f"{tool_name}({json.dumps(arguments, sort_keys=True)})"
    return "inquiry", requested_action, prompt or requested_action


@dataclass(frozen=True)
class BridgeActionResult:
    """Observable outcome of processing one inbound channel delivery."""

    accepted: bool
    status: str
    http_status: int
    detail: str
    session_id: str | None = None
    call_id: str | None = None
    event_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": self.accepted,
            "status": self.status,
            "detail": self.detail,
        }
        if self.session_id is not None:
            payload["session_id"] = self.session_id
        if self.call_id is not None:
            payload["call_id"] = self.call_id
        if self.event_id is not None:
            payload["event_id"] = self.event_id
        return payload


class ChannelBridge:
    """Stateless-process, store-backed bridge between DuraAgent Service and external channels."""

    def __init__(
        self,
        *,
        connection: Connection,
        config: BridgeConfig,
        store: BridgeStore | None = None,
        env: Mapping[str, str] | None = None,
        http_session: ClientSession | None = None,
    ) -> None:
        self._connection = connection
        self._config = config
        self._store: BridgeStore = store if store is not None else InMemoryBridgeStore()
        self._env = os.environ if env is None else env
        self._external_http_session = http_session
        self._owned_http_session: ClientSession | None = None
        self._webhooks: dict[str, WebhookAdapter] = {
            item.channel_id: WebhookAdapter(item, env=self._env) for item in config.webhooks
        }
        self._telegram: dict[str, TelegramAdapter] = {
            item.account_id: TelegramAdapter(item, env=self._env) for item in config.telegram
        }
        self._feishu: dict[str, FeishuAdapter] = {
            item.account_id: FeishuAdapter(item, env=self._env) for item in config.feishu
        }

    @property
    def store(self) -> BridgeStore:
        return self._store

    @property
    def config(self) -> BridgeConfig:
        return self._config

    async def _http(self) -> ClientSession:
        if self._external_http_session is not None:
            return self._external_http_session
        if self._owned_http_session is None or self._owned_http_session.closed:
            self._owned_http_session = ClientSession()
        return self._owned_http_session

    async def close(self) -> None:
        if self._owned_http_session is not None and not self._owned_http_session.closed:
            await self._owned_http_session.close()
            self._owned_http_session = None

    def _session_allowed(
        self,
        session_id: str,
        metadata: Mapping[str, Json],
        *,
        namespace: str,
        allowed_sessions: tuple[str, ...],
    ) -> bool:
        if _session_namespace(metadata) != namespace:
            return False
        return not (allowed_sessions and session_id not in allowed_sessions)

    def _account_policy(
        self,
        channel_type: str,
        account_id: str,
    ) -> tuple[str, tuple[str, ...], str | None] | None:
        registry: Mapping[str, WebhookAdapter | TelegramAdapter | FeishuAdapter] | None = {
            "webhook": self._webhooks,
            "telegram": self._telegram,
            "feishu": self._feishu,
        }.get(channel_type)
        adapter = registry.get(account_id) if registry is not None else None
        if adapter is None:
            return None
        return (
            adapter.config.namespace,
            adapter.config.allowed_sessions,
            adapter.config.default_session_id,
        )

    async def sync_sessions(self) -> int:
        """Scan current Service sessions and notify for any needing attention."""
        summaries = await self._connection.sessions()
        notified = 0
        for summary in summaries:
            if summary["needs_attention"] or summary["waiting_call_count"] > 0:
                notified += await self.notify_session_needs_attention(summary["session_id"])
        return notified

    async def handle_observation(self, item: RuntimeObservationItem) -> None:
        """React to a live Runtime observation from ``/v1/events``."""
        summary = item["summary"]
        session_id = item["session_id"]
        if summary["needs_attention"] or summary["waiting_call_count"] > 0:
            await self.notify_session_needs_attention(session_id)
        elif summary["execution_state"] == "idle":
            await self.forward_session_replies(session_id)

    async def notify_session_needs_attention(self, session_id: str) -> int:
        """Inspect waiting calls in a Session and send outbound Needs-Attention notifications."""
        try:
            snapshot = await self._connection.status(session_id=session_id)
        except RequestError:
            return 0

        namespace = _session_namespace(snapshot["metadata"])
        title = _session_title(snapshot["metadata"])
        calls = snapshot["calls"]
        waiting_calls = [call for call in calls if call["awaiting_external_result"]]
        if not waiting_calls:
            return 0

        delivered_count = 0
        http_session = await self._http()

        for call in waiting_calls:
            call_id = call["call_id"]
            if self._store.find_correlation_for_call(namespace, session_id, call_id) is not None:
                continue

            kind, requested_action, prompt = _summarize_waiting_call(call, calls)
            correlation_id = f"corr_{uuid.uuid4().hex[:12]}"
            notification = OutboundNotification(
                namespace=namespace,
                session_id=session_id,
                session_title=title,
                call_id=call_id,
                correlation_id=correlation_id,
                kind=kind,
                requested_action=requested_action,
                prompt=prompt,
                timestamp=_utc_now(),
            )

            targets_sent = 0
            primary_channel_type = "webhook"
            primary_account_id = ""
            primary_chat_id = ""

            # 1. Deliver to matching Webhook channels in this namespace.
            for adapter in self._webhooks.values():
                cfg = adapter.config
                if not cfg.outbound_url:
                    continue
                if not self._session_allowed(
                    session_id,
                    snapshot["metadata"],
                    namespace=cfg.namespace,
                    allowed_sessions=cfg.allowed_sessions,
                ):
                    continue
                ok = await adapter.send_notification(
                    notification,
                    session=http_session,
                    delivery_id=f"out:{correlation_id}:{cfg.channel_id}",
                )
                if ok:
                    if targets_sent == 0:
                        primary_channel_type = "webhook"
                        primary_account_id = cfg.channel_id
                        primary_chat_id = cfg.channel_id
                    if (
                        self._store.get_binding(
                            namespace, "webhook", cfg.channel_id, cfg.channel_id
                        )
                        is None
                    ):
                        self._store.set_binding(
                            SessionBinding(
                                namespace=namespace,
                                channel_type="webhook",
                                account_id=cfg.channel_id,
                                external_chat_id=cfg.channel_id,
                                session_id=session_id,
                            )
                        )
                    targets_sent += 1

            # 2. Deliver to at most one IM channel (Telegram or Feishu) per Session.
            session_bindings = self._store.bindings_for_session(namespace, session_id)
            bound_im = next(
                (b for b in session_bindings if b.channel_type in IM_CHANNEL_TYPES),
                None,
            )
            for im_type, im_adapter in self._im_adapters():
                cfg = im_adapter.config
                if bound_im is not None and (
                    bound_im.channel_type != im_type or bound_im.account_id != cfg.account_id
                ):
                    continue
                if not self._session_allowed(
                    session_id,
                    snapshot["metadata"],
                    namespace=cfg.namespace,
                    allowed_sessions=cfg.allowed_sessions,
                ):
                    continue
                target_chat_id = (
                    bound_im.external_chat_id
                    if bound_im is not None
                    else (
                        str(default_chat)
                        if (default_chat := im_adapter.default_outbound_chat_id()) is not None
                        else None
                    )
                )
                if target_chat_id is None:
                    continue
                ok = await im_adapter.send_notification(
                    notification,
                    chat_id=target_chat_id,
                    session=http_session,
                )
                if ok:
                    if targets_sent == 0:
                        primary_channel_type = im_type
                        primary_account_id = cfg.account_id
                        primary_chat_id = target_chat_id
                    existing = self._store.get_binding(
                        namespace, im_type, cfg.account_id, target_chat_id
                    )
                    if existing is None or existing.session_id != session_id:
                        bound_im = SessionBinding(
                            namespace=namespace,
                            channel_type=im_type,
                            account_id=cfg.account_id,
                            external_chat_id=target_chat_id,
                            session_id=session_id,
                        )
                        self._store.set_binding(bound_im)
                    else:
                        bound_im = existing
                    targets_sent += 1
                    break

            if targets_sent > 0:
                self._store.save_correlation(
                    PendingCorrelation(
                        correlation_id=correlation_id,
                        namespace=namespace,
                        session_id=session_id,
                        call_id=call_id,
                        kind=kind,
                        channel_type=primary_channel_type,
                        account_id=primary_account_id,
                        external_chat_id=primary_chat_id,
                        prompt=prompt,
                        requested_action=requested_action,
                    )
                )
                delivered_count += 1

        return delivered_count

    async def forward_session_replies(self, session_id: str) -> int:
        """Forward newly recorded assistant replies for a Session to its bound channels."""
        try:
            snapshot = await self._connection.status(session_id=session_id)
        except RequestError:
            return 0
        namespace = _session_namespace(snapshot["metadata"])
        bindings = self._store.bindings_for_session(namespace, session_id)
        if not bindings:
            return 0
        try:
            history = await self._connection.history(session_id=session_id)
        except RequestError:
            return 0
        if not history:
            return 0

        title = _session_title(snapshot["metadata"])
        http_session = await self._http()
        forwarded = 0

        for binding in bindings:
            new_replies: list[tuple[int, str]] = []
            max_index = binding.last_history_index
            for item in history:
                idx = item["index"]
                if idx <= binding.last_history_index:
                    continue
                max_index = max(max_index, idx)
                event_type, fields = _unpack_event(item["event"])
                if event_type in {"ModelResultEvent", "model_result"}:
                    text = fields.get("content") or fields.get("text")
                    if isinstance(text, str) and text.strip():
                        new_replies.append((idx, text.strip()))

            if not new_replies:
                if max_index > binding.last_history_index:
                    self._store.set_binding(replace(binding, last_history_index=max_index))
                continue

            if binding.channel_type == "webhook":
                adapter = self._webhooks.get(binding.account_id)
                if (
                    adapter is None
                    or not adapter.config.forward_replies
                    or not adapter.config.outbound_url
                ):
                    continue
                for idx, text in new_replies:
                    ok = await adapter.send_reply(
                        OutboundReply(
                            namespace=namespace,
                            session_id=session_id,
                            session_title=title,
                            text=text,
                            history_index=idx,
                            timestamp=_utc_now(),
                        ),
                        session=http_session,
                        delivery_id=f"reply:{session_id}:{idx}:{binding.account_id}",
                    )
                    if ok:
                        forwarded += 1
                self._store.set_binding(replace(binding, last_history_index=max_index))
            elif binding.channel_type in IM_CHANNEL_TYPES:
                im_adapter = self._im_adapter(binding.channel_type, binding.account_id)
                if im_adapter is None or not im_adapter.config.forward_replies:
                    continue
                for idx, text in new_replies:
                    ok = await im_adapter.send_reply(
                        OutboundReply(
                            namespace=namespace,
                            session_id=session_id,
                            session_title=title,
                            text=text,
                            history_index=idx,
                            timestamp=_utc_now(),
                        ),
                        chat_id=binding.external_chat_id,
                        session=http_session,
                    )
                    if ok:
                        forwarded += 1
                self._store.set_binding(replace(binding, last_history_index=max_index))
        return forwarded

    async def handle_inbound_action(self, action: InboundAction) -> BridgeActionResult:
        """Authorize, deduplicate, and apply a normalized inbound channel action."""
        policy = self._account_policy(action.channel_type, action.account_id)
        if policy is None:
            return BridgeActionResult(
                accepted=False,
                status="unknown_channel",
                http_status=404,
                detail=f"Unknown {action.channel_type} account: {action.account_id}",
            )
        namespace, allowed_sessions, default_session_id = policy
        if namespace != action.namespace:
            return BridgeActionResult(
                accepted=False,
                status="unauthorized_namespace",
                http_status=403,
                detail="Channel namespace mismatch",
            )

        # Idempotent delivery / replay protection BEFORE mutating any Session state.
        if not self._store.record_delivery_if_new(
            namespace,
            action.channel_type,
            action.account_id,
            action.delivery_id,
        ):
            return BridgeActionResult(
                accepted=False,
                status="replayed_delivery",
                http_status=409,
                detail=f"Duplicate or replayed delivery_id: {action.delivery_id}",
            )

        if action.action in {"approve", "deny"}:
            return await self._handle_decision(
                action,
                approved=(action.action == "approve"),
                namespace=namespace,
                allowed_sessions=allowed_sessions,
            )

        if action.action == "reply":
            return await self._handle_reply(
                action,
                namespace=namespace,
                allowed_sessions=allowed_sessions,
            )

        if action.action == "bind":
            return await self._handle_bind(
                action,
                namespace=namespace,
                allowed_sessions=allowed_sessions,
            )

        if action.action == "status":
            return await self._handle_status(
                action,
                namespace=namespace,
                allowed_sessions=allowed_sessions,
                default_session_id=default_session_id,
            )

        if action.action == "external_event":
            return await self._handle_external_event(
                action,
                namespace=namespace,
                allowed_sessions=allowed_sessions,
                default_session_id=default_session_id,
            )

        if action.action == "message":
            return await self._handle_message(
                action,
                namespace=namespace,
                allowed_sessions=allowed_sessions,
                default_session_id=default_session_id,
            )

        return BridgeActionResult(
            accepted=False,
            status="invalid_action",
            http_status=400,
            detail=f"Unsupported action: {action.action}",
        )

    async def _verify_target_session(
        self,
        session_id: str,
        *,
        namespace: str,
        allowed_sessions: tuple[str, ...],
    ) -> tuple[SessionResource | None, BridgeActionResult | None]:
        try:
            snapshot = await self._connection.status(session_id=session_id)
        except RequestError as error:
            status = 404 if error.code == "session_not_found" else 400
            return None, BridgeActionResult(
                accepted=False,
                status=error.code,
                http_status=status,
                detail=error.message,
                session_id=session_id,
            )
        if not self._session_allowed(
            session_id,
            snapshot["metadata"],
            namespace=namespace,
            allowed_sessions=allowed_sessions,
        ):
            return None, BridgeActionResult(
                accepted=False,
                status="unauthorized_session",
                http_status=403,
                detail=f"Session {session_id!r} is outside authorized namespace {namespace!r}",
                session_id=session_id,
            )
        return snapshot, None

    def _im_adapters(self) -> list[tuple[ChannelType, TelegramAdapter | FeishuAdapter]]:
        return [
            *[("telegram", adapter) for adapter in self._telegram.values()],
            *[("feishu", adapter) for adapter in self._feishu.values()],
        ]

    def _im_adapter(
        self, channel_type: str, account_id: str
    ) -> TelegramAdapter | FeishuAdapter | None:
        if channel_type == "telegram":
            return self._telegram.get(account_id)
        if channel_type == "feishu":
            return self._feishu.get(account_id)
        return None

    def _resolve_correlation(
        self,
        action: InboundAction,
        *,
        namespace: str,
        kind_label: str,
    ) -> tuple[PendingCorrelation | None, str | None, str | None, BridgeActionResult | None]:
        correlation: PendingCorrelation | None = None
        session_id = action.session_id
        call_id = action.call_id

        if action.correlation_id:
            correlation = self._store.get_correlation(namespace, action.correlation_id)
            if correlation is None:
                return (
                    None,
                    None,
                    None,
                    BridgeActionResult(
                        accepted=False,
                        status="unknown_correlation",
                        http_status=404,
                        detail=f"Unknown correlation_id: {action.correlation_id}",
                    ),
                )
            if correlation.resolved:
                return (
                    None,
                    None,
                    None,
                    BridgeActionResult(
                        accepted=False,
                        status="already_resolved",
                        http_status=409,
                        detail=f"Correlation already resolved: {action.correlation_id}",
                        session_id=correlation.session_id,
                        call_id=correlation.call_id,
                    ),
                )
            session_id = correlation.session_id
            call_id = correlation.call_id

        if not session_id or not call_id:
            return (
                None,
                None,
                None,
                BridgeActionResult(
                    accepted=False,
                    status="invalid_request",
                    http_status=400,
                    detail=f"{kind_label} requires correlation_id or both session_id and call_id",
                ),
            )
        return correlation, session_id, call_id, None

    async def _handle_decision(
        self,
        action: InboundAction,
        *,
        approved: bool,
        namespace: str,
        allowed_sessions: tuple[str, ...],
    ) -> BridgeActionResult:
        correlation, session_id, call_id, error_result = self._resolve_correlation(
            action, namespace=namespace, kind_label="Decision"
        )
        if error_result is not None or session_id is None or call_id is None:
            assert error_result is not None
            return error_result

        _, rejection = await self._verify_target_session(
            session_id,
            namespace=namespace,
            allowed_sessions=allowed_sessions,
        )
        if rejection is not None:
            return rejection

        try:
            receipt = await self._connection.submit_tool_result(
                session_id=session_id,
                call_id=call_id,
                result={"answer": approved},
                outcome="succeeded",
            )
        except RequestError as error:
            return BridgeActionResult(
                accepted=False,
                status=error.code,
                http_status=409 if error.code == "execution_conflict" else 400,
                detail=error.message,
                session_id=session_id,
                call_id=call_id,
            )

        if correlation is not None:
            self._store.mark_correlation_resolved(namespace, correlation.correlation_id)

        label = "Approved" if approved else "Denied"
        if action.channel_type == "telegram" and action.callback_query_id:
            adapter = self._telegram.get(action.account_id)
            if adapter is not None:
                await adapter.answer_callback_query(
                    action.callback_query_id,
                    f"{label} ({session_id})",
                    session=await self._http(),
                )

        return BridgeActionResult(
            accepted=True,
            status="approved" if approved else "denied",
            http_status=200,
            detail=f"{label} call {call_id} in session {session_id}",
            session_id=session_id,
            call_id=call_id,
            event_id=receipt["event_id"],
        )

    async def _handle_reply(
        self,
        action: InboundAction,
        *,
        namespace: str,
        allowed_sessions: tuple[str, ...],
    ) -> BridgeActionResult:
        correlation, session_id, call_id, error_result = self._resolve_correlation(
            action, namespace=namespace, kind_label="Reply"
        )
        if error_result is not None or session_id is None or call_id is None:
            assert error_result is not None
            return error_result

        _, rejection = await self._verify_target_session(
            session_id,
            namespace=namespace,
            allowed_sessions=allowed_sessions,
        )
        if rejection is not None:
            return rejection

        answer = action.answer if action.answer is not None else action.text
        if answer is None:
            return BridgeActionResult(
                accepted=False,
                status="invalid_request",
                http_status=400,
                detail="Reply requires 'answer' or 'text'",
                session_id=session_id,
                call_id=call_id,
            )

        try:
            receipt = await self._connection.submit_tool_result(
                session_id=session_id,
                call_id=call_id,
                result={"answer": answer},
                outcome="succeeded",
            )
        except RequestError as error:
            return BridgeActionResult(
                accepted=False,
                status=error.code,
                http_status=400,
                detail=error.message,
                session_id=session_id,
                call_id=call_id,
            )

        if correlation is not None:
            self._store.mark_correlation_resolved(namespace, correlation.correlation_id)

        return BridgeActionResult(
            accepted=True,
            status="replied",
            http_status=200,
            detail=f"Submitted inquiry reply for call {call_id} in session {session_id}",
            session_id=session_id,
            call_id=call_id,
            event_id=receipt["event_id"],
        )

    def _im_binding_conflict(
        self,
        *,
        namespace: str,
        session_id: str,
        channel_type: str,
        account_id: str,
        external_chat_id: str,
    ) -> BridgeActionResult | None:
        if channel_type not in IM_CHANNEL_TYPES:
            return None
        for existing in self._store.bindings_for_session(namespace, session_id):
            if existing.channel_type in IM_CHANNEL_TYPES and (
                existing.channel_type,
                existing.account_id,
                existing.external_chat_id,
            ) != (channel_type, account_id, external_chat_id):
                return BridgeActionResult(
                    accepted=False,
                    status="session_already_bound",
                    http_status=409,
                    detail=(
                        f"Session {session_id!r} is already bound to "
                        f"{existing.channel_type}:{existing.account_id}:{existing.external_chat_id}"
                    ),
                    session_id=session_id,
                )
        return None

    async def _handle_bind(
        self,
        action: InboundAction,
        *,
        namespace: str,
        allowed_sessions: tuple[str, ...],
    ) -> BridgeActionResult:
        if not action.session_id:
            return BridgeActionResult(
                accepted=False,
                status="invalid_request",
                http_status=400,
                detail="Bind requires session_id",
            )
        _, rejection = await self._verify_target_session(
            action.session_id,
            namespace=namespace,
            allowed_sessions=allowed_sessions,
        )
        if rejection is not None:
            return rejection

        conflict = self._im_binding_conflict(
            namespace=namespace,
            session_id=action.session_id,
            channel_type=action.channel_type,
            account_id=action.account_id,
            external_chat_id=action.external_chat_id,
        )
        if conflict is not None:
            return conflict

        history = await self._connection.history(session_id=action.session_id)
        last_index = history[-1]["index"] if history else -1
        self._store.set_binding(
            SessionBinding(
                namespace=namespace,
                channel_type=action.channel_type,
                account_id=action.account_id,
                external_chat_id=action.external_chat_id,
                session_id=action.session_id,
                last_history_index=last_index,
            )
        )
        return BridgeActionResult(
            accepted=True,
            status="bound",
            http_status=200,
            detail=f"Bound chat {action.external_chat_id} to session {action.session_id}",
            session_id=action.session_id,
        )

    async def _handle_status(
        self,
        action: InboundAction,
        *,
        namespace: str,
        allowed_sessions: tuple[str, ...],
        default_session_id: str | None,
    ) -> BridgeActionResult:
        binding = self._store.get_binding(
            namespace,
            action.channel_type,
            action.account_id,
            action.external_chat_id,
        )
        session_id = action.session_id or (binding.session_id if binding else default_session_id)
        if not session_id:
            return BridgeActionResult(
                accepted=False,
                status="unbound_channel",
                http_status=404,
                detail="No session bound to this channel",
            )
        snapshot, rejection = await self._verify_target_session(
            session_id,
            namespace=namespace,
            allowed_sessions=allowed_sessions,
        )
        if rejection is not None or snapshot is None:
            return rejection or BridgeActionResult(
                accepted=False,
                status="session_not_found",
                http_status=404,
                detail=f"Unknown session: {session_id}",
            )
        waiting = sum(1 for call in snapshot["calls"] if call["awaiting_external_result"])
        detail = f"session={session_id} version={snapshot['version']} waiting_calls={waiting}"
        if action.channel_type in IM_CHANNEL_TYPES:
            im_adapter = self._im_adapter(action.channel_type, action.account_id)
            if im_adapter is not None:
                await im_adapter.send_text(
                    action.external_chat_id,
                    detail,
                    session=await self._http(),
                )
        return BridgeActionResult(
            accepted=True,
            status="ok",
            http_status=200,
            detail=detail,
            session_id=session_id,
        )

    async def _handle_external_event(
        self,
        action: InboundAction,
        *,
        namespace: str,
        allowed_sessions: tuple[str, ...],
        default_session_id: str | None,
    ) -> BridgeActionResult:
        binding = self._store.get_binding(
            namespace,
            action.channel_type,
            action.account_id,
            action.external_chat_id,
        )
        session_id = action.session_id or (binding.session_id if binding else default_session_id)
        if not session_id:
            return BridgeActionResult(
                accepted=False,
                status="unbound_channel",
                http_status=400,
                detail="No session bound or specified for external_event",
            )
        if not action.event_name:
            return BridgeActionResult(
                accepted=False,
                status="invalid_request",
                http_status=400,
                detail="external_event requires 'name'",
            )
        _, rejection = await self._verify_target_session(
            session_id,
            namespace=namespace,
            allowed_sessions=allowed_sessions,
        )
        if rejection is not None:
            return rejection

        receipt = await self._connection.submit_external_event(
            session_id=session_id,
            source=f"bridge:{action.channel_type}:{action.account_id}",
            name=action.event_name,
            value=action.event_value,
            event_id=f"bridge:{namespace}:{action.channel_type}:{action.account_id}:{action.delivery_id}",
        )
        return BridgeActionResult(
            accepted=True,
            status="delivered",
            http_status=200,
            detail=f"Submitted external event {action.event_name} to {session_id}",
            session_id=session_id,
            event_id=receipt["event_id"],
        )

    async def _handle_message(
        self,
        action: InboundAction,
        *,
        namespace: str,
        allowed_sessions: tuple[str, ...],
        default_session_id: str | None,
    ) -> BridgeActionResult:
        if not action.text or not action.text.strip():
            return BridgeActionResult(
                accepted=False,
                status="invalid_request",
                http_status=400,
                detail="Message requires non-empty text",
            )
        binding = self._store.get_binding(
            namespace,
            action.channel_type,
            action.account_id,
            action.external_chat_id,
        )
        session_id = action.session_id or (binding.session_id if binding else default_session_id)
        if not session_id:
            return BridgeActionResult(
                accepted=False,
                status="unbound_channel",
                http_status=400,
                detail=(
                    "No session bound to this channel "
                    "(use /bind <session_id> or specify session_id)"
                ),
            )
        _, rejection = await self._verify_target_session(
            session_id,
            namespace=namespace,
            allowed_sessions=allowed_sessions,
        )
        if rejection is not None:
            return rejection

        conflict = self._im_binding_conflict(
            namespace=namespace,
            session_id=session_id,
            channel_type=action.channel_type,
            account_id=action.account_id,
            external_chat_id=action.external_chat_id,
        )
        if conflict is not None:
            return conflict

        if binding is None or binding.session_id != session_id:
            history = await self._connection.history(session_id=session_id)
            last_index = history[-1]["index"] if history else -1
            self._store.set_binding(
                SessionBinding(
                    namespace=namespace,
                    channel_type=action.channel_type,
                    account_id=action.account_id,
                    external_chat_id=action.external_chat_id,
                    session_id=session_id,
                    last_history_index=last_index,
                )
            )

        # If the session has an open freeform inquiry, treat a direct reply as the inquiry answer.
        open_corr = self._store.find_latest_open_correlation_for_session(namespace, session_id)
        if open_corr is not None and open_corr.kind == "inquiry":
            return await self._handle_reply(
                replace(
                    action,
                    action="reply",
                    correlation_id=open_corr.correlation_id,
                    answer=action.text.strip(),
                ),
                namespace=namespace,
                allowed_sessions=allowed_sessions,
            )

        input_id = (
            f"bridge:{namespace}:{action.channel_type}:{action.account_id}:{action.delivery_id}"
        )
        try:
            receipt = await self._connection.send(
                session_id=session_id,
                content=action.text.strip(),
                input_id=input_id,
            )
        except RequestError as error:
            return BridgeActionResult(
                accepted=False,
                status=error.code,
                http_status=400,
                detail=error.message,
                session_id=session_id,
            )
        return BridgeActionResult(
            accepted=True,
            status="sent",
            http_status=200,
            detail=f"Delivered message to session {session_id}",
            session_id=session_id,
            event_id=receipt["event_id"],
        )

    async def handle_webhook_http(
        self,
        channel_id: str,
        raw_body: bytes,
        headers: Mapping[str, str],
        *,
        now: float | None = None,
    ) -> BridgeActionResult:
        """Process one raw HTTP webhook request for ``channel_id``."""
        adapter = self._webhooks.get(channel_id)
        if adapter is None:
            return BridgeActionResult(
                accepted=False,
                status="unknown_channel",
                http_status=404,
                detail=f"Unknown webhook channel: {channel_id}",
            )
        action, error_code, http_status = adapter.verify_and_parse_inbound(
            raw_body,
            headers,
            now=now,
        )
        if action is None:
            return BridgeActionResult(
                accepted=False,
                status=error_code or "invalid_request",
                http_status=http_status,
                detail=f"Webhook request rejected: {error_code}",
            )
        return await self.handle_inbound_action(action)

    async def handle_telegram_http(
        self,
        account_id: str,
        raw_body: bytes,
        headers: Mapping[str, str],
    ) -> BridgeActionResult:
        """Process one raw HTTP Telegram webhook update for ``account_id``."""
        adapter = self._telegram.get(account_id)
        if adapter is None:
            return BridgeActionResult(
                accepted=False,
                status="unknown_channel",
                http_status=404,
                detail=f"Unknown Telegram account: {account_id}",
            )
        if not adapter.verify_webhook_secret(headers):
            return BridgeActionResult(
                accepted=False,
                status="invalid_signature",
                http_status=401,
                detail="Invalid Telegram webhook secret token",
            )
        try:
            update = json.loads(raw_body.decode("utf-8"))
        except UnicodeDecodeError, json.JSONDecodeError:
            return BridgeActionResult(
                accepted=False,
                status="invalid_payload",
                http_status=400,
                detail="Malformed Telegram update JSON",
            )
        if not isinstance(update, dict):
            return BridgeActionResult(
                accepted=False,
                status="invalid_payload",
                http_status=400,
                detail="Telegram update must be a JSON object",
            )
        return await self.handle_telegram_update(account_id, update)

    async def handle_telegram_update(
        self,
        account_id: str,
        update: Mapping[str, Any],
    ) -> BridgeActionResult:
        """Authorize and process one parsed Telegram ``Update`` dictionary."""
        adapter = self._telegram.get(account_id)
        if adapter is None:
            return BridgeActionResult(
                accepted=False,
                status="unknown_channel",
                http_status=404,
                detail=f"Unknown Telegram account: {account_id}",
            )
        action = parse_telegram_update(
            update,
            account_id=account_id,
            namespace=adapter.config.namespace,
        )
        if action is None:
            return BridgeActionResult(
                accepted=True,
                status="ignored",
                http_status=200,
                detail="Ignored unsupported Telegram update",
            )
        if not adapter.is_authorized(
            sender_id=action.sender_id,
            external_chat_id=action.external_chat_id,
        ):
            return BridgeActionResult(
                accepted=False,
                status="unauthorized_sender",
                http_status=403,
                detail="Unauthorized Telegram user or chat",
            )
        return await self.handle_inbound_action(action)

    async def poll_telegram_once(
        self,
        account_id: str,
        *,
        offset: int | None = None,
    ) -> tuple[int | None, list[BridgeActionResult]]:
        """Execute a single Telegram ``getUpdates`` poll cycle and process returned updates."""
        adapter = self._telegram.get(account_id)
        if adapter is None:
            raise ValueError(f"Unknown Telegram account: {account_id}")
        updates = await adapter.get_updates(
            offset=offset,
            timeout=adapter.config.polling_timeout_seconds,
            session=await self._http(),
        )
        results: list[BridgeActionResult] = []
        next_offset = offset
        for update in updates:
            uid = update.get("update_id")
            if type(uid) is int:
                next_offset = uid + 1 if next_offset is None else max(next_offset, uid + 1)
            results.append(await self.handle_telegram_update(account_id, update))
        return next_offset, results

    async def _watch_runtime_loop(self) -> None:
        while True:
            try:
                async with self._connection.runtime_events() as stream:
                    await self.sync_sessions()
                    async for item in stream:
                        await self.handle_observation(item)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                logger.warning(
                    "Bridge runtime observation stream disconnected (%s); reconnecting",
                    type(error).__name__,
                )
                await asyncio.sleep(1.0)

    async def _poll_telegram_loop(self, account_id: str) -> None:
        adapter = self._telegram[account_id]
        offset: int | None = None
        while True:
            try:
                offset, _ = await self.poll_telegram_once(account_id, offset=offset)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                logger.warning(
                    "Telegram polling error account=%s error=%s",
                    account_id,
                    type(error).__name__,
                )
            await asyncio.sleep(adapter.config.polling_interval_seconds)

    async def handle_feishu_http(
        self,
        account_id: str,
        raw_body: bytes,
    ) -> tuple[int, dict[str, Any]]:
        def _reject(status: str, http_status: int, detail: str) -> tuple[int, dict[str, Any]]:
            res = BridgeActionResult(
                accepted=False, status=status, http_status=http_status, detail=detail
            )
            return res.http_status, res.as_dict()

        adapter = self._feishu.get(account_id)
        if adapter is None:
            return _reject("unknown_account", 404, f"Unknown feishu account: {account_id}")
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except UnicodeDecodeError, json.JSONDecodeError:
            return _reject("invalid_json", 400, "Feishu body must be valid UTF-8 JSON")
        if not isinstance(payload, Mapping):
            return _reject("invalid_payload", 400, "Feishu payload must be a JSON object")
        if not adapter.verify_payload_token(payload):
            return _reject("unauthorized", 401, "Feishu verification token invalid")
        if payload.get("type") == "url_verification":
            challenge = payload.get("challenge")
            if not isinstance(challenge, str) or not challenge:
                return _reject(
                    "invalid_payload",
                    400,
                    "Feishu url_verification requires a non-empty challenge",
                )
            return 200, {"challenge": challenge}
        result = await self.handle_feishu_event(account_id, payload)
        return result.http_status, result.as_dict()

    async def handle_feishu_event(
        self,
        account_id: str,
        payload: Mapping[str, Any],
    ) -> BridgeActionResult:
        adapter = self._feishu.get(account_id)
        if adapter is None:
            return BridgeActionResult(
                accepted=False,
                status="unknown_account",
                http_status=404,
                detail=f"Unknown feishu account: {account_id}",
            )
        action = parse_feishu_event(
            payload,
            account_id=account_id,
            namespace=adapter.config.namespace,
        )
        if action is None:
            return BridgeActionResult(
                accepted=True,
                status="ignored",
                http_status=200,
                detail="Unsupported or non-actionable Feishu event",
            )
        if not adapter.is_sender_allowed(action.sender_id, action.external_chat_id):
            return BridgeActionResult(
                accepted=False,
                status="forbidden",
                http_status=403,
                detail="Feishu sender or chat is not in the allowlist",
            )
        return await self.handle_inbound_action(action)

    def create_web_app(self, *, start_background_tasks: bool = True) -> web.Application:
        """Create an aiohttp web application exposing inbound bridge routes and healthz."""

        async def healthz(_request: web.Request) -> web.Response:
            return web.json_response(
                {
                    "status": "ok",
                    "webhooks": sorted(self._webhooks),
                    "telegram": sorted(self._telegram),
                    "feishu": sorted(self._feishu),
                }
            )

        async def webhook_handler(request: web.Request) -> web.Response:
            channel_id = request.match_info["channel_id"]
            raw_body = await request.read()
            result = await self.handle_webhook_http(channel_id, raw_body, dict(request.headers))
            return web.json_response(result.as_dict(), status=result.http_status)

        async def telegram_handler(request: web.Request) -> web.Response:
            account_id = request.match_info["account_id"]
            raw_body = await request.read()
            result = await self.handle_telegram_http(account_id, raw_body, dict(request.headers))
            return web.json_response(result.as_dict(), status=result.http_status)

        async def feishu_handler(request: web.Request) -> web.Response:
            account_id = request.match_info["account_id"]
            raw_body = await request.read()
            status, body = await self.handle_feishu_http(account_id, raw_body)
            return web.json_response(body, status=status)

        async def lifecycle(_app: web.Application):
            tasks: list[asyncio.Task[Any]] = []
            if start_background_tasks:
                tasks.append(asyncio.create_task(self._watch_runtime_loop()))
                for account_id, adapter in self._telegram.items():
                    if adapter.config.polling_enabled:
                        tasks.append(asyncio.create_task(self._poll_telegram_loop(account_id)))
            try:
                yield
            finally:
                for task in tasks:
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
                await self.close()

        app = web.Application(client_max_size=2 * 1024 * 1024)
        app.router.add_get("/healthz", healthz)
        app.router.add_post("/bridge/webhook/{channel_id}", webhook_handler)
        app.router.add_post("/bridge/telegram/{account_id}", telegram_handler)
        app.router.add_post("/bridge/feishu/{account_id}", feishu_handler)
        app.cleanup_ctx.append(lifecycle)
        return app
