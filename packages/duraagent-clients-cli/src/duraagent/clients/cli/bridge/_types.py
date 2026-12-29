"""Shared channel value types, text formatting, and slash-command parsing for the bridge."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from duraagent.services.protocol import Json

from ._store import CorrelationKind

type ChannelType = Literal["webhook", "telegram", "feishu"]
type InboundActionKind = Literal[
    "approve",
    "deny",
    "reply",
    "message",
    "external_event",
    "bind",
    "status",
]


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
    """Normalized inbound action parsed from an external channel delivery."""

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


def format_reply_chunks(text: str, *, max_length: int = 4096) -> list[str]:
    """Split long plain-text replies into platform-safe message chunks."""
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


def parse_chat_text_action(
    text: str,
    *,
    channel_type: ChannelType,
    account_id: str,
    namespace: str,
    delivery_id: str,
    sender_id: str,
    external_chat_id: str,
) -> InboundAction:
    """Parse slash commands (/approve, /deny, /reply, /bind, /status) or plain chat text."""
    stripped = text.strip()
    if stripped.startswith("/"):
        parts = stripped.split(maxsplit=2)
        command = parts[0].split("@", 1)[0].lower()
        if command in {"/approve", "/deny"} and len(parts) >= 2:
            action_kind: InboundActionKind = "approve" if command == "/approve" else "deny"
            return InboundAction(
                channel_type=channel_type,
                account_id=account_id,
                namespace=namespace,
                delivery_id=delivery_id,
                sender_id=sender_id,
                external_chat_id=external_chat_id,
                action=action_kind,
                correlation_id=parts[1].strip(),
            )
        if command == "/reply" and len(parts) >= 3:
            return InboundAction(
                channel_type=channel_type,
                account_id=account_id,
                namespace=namespace,
                delivery_id=delivery_id,
                sender_id=sender_id,
                external_chat_id=external_chat_id,
                action="reply",
                correlation_id=parts[1].strip(),
                text=parts[2].strip(),
                answer=parts[2].strip(),
            )
        if command == "/bind" and len(parts) >= 2:
            return InboundAction(
                channel_type=channel_type,
                account_id=account_id,
                namespace=namespace,
                delivery_id=delivery_id,
                sender_id=sender_id,
                external_chat_id=external_chat_id,
                action="bind",
                session_id=parts[1].strip(),
            )
        if command == "/status":
            return InboundAction(
                channel_type=channel_type,
                account_id=account_id,
                namespace=namespace,
                delivery_id=delivery_id,
                sender_id=sender_id,
                external_chat_id=external_chat_id,
                action="status",
                session_id=parts[1].strip() if len(parts) >= 2 else None,
            )
    return InboundAction(
        channel_type=channel_type,
        account_id=account_id,
        namespace=namespace,
        delivery_id=delivery_id,
        sender_id=sender_id,
        external_chat_id=external_chat_id,
        action="message",
        text=stripped,
    )
