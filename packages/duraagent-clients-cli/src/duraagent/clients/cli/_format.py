"""Plain-text and JSON renderers for CLI listings, live streams, and agent trees."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, TextIO, TypedDict

from duraagent.services.protocol import (
    EphemeralUpdateItem,
    HistoryItem,
    Json,
    RuntimeObservationItem,
    SessionSummary,
)

SUBAGENT_METADATA_KEY = "duraagent.subagent"
type SessionMode = Literal["foreground", "background"]


@dataclass(frozen=True)
class SubagentMeta:
    parent_session_id: str
    spawn_call_id: str | None = None
    name: str | None = None


def unwrap_codec_value(value: object) -> object:
    if isinstance(value, list):
        return [unwrap_codec_value(item) for item in value]
    if not isinstance(value, dict):
        return value
    keys = set(value)
    if keys == {"object"} and isinstance(value["object"], dict):
        return {k: unwrap_codec_value(v) for k, v in value["object"].items()}
    if keys == {"tuple"} and isinstance(value["tuple"], list):
        return [unwrap_codec_value(item) for item in value["tuple"]]
    if keys == {"datetime"} and isinstance(value["datetime"], str):
        return value["datetime"]
    if keys == {"type", "fields"} and isinstance(value["fields"], dict):
        return {k: unwrap_codec_value(v) for k, v in value["fields"].items()}
    return {k: unwrap_codec_value(v) for k, v in value.items()}


def session_title(metadata: Mapping[str, Json]) -> str | None:
    raw = metadata.get("title")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def session_archived(metadata: Mapping[str, Json]) -> bool:
    raw = metadata.get("archived")
    if isinstance(raw, bool):
        return raw
    archived_at = metadata.get("archived_at")
    return isinstance(archived_at, str) and bool(archived_at.strip())


def session_mode(metadata: Mapping[str, Json]) -> SessionMode | None:
    raw = metadata.get("mode")
    if raw == "foreground":
        return "foreground"
    if raw == "background":
        return "background"
    return None


def subagent_meta(metadata: Mapping[str, Json]) -> SubagentMeta | None:
    raw = metadata.get(SUBAGENT_METADATA_KEY)
    if not isinstance(raw, Mapping):
        return None
    parent = raw.get("parent_session_id")
    if not isinstance(parent, str) or not parent.strip():
        return None
    spawn_call_id = raw.get("spawn_call_id")
    call_id = spawn_call_id if isinstance(spawn_call_id, str) and spawn_call_id.strip() else None
    raw_name = raw.get("name")
    name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else None
    return SubagentMeta(parent_session_id=parent, spawn_call_id=call_id, name=name)


def filter_sessions(
    sessions: list[SessionSummary],
    *,
    mode: SessionMode | None = None,
    attention_only: bool = False,
) -> list[SessionSummary]:
    result: list[SessionSummary] = []
    for item in sessions:
        if mode is not None and session_mode(item["metadata"]) != mode:
            continue
        if attention_only and not item["needs_attention"]:
            continue
        result.append(item)
    return result


def format_session_summary(summary: SessionSummary) -> str:
    metadata = summary["metadata"]
    mode = session_mode(metadata) or "-"
    attention = "yes" if summary["needs_attention"] else "no"
    parts = [
        summary["session_id"],
        f"state={summary['execution_state']}",
        f"mode={mode}",
        f"attention={attention}",
    ]
    if summary["last_wake_source"]:
        parts.append(f"wake={summary['last_wake_source']}")
    if session_archived(metadata):
        parts.append("archived=yes")
    link = subagent_meta(metadata)
    if link is not None:
        parts.append(f"parent={link.parent_session_id}")
        if link.name is not None:
            parts.append(f"subagent={link.name}")
    title = session_title(metadata)
    if title is not None:
        parts.append(f"title={json.dumps(title, ensure_ascii=False)}")
    return " ".join(parts)


class SessionTreeNode(TypedDict):
    session: SessionSummary
    parent_session_id: str | None
    children: list[SessionTreeNode]


def build_session_tree(sessions: list[SessionSummary]) -> list[SessionTreeNode]:
    """Build a forest of nested session nodes ordered by input order, guarding against cycles."""
    by_id = {item["session_id"]: item for item in sessions}
    parent_of: dict[str, str | None] = {}
    children_of: dict[str, list[str]] = {item["session_id"]: [] for item in sessions}

    for item in sessions:
        sid = item["session_id"]
        link = subagent_meta(item["metadata"])
        parent_id = link.parent_session_id if link is not None else None
        if parent_id is not None and parent_id in by_id and parent_id != sid:
            parent_of[sid] = parent_id
            children_of[parent_id].append(sid)
        else:
            parent_of[sid] = None

    visited: set[str] = set()

    def build_node(sid: str, ancestry: set[str]) -> SessionTreeNode:
        visited.add(sid)
        next_ancestry = ancestry | {sid}
        child_nodes: list[SessionTreeNode] = []
        for child_id in children_of[sid]:
            if child_id in next_ancestry or child_id in visited:
                continue
            child_nodes.append(build_node(child_id, next_ancestry))
        link = subagent_meta(by_id[sid]["metadata"])
        return {
            "session": by_id[sid],
            "parent_session_id": link.parent_session_id if link is not None else None,
            "children": child_nodes,
        }

    roots: list[SessionTreeNode] = []
    for item in sessions:
        sid = item["session_id"]
        if parent_of[sid] is None and sid not in visited:
            roots.append(build_node(sid, set()))

    # Include any disconnected cycle members as top-level nodes so no session is dropped.
    for item in sessions:
        sid = item["session_id"]
        if sid not in visited:
            roots.append(build_node(sid, set()))

    return roots


def format_session_tree(nodes: list[SessionTreeNode], *, depth: int = 0) -> list[str]:
    lines: list[str] = []
    for node in nodes:
        line = format_session_summary(node["session"])
        prefix = "" if depth == 0 else ("  " * depth + "- ")
        lines.append(f"{prefix}{line}")
        children = node["children"]
        if children:
            lines.extend(format_session_tree(children, depth=depth + 1))
    return lines


def format_runtime_observation(item: RuntimeObservationItem) -> str:
    return f"{item['timestamp']} {item['kind']} {format_session_summary(item['summary'])}"


class RuntimeObservationRenderer:
    """Plain-text or NDJSON renderer for Runtime-level observation streams."""

    def __init__(self, *, out: TextIO | None = None, json_output: bool = False) -> None:
        self._out = sys.stdout if out is None else out
        self._json_output = json_output

    def handle_observation(self, item: RuntimeObservationItem) -> None:
        if self._json_output:
            self._out.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
        else:
            self._out.write(format_runtime_observation(item) + "\n")
        self._out.flush()


class StreamRenderer:
    """Plain-text or NDJSON live stream renderer that reconciles ephemeral deltas on commit."""

    def __init__(self, *, out: TextIO | None = None, json_output: bool = False) -> None:
        self._out = sys.stdout if out is None else out
        self._json_output = json_output
        self._streamed_model_text: dict[str, str] = {}
        self._open_line = False

    def reset_ephemeral(self) -> None:
        if self._open_line:
            self._out.write("\n")
            self._out.flush()
            self._open_line = False
        self._streamed_model_text.clear()

    def _finish_open_line(self) -> None:
        if self._open_line:
            self._out.write("\n")
            self._open_line = False

    def handle_ephemeral(self, item: EphemeralUpdateItem) -> None:
        if self._json_output:
            self._out.write(
                json.dumps({"type": "ephemeral", "item": item}, ensure_ascii=False, allow_nan=False)
                + "\n"
            )
            self._out.flush()
            return
        call_id = item["call_id"]
        if item["kind"] == "model_delta":
            text = item["text"] or ""
            if not text:
                return
            self._streamed_model_text[call_id] = self._streamed_model_text.get(call_id, "") + text
            self._out.write(text)
            self._out.flush()
            self._open_line = not text.endswith("\n")
        elif item["kind"] == "tool_progress":
            self._finish_open_line()
            parts: list[str] = []
            if item["text"]:
                parts.append(item["text"])
            if item["data"] is not None:
                parts.append(json.dumps(item["data"], ensure_ascii=False, allow_nan=False))
            detail = " ".join(parts) if parts else "in progress"
            self._out.write(f"[tool_progress {call_id}] {detail}\n")
            self._out.flush()

    def handle_event(self, item: HistoryItem) -> None:
        if self._json_output:
            self._out.write(
                json.dumps({"type": "event", "item": item}, ensure_ascii=False, allow_nan=False)
                + "\n"
            )
            self._out.flush()
            return
        event = item["event"]
        record = event.get("record")
        if not isinstance(record, dict):
            return
        event_type = record.get("type")
        fields = record.get("fields")
        if not isinstance(fields, dict):
            return
        if event_type == "ModelResultEvent":
            call_id = str(fields.get("call_id", ""))
            streamed = self._streamed_model_text.pop(call_id, "")
            content = fields.get("content")
            if isinstance(content, str):
                if streamed:
                    if content.startswith(streamed):
                        remaining = content[len(streamed) :]
                        if remaining:
                            self._out.write(remaining)
                            self._open_line = not remaining.endswith("\n")
                        self._finish_open_line()
                    else:
                        self._finish_open_line()
                        if content:
                            self._out.write(content)
                            if not content.endswith("\n"):
                                self._out.write("\n")
                elif content:
                    self._finish_open_line()
                    self._out.write(content)
                    if not content.endswith("\n"):
                        self._out.write("\n")
                self._out.flush()
            else:
                self._finish_open_line()
                self._out.flush()
        elif event_type == "ToolResultEvent":
            self._finish_open_line()
            call_id = str(fields.get("call_id", ""))
            outcome = str(fields.get("outcome", ""))
            unwrapped_result = unwrap_codec_value(fields.get("result"))
            payload = json.dumps(unwrapped_result, ensure_ascii=False, allow_nan=False)
            self._out.write(f"[tool_result {call_id} {outcome}] {payload}\n")
            self._out.flush()
        elif event_type == "TurnLimitReachedEvent":
            self._finish_open_line()
            self._out.write(
                "[turn_limit] Turn limit reached; run resume or send a new message to continue.\n"
            )
            self._out.flush()
        elif event_type == "TurnCancelledEvent":
            self._finish_open_line()
            self._streamed_model_text.clear()
            reason = fields.get("reason")
            text = reason if isinstance(reason, str) and reason.strip() else "Cancelled by user"
            self._out.write(f"[cancelled] {text}\n")
            self._out.flush()
        elif event_type == "SessionConfigUpdatedEvent":
            self._finish_open_line()
            parts: list[str] = []
            raw_model = unwrap_codec_value(fields.get("model"))
            if isinstance(raw_model, dict):
                name = raw_model.get("name")
                if isinstance(name, str) and name:
                    parts.append(f"model={name}")
                effort = raw_model.get("reasoning_effort")
                parts.append(f"reasoning={effort if isinstance(effort, str) else '-'}")
                ctx = raw_model.get("context_window_tokens")
                parts.append(f"context={ctx if isinstance(ctx, int) else '-'}")
            max_ops = fields.get("max_operations_per_run")
            if isinstance(max_ops, int):
                parts.append(f"max_ops={max_ops}")
            detail = " ".join(parts) if parts else "updated"
            self._out.write(f"[config_updated] {detail}\n")
            self._out.flush()
