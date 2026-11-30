from __future__ import annotations

import json
from dataclasses import replace

from duraagent.harness.domain import Session, ToolCallRequestEvent, ToolResponse
from duraagent.harness.extensions.api import Json
from duraagent.harness.runtime import Continue, ExecutionPoint, ModelResponse

_DEFAULT_WORKSPACE_TOOLS: tuple[str, ...] = (
    "read_file",
    "write_file",
    "edit_file",
    "glob_files",
    "grep_text",
    "run_shell",
)
_OUTPUT_TEXT_FIELDS: tuple[str, ...] = ("content", "stdout", "stderr")


def truncate_text(text: str, max_chars: int) -> tuple[str, bool]:
    """Truncate text to at most max_chars characters with an explicit marker."""
    if len(text) <= max_chars:
        return text, False
    omitted = len(text) - max_chars
    marker = f"\n... [truncated {omitted} chars]"
    if len(marker) >= max_chars:
        return text[:max_chars], True
    keep = max_chars - len(marker)
    # Recompute omitted characters after reserving space for the marker.
    omitted = len(text) - keep
    marker = f"\n... [truncated {omitted} chars]"
    if len(marker) >= max_chars:
        return text[:max_chars], True
    keep = max_chars - len(marker)
    return text[:keep] + marker, True


def _truncate_workspace_result(result: Json, max_chars: int) -> tuple[Json, bool]:
    if isinstance(result, str):
        return truncate_text(result, max_chars)
    if not isinstance(result, dict):
        return result, False

    updated: dict[str, Json] = dict(result)
    remaining = max_chars
    changed = False

    for field in _OUTPUT_TEXT_FIELDS:
        value = updated.get(field)
        if not isinstance(value, str):
            continue
        if len(value) <= remaining:
            remaining -= len(value)
        elif remaining <= 0:
            updated[field] = ""
            changed = True
        else:
            updated[field], _ = truncate_text(value, remaining)
            remaining = 0
            changed = True

    matches = updated.get("matches")
    if isinstance(matches, list):
        kept: list[Json] = []
        for item in matches:
            cost = len(item) if isinstance(item, str) else len(json.dumps(item, ensure_ascii=False))
            if cost <= remaining:
                kept.append(item)
                remaining -= cost
            else:
                changed = True
                break
        if len(kept) != len(matches):
            updated["matches"] = kept

    if not changed:
        return result, False
    if "truncated" in updated:
        updated["truncated"] = True
    return updated, True


class OutputTruncationInterceptor:
    """After interceptor that bounds workspace tool output payloads to max_output_chars."""

    id = "workspace-output-truncation"
    version = "1"
    phases: tuple[str, ...] = ("after",)

    def __init__(
        self, max_output_chars: int, *, tool_names: tuple[str, ...] = _DEFAULT_WORKSPACE_TOOLS
    ) -> None:
        if type(max_output_chars) is not int or max_output_chars <= 0:
            raise ValueError("max_output_chars must be a positive integer")
        self._max_output_chars = max_output_chars
        self._tool_names = frozenset(tool_names)
        tool_names_json: list[Json] = list(sorted(self._tool_names))
        self.binding: dict[str, Json] = {
            "max_output_chars": max_output_chars,
            "tool_names": tool_names_json,
        }

    async def intercept(
        self,
        session: Session,
        call_id: str,
        point: ExecutionPoint,
        *,
        report: ModelResponse | ToolResponse | None = None,
    ) -> Continue:
        if not isinstance(report, ToolResponse) or report.outcome == "unknown":
            return Continue()
        call = session.calls.get(call_id)
        if (
            call is None
            or not isinstance(call.request, ToolCallRequestEvent)
            or call.request.name not in self._tool_names
        ):
            return Continue()
        truncated, changed = _truncate_workspace_result(report.result, self._max_output_chars)
        if not changed:
            return Continue()
        return Continue(report=replace(report, result=truncated))
