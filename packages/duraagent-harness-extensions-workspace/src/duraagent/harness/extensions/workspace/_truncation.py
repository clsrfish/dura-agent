from __future__ import annotations

from dataclasses import replace

from duraagent.harness.domain import Session, ToolResponse
from duraagent.harness.extensions.api import Json
from duraagent.harness.runtime import Continue, ExecutionPoint, ModelResponse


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


def _truncate_json(value: Json, remaining: list[int]) -> tuple[Json, bool]:
    if isinstance(value, str):
        budget = remaining[0]
        if len(value) <= budget:
            remaining[0] -= len(value)
            return value, False
        if budget <= 0:
            return "[truncated]", True
        truncated_str, _ = truncate_text(value, budget)
        remaining[0] = 0
        return truncated_str, True
    if isinstance(value, list):
        items: list[Json] = []
        changed = False
        for item in value:
            new_item, item_changed = _truncate_json(item, remaining)
            items.append(new_item)
            changed = changed or item_changed
        return items, changed
    if isinstance(value, dict):
        result: dict[str, Json] = {}
        changed = False
        for key, item in value.items():
            new_item, item_changed = _truncate_json(item, remaining)
            result[key] = new_item
            changed = changed or item_changed
        return result, changed
    return value, False


class OutputTruncationInterceptor:
    """After interceptor that bounds tool report string payloads to max_output_chars."""

    id = "workspace-output-truncation"
    version = "1"
    phases: tuple[str, ...] = ("after",)

    def __init__(self, max_output_chars: int) -> None:
        if type(max_output_chars) is not int or max_output_chars <= 0:
            raise ValueError("max_output_chars must be a positive integer")
        self._max_output_chars = max_output_chars
        self.binding: dict[str, Json] = {"max_output_chars": max_output_chars}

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
        truncated, changed = _truncate_json(report.result, [self._max_output_chars])
        if not changed:
            return Continue()
        if isinstance(truncated, dict) and "truncated" in truncated:
            truncated["truncated"] = True
        return Continue(report=replace(report, result=truncated))
