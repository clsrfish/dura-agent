"""Before interceptor that derives durable compaction summaries for Model Calls."""

from __future__ import annotations

from dataclasses import asdict

from duraagent.harness.domain import (
    ContributedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    Session,
    ToolResponse,
)
from duraagent.harness.extensions.api import Json
from duraagent.harness.runtime import Await, Continue, ExecutionPoint, ModelResponse, Reject

from ._config import CompactionConfig
from ._projection import (
    COMPACTION_EVENT_NAME,
    DERIVATION_KEY,
    INTERCEPTOR_ID,
    INTERCEPTOR_VERSION,
    conversation_events_before,
    estimate_active_tokens,
    format_compaction_prompt,
    has_compaction_for_call,
    latest_compaction_for_request,
    select_compaction_split,
    slice_after_event,
)


class ContextCompaction:
    id = INTERCEPTOR_ID
    version = INTERCEPTOR_VERSION
    phases: tuple[str, ...] = ("before",)

    def __init__(self, config: CompactionConfig) -> None:
        self._config = config
        self.binding: dict[str, Json] = asdict(config)

    async def intercept(
        self,
        session: Session,
        call_id: str,
        point: ExecutionPoint,
        *,
        report: ModelResponse | ToolResponse | None = None,
    ) -> Continue | Reject | Await:
        call = session.call(call_id)
        request = call.request
        if not isinstance(request, ModelCallRequestEvent):
            raise ValueError("Context compaction requires a Model Call")
        # Never compact processing-local/derived calls (prevents infinite recursion).
        if call.recipient is not None:
            return Continue()
        if has_compaction_for_call(session, call_id):
            return Continue()

        context_window = (
            session.config.model.context_window_tokens
            if session.config.model.context_window_tokens is not None
            else self._config.max_context_tokens
        )
        if context_window is None:
            return Continue()

        threshold = max(1, int(context_window * self._config.trigger_ratio))
        all_events = conversation_events_before(session, request)
        prior = latest_compaction_for_request(session, request)
        active_events = (
            slice_after_event(session, all_events, prior.through_event_id)
            if prior is not None
            else all_events
        )
        if not active_events:
            return Continue()

        estimated_tokens = estimate_active_tokens(
            session,
            active_events,
            last_compaction=prior,
            chars_per_token=self._config.chars_per_token,
        )
        if estimated_tokens < threshold:
            return Continue()

        to_compact, _ = select_compaction_split(
            active_events,
            keep_recent_events=self._config.keep_recent_events,
        )
        if not to_compact:
            return Continue()

        prompt = format_compaction_prompt(
            self._config.summary_prompt,
            to_compact,
            prior_summary=prior.summary if prior is not None else None,
        )
        summary_request = session.derive_call(
            call_id,
            ModelCallRequestEvent(
                session_id=session.session_id,
                prompt=prompt,
            ),
            key=DERIVATION_KEY,
            point=point.point,
        )
        summary_call = next(
            (
                item
                for item in call.received(point.point)
                if item.request.call_id == summary_request.call_id
            ),
            None,
        )
        if summary_call is None or summary_call.result is None:
            return Await(calls=(summary_request,))

        result = summary_call.result
        if (
            not isinstance(result, ModelResultEvent)
            or result.outcome != "succeeded"
            or not result.content
            or not result.content.strip()
        ):
            return Continue()

        compaction_event = ContributedEvent(
            session_id=session.session_id,
            call_id=call_id,
            origin_id=point.origin_id,
            origin_version=point.origin_version,
            hook=point.hook,
            phase=point.phase,
            name=COMPACTION_EVENT_NAME,
            value={
                "through_event_id": to_compact[-1].event_id,
                "summary": result.content.strip(),
                "summary_call_id": summary_request.call_id,
                "compacted_event_count": len(to_compact),
                "estimated_tokens_before": estimated_tokens,
                "context_window_tokens": context_window,
            },
        )
        return Continue(events=(compaction_event,))
