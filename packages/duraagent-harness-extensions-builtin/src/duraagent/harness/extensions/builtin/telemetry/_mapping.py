import json

from opentelemetry._logs import SeverityNumber
from opentelemetry.trace import SpanKind
from opentelemetry.util.types import AnyValue

from duraagent.harness.domain import (
    CallAttemptFailedEvent,
    CallRetryScheduledEvent,
    ExternalInputEvent,
    ModelReportedEvent,
    ModelResultEvent,
    ToolCallRequestEvent,
    ToolReportedEvent,
    ToolResponse,
    ToolResultEvent,
    TurnLimitReachedEvent,
    UserInputEvent,
)
from duraagent.harness.domain.events import CallEvent, CallRequestEvent
from duraagent.harness.domain.repositories import HistoryEntry
from duraagent.harness.runtime import (
    InvocationContext,
    InvocationResult,
    ModelInput,
    ModelInvocation,
    ModelResponse,
    parse_model_selector,
)

type Attributes = dict[str, AnyValue]


def identity(session_id: str, run_id: str | None = None) -> Attributes:
    attributes: Attributes = {
        "gen_ai.conversation.id": session_id,
        "duraagent.session.id": session_id,
    }
    if run_id is not None:
        attributes["duraagent.run.id"] = run_id
    return attributes


def invocation(context: InvocationContext) -> tuple[str, SpanKind, Attributes]:
    request = context.request
    attributes = identity(request.session_id)
    attributes.update(
        {
            "duraagent.call.id": request.call_id,
            "duraagent.request.event_id": request.event_id,
        }
    )
    if request.origin is not None:
        attributes["duraagent.call.source_id"] = request.origin.call_id
        attributes["duraagent.call.source_point"] = request.origin.point
    if isinstance(context, ModelInvocation):
        _, vendor, model = parse_model_selector(context.model_input.model.name)
        attributes.update(
            {
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": context.provider_type,
                "gen_ai.request.model": model,
                "duraagent.provider.id": context.provider_id,
                "duraagent.model.vendor": vendor,
            }
        )
        if context.model_input.model.reasoning_effort is not None:
            attributes["gen_ai.request.reasoning.level"] = (
                context.model_input.model.reasoning_effort
            )
        return f"chat {model}", SpanKind.CLIENT, attributes
    attributes.update(
        {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": context.definition.name,
            "gen_ai.tool.type": "function",
        }
    )
    if context.model_tool_call_id is not None:
        attributes["gen_ai.tool.call.id"] = context.model_tool_call_id
    return f"execute_tool {context.definition.name}", SpanKind.INTERNAL, attributes


def result_attributes(result: InvocationResult) -> Attributes:
    attributes: Attributes = {}
    if result.error_type is not None:
        attributes["error.type"] = result.error_type
    if result.cancelled:
        attributes["duraagent.invocation.cancelled"] = True
    report = result.report
    if report is not None:
        attributes["duraagent.call.outcome"] = report.outcome
        if report.outcome != "succeeded":
            attributes.setdefault(
                "error.type", "model_failed" if isinstance(report, ModelResponse) else "tool_failed"
            )
    if isinstance(report, ModelResponse):
        if report.stop_reason is not None:
            attributes["gen_ai.response.finish_reasons"] = [report.stop_reason]
        metadata = report.metadata
        for name, value in (
            ("gen_ai.response.id", metadata.response_id),
            ("gen_ai.response.model", metadata.model),
            ("gen_ai.usage.input_tokens", metadata.input_tokens),
            ("gen_ai.usage.output_tokens", metadata.output_tokens),
        ):
            if value is not None:
                attributes[name] = value
    return attributes


def output_message(report: ModelResponse | ModelResultEvent) -> Attributes:
    parts: list[AnyValue] = []
    if report.content is not None:
        parts.append({"type": "text", "content": report.content})
    parts.extend(
        {
            "type": "tool_call",
            "id": tool.tool_call_id,
            "name": tool.name,
            "arguments": tool.arguments,
        }
        for tool in report.tool_calls
    )
    return {"role": "assistant", "parts": parts}


def input_content(value: ModelInput) -> Attributes:
    messages: list[AnyValue] = []
    origins = {
        event.call_id: event.origin
        for event in value.events
        if isinstance(event, ToolCallRequestEvent)
    }
    if value.prompt is not None:
        messages.append({"role": "user", "parts": [{"type": "text", "content": value.prompt}]})
    for event in value.events:
        if isinstance(event, UserInputEvent):
            messages.append({"role": "user", "parts": [{"type": "text", "content": event.content}]})
        elif isinstance(event, ExternalInputEvent):
            messages.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "type": "text",
                            "content": json.dumps(
                                {
                                    "source": event.source,
                                    "name": event.name,
                                    "value": event.value,
                                },
                                ensure_ascii=False,
                                allow_nan=False,
                                separators=(",", ":"),
                            ),
                        }
                    ],
                }
            )
        elif isinstance(event, ModelResultEvent) and event.outcome == "succeeded":
            messages.append(output_message(event))
        elif isinstance(event, ToolResultEvent) and event.outcome == "succeeded":
            origin = origins[event.call_id]
            assert origin is not None
            messages.append(
                {
                    "role": "tool",
                    "parts": [
                        {
                            "type": "tool_call_response",
                            "id": origin.key,
                            "response": event.result,
                        }
                    ],
                }
            )
    attributes: Attributes = {"gen_ai.input.messages": messages}
    if value.system_prompt:
        attributes["gen_ai.system_instructions"] = [
            {"type": "text", "content": value.system_prompt}
        ]
    return attributes


def content(context: InvocationContext, result: InvocationResult | None = None) -> Attributes:
    if isinstance(context, ModelInvocation):
        attributes = input_content(context.model_input)
        if (
            result is not None
            and isinstance(result.report, ModelResponse)
            and result.report.outcome == "succeeded"
        ):
            attributes["gen_ai.output.messages"] = [output_message(result.report)]
        return attributes
    attributes: Attributes = {"gen_ai.tool.call.arguments": context.request.arguments}
    if (
        result is not None
        and isinstance(result.report, ToolResponse)
        and result.report.outcome == "succeeded"
    ):
        value = result.report.result
        key = "gen_ai.tool.call.result" if isinstance(value, dict) else "duraagent.tool.result"
        attributes[key] = value
    return attributes


def committed(entry: HistoryEntry) -> tuple[Attributes, SeverityNumber]:
    event = entry.event
    attributes = identity(event.session_id)
    attributes.update(
        {
            "duraagent.event.id": event.event_id,
            "duraagent.event.type": type(event).__name__,
            "duraagent.event.index": entry.index,
        }
    )
    severity = SeverityNumber.INFO
    if isinstance(event, CallEvent):
        attributes["duraagent.call.id"] = event.call_id
    if isinstance(event, CallRequestEvent) and event.origin is not None:
        attributes["duraagent.call.source_id"] = event.origin.call_id
        attributes["duraagent.call.source_point"] = event.origin.point
        if event.origin.status != "completed":
            attributes["duraagent.call.waiting_source_id"] = event.origin.call_id
    if isinstance(event, ModelReportedEvent | ToolReportedEvent):
        attributes["duraagent.call.id"] = event.report.call_id
        attributes["duraagent.call.outcome"] = event.report.outcome
    if isinstance(event, ModelResultEvent | ToolResultEvent):
        attributes["duraagent.call.outcome"] = event.outcome
        if event.outcome == "failed":
            severity = SeverityNumber.ERROR
    if isinstance(event, CallAttemptFailedEvent):
        severity = SeverityNumber.ERROR
    if isinstance(event, CallRetryScheduledEvent):
        attributes["duraagent.retry.at"] = event.retry_at.isoformat()
    if isinstance(event, TurnLimitReachedEvent):
        severity = SeverityNumber.WARN
        attributes.update(
            {
                "duraagent.turn.id": event.turn_id,
                "duraagent.turn.limit": event.limit,
                "duraagent.turn.operations": event.operations,
            }
        )
    if event.causation_id is not None:
        attributes["duraagent.event.causation_id"] = event.causation_id
    return attributes, severity
