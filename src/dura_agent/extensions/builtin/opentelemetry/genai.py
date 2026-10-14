"""GenAI operation observations; event audit spans remain a separate signal.

Conventions: semantic-conventions-genai@e07f4ebacb08f56db8c4c882d117720333fbca04
(development). No messages, arguments, results, or exception text are captured.
"""

from __future__ import annotations

import logging
from contextvars import Token
from dataclasses import dataclass
from pathlib import PurePosixPath
from time import perf_counter_ns, time_ns
from typing import Literal

from opentelemetry.context import Context, attach, detach
from opentelemetry.metrics import MeterProvider, NoOpMeterProvider
from opentelemetry.trace import (
    NoOpTracerProvider,
    Span,
    SpanKind,
    StatusCode,
    TracerProvider,
    set_span_in_context,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator

from dura_agent.core.events import InputRequestedEvent, ReasoningEvent
from dura_agent.core.execution import (
    CallObservationContext,
    LifecycleObserver,
    ModelCallObserver,
    RunContext,
    RunObserver,
    ToolCallObserver,
    ToolCallResult,
)
from dura_agent.core.session.models import RunOutcome, RunState

logger = logging.getLogger(__name__)
_SCOPE = "dura_agent.extensions.builtin.opentelemetry.genai"
_DURATION_BUCKETS = tuple(0.01 * 2**index for index in range(14))
_AGENT_BUCKETS = tuple(0.1 * 2**index for index in range(13))
_TOKEN_BUCKETS = tuple(4**index for index in range(14))
_CALL_BUCKETS = tuple(2**index for index in range(8))
type Key = tuple[str, str, str]
type AttributeValue = str | int | bool | tuple[str, ...]


class OpenTelemetryConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    provider_name: str = Field(min_length=1)
    request_model: str | None = Field(default=None, min_length=1)
    agent_name: str | None = Field(default=None, min_length=1)
    model_operation: Literal["chat", "generate_content", "text_completion"] = "chat"
    causal_cache_size: int = Field(default=1024, ge=0)

    @field_validator("provider_name", "request_model", "agent_name")
    @classmethod
    def nonblank_names(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("telemetry names must not be blank")
        return value


@dataclass
class _Observation:
    span: Span | None
    start_time: int
    start_clock: int
    metric_attributes: dict[str, AttributeValue]
    category: Literal["agent", "model", "tool"]
    inference_calls: int = 0
    tool_calls: int = 0
    token: Token[Context] | None = None


class GenAIObserver:
    """Own only live invocation state, keyed by session, agent, run and operation.

    Run parenting is explicit. Call callbacks share the invocation task and scope
    downstream instrumentation with a token detached on every terminal callback.
    """

    def __init__(
        self,
        config: OpenTelemetryConfig,
        *,
        tracer_provider: TracerProvider | None = None,
        meter_provider: MeterProvider | None = None,
    ) -> None:
        self._config = config
        self._active: dict[Key, _Observation] = {}
        tracer_provider = tracer_provider if tracer_provider is not None else NoOpTracerProvider()
        meter_provider = meter_provider if meter_provider is not None else NoOpMeterProvider()
        self._tracer = tracer_provider.get_tracer(_SCOPE)
        meter = meter_provider.get_meter(_SCOPE)
        self._durations = {
            category: meter.create_histogram(
                name,
                unit="s",
                description=description,
                explicit_bucket_boundaries_advisory=buckets,
            )
            for category, name, description, buckets in (
                (
                    "agent",
                    "gen_ai.invoke_agent.duration",
                    "In-process agent invocation duration.",
                    _AGENT_BUCKETS,
                ),
                (
                    "model",
                    "gen_ai.client.operation.duration",
                    "GenAI operation duration.",
                    _DURATION_BUCKETS,
                ),
                (
                    "tool",
                    "gen_ai.execute_tool.duration",
                    "Tool execution duration.",
                    _DURATION_BUCKETS,
                ),
            )
        }
        self._usage = {
            direction: meter.create_counter(
                f"gen_ai.client.inference.usage.{direction}_tokens",
                unit="{token}",
                description=f"Total reported {direction} tokens.",
            )
            for direction in ("input", "output")
        }
        self._tokens = {
            direction: meter.create_histogram(
                f"gen_ai.client.inference.operation.{direction}_tokens",
                unit="{token}",
                description=f"Reported {direction} tokens per inference operation.",
                explicit_bucket_boundaries_advisory=_TOKEN_BUCKETS,
            )
            for direction in ("input", "output")
        }
        self._calls = {
            category: meter.create_histogram(
                f"gen_ai.invoke_agent.{category}_calls",
                unit=f"{{{category}_call}}",
                description=f"Number of {category} calls per agent invocation.",
                explicit_bucket_boundaries_advisory=_CALL_BUCKETS,
            )
            for category in ("inference", "tool")
        }

    def run_observer(self) -> RunObserver:
        return LifecycleObserver(
            started=self._run_started,
            completed=self._run_completed,
            failed=self._run_failed,
            cancelled=self._run_cancelled,
        )

    def model_observer(self) -> ModelCallObserver:
        return LifecycleObserver(
            started=self._call_started,
            completed=self._model_completed,
            failed=self._call_failed,
            cancelled=self._call_cancelled,
        )

    def tool_observer(self) -> ToolCallObserver:
        return LifecycleObserver(
            started=self._call_started,
            completed=self._tool_completed,
            failed=self._call_failed,
            cancelled=self._call_cancelled,
        )

    def _start(
        self,
        key: Key,
        name: str,
        category: Literal["agent", "model", "tool"],
        attributes: dict[str, AttributeValue],
        metric_attributes: dict[str, AttributeValue],
        parent: Context | None = None,
    ) -> None:
        if key in self._active:
            raise ValueError("duplicate live telemetry invocation")
        observation = _Observation(None, time_ns(), perf_counter_ns(), metric_attributes, category)
        self._active[key] = observation
        try:
            observation.span = self._tracer.start_span(
                name,
                context=parent,
                start_time=observation.start_time,
                kind=SpanKind.CLIENT if category == "model" else SpanKind.INTERNAL,
                attributes=attributes,
            )
        except Exception:
            logger.exception("GenAI span creation failed")
        except BaseException:
            self._active.pop(key)
            raise

    def _agent_attributes(self, profile_name: str | None = None) -> dict[str, AttributeValue]:
        name = self._config.agent_name or profile_name
        return {"gen_ai.agent.name": name} if name else {}

    async def _run_started(self, context: RunContext) -> None:
        attributes = {
            **self._agent_attributes(context.agent_name),
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.conversation.id": context.session_id,
            "dura_agent.run.id": context.run_id,
        }
        name = "invoke_agent"
        agent_name = attributes.get("gen_ai.agent.name")
        if agent_name:
            name += f" {agent_name}"
        self._start(
            (
                context.session_id,
                context.run_id,
                "",
            ),
            name,
            "agent",
            attributes,
            self._agent_attributes(context.agent_name),
        )

    async def _call_started(self, context: CallObservationContext) -> None:
        operation = context.operation
        agent_attributes = self._agent_attributes(context.agent_name)
        run_key = (
            context.session_id,
            context.run_id or "",
            "",
        )
        run = self._active.get(run_key)
        category: Literal["model", "tool"] = operation.kind
        if run is not None:
            if category == "model":
                run.inference_calls += 1
            else:
                run.tool_calls += 1
        attributes: dict[str, AttributeValue] = {
            **agent_attributes,
            "gen_ai.conversation.id": context.session_id,
            "dura_agent.operation.id": operation.operation_id,
            "dura_agent.run.id": context.run_id or "",
        }
        if context.event_id is not None:
            attributes["dura_agent.event.id"] = context.event_id
        if context.attempt_id is not None:
            attributes["dura_agent.operation.attempt_id"] = context.attempt_id
        if category == "model":
            settings = context.model
            provider_name = (
                settings.provider if settings and settings.provider else self._config.provider_name
            )
            request_model = settings.name if settings else self._config.request_model
            metric_attributes: dict[str, AttributeValue] = {
                "gen_ai.operation.name": self._config.model_operation,
                "gen_ai.provider.name": provider_name,
            }
            name: str = self._config.model_operation
            if request_model:
                metric_attributes["gen_ai.request.model"] = request_model
                name += f" {request_model}"
            if settings:
                if settings.reasoning_effort is not None:
                    attributes["dura_agent.model.reasoning_effort"] = settings.reasoning_effort
                if settings.context_window_tokens is not None:
                    attributes["dura_agent.model.context_window_tokens"] = (
                        settings.context_window_tokens
                    )
        else:
            metric_attributes = {
                **agent_attributes,
                "gen_ai.tool.name": operation.name,
                "gen_ai.tool.type": "function",
            }
            attributes["gen_ai.operation.name"] = "execute_tool"
            attributes["gen_ai.tool.call.id"] = operation.operation_id
            name = f"execute_tool {operation.name}"
            if operation.name in ("load_skill", "load_skill_resource"):
                skill = operation.arguments.get("name")
                path = operation.arguments.get("path")
                if isinstance(skill, str) and skill:
                    attributes["gen_ai.skill.name"] = skill
                if operation.name == "load_skill":
                    if isinstance(skill, str) and skill:
                        name += f" {skill}"
                elif isinstance(path, str) and _canonical_resource(path):
                    attributes["gen_ai.skill.resource.name"] = path
                    if isinstance(skill, str) and skill:
                        name += f" {skill}"
                    name += f" {path}"
        attributes.update(metric_attributes)
        parent = set_span_in_context(run.span) if run and run.span else None
        self._start(
            self._call_key(context),
            name,
            category,
            attributes,
            metric_attributes,
            parent,
        )
        observation = self._active[self._call_key(context)]
        if observation.span is not None:
            try:
                observation.token = attach(set_span_in_context(observation.span))
            except Exception:
                logger.exception("GenAI call context attachment failed")

    def _call_key(self, context: CallObservationContext) -> Key:
        return (
            context.session_id,
            context.run_id or "",
            context.operation.operation_id,
        )

    async def _model_completed(
        self, context: CallObservationContext, result: ReasoningEvent
    ) -> None:
        attributes: dict[str, AttributeValue] = {}
        for value, key in (
            (result.input_tokens, "gen_ai.usage.input_tokens"),
            (result.output_tokens, "gen_ai.usage.output_tokens"),
            (result.response_model, "gen_ai.response.model"),
            (result.response_id, "gen_ai.response.id"),
        ):
            if value is not None:
                attributes[key] = value
        if result.stop_reason is not None:
            attributes["gen_ai.response.finish_reasons"] = (result.stop_reason,)
        self._finish(self._call_key(context), attributes=attributes, usage=result)

    async def _tool_completed(
        self, context: CallObservationContext, result: ToolCallResult
    ) -> None:
        attributes: dict[str, AttributeValue] = {}
        error = None
        if isinstance(result, InputRequestedEvent):
            attributes["dura_agent.operation.state"] = "waiting"
            attributes["dura_agent.input.request_id"] = result.request.request_id
        else:
            attributes["dura_agent.operation.outcome"] = result.outcome
            if result.outcome != "succeeded":
                error = f"tool_{result.outcome}"
        self._finish(self._call_key(context), attributes=attributes, error=error)

    async def _call_failed(self, context: CallObservationContext, error: Exception) -> None:
        self._finish(self._call_key(context), error=_error_type(error))

    async def _call_cancelled(self, context: CallObservationContext) -> None:
        self._finish(self._call_key(context), attributes={"dura_agent.cancelled": True})

    async def _run_completed(self, context: RunContext, result: RunOutcome) -> None:
        self._finish(
            (
                context.session_id,
                context.run_id,
                "",
            ),
            attributes={"dura_agent.run.state": result.state.value},
            error="agent_blocked" if result.state == RunState.BLOCKED else None,
        )

    async def _run_failed(self, context: RunContext, error: Exception) -> None:
        self._finish(
            (
                context.session_id,
                context.run_id,
                "",
            ),
            error=_error_type(error),
        )

    async def _run_cancelled(self, context: RunContext) -> None:
        self._finish(
            (
                context.session_id,
                context.run_id,
                "",
            ),
            attributes={"dura_agent.cancelled": True},
        )

    def _finish(
        self,
        key: Key,
        *,
        attributes: dict[str, AttributeValue] | None = None,
        error: str | None = None,
        usage: ReasoningEvent | None = None,
    ) -> None:
        observation = self._active.pop(key, None)
        if observation is None:
            return
        if observation.token is not None:
            try:
                detach(observation.token)
            except Exception:
                logger.exception("GenAI call context detachment failed")
        elapsed = max(0, perf_counter_ns() - observation.start_clock)
        metric_attributes = dict(observation.metric_attributes)
        if error is not None:
            metric_attributes["error.type"] = error
        if usage is not None and usage.response_model is not None:
            metric_attributes["gen_ai.response.model"] = usage.response_model
        span = observation.span
        if span is not None:
            try:
                span.set_attributes(attributes or {})
                if error is not None:
                    span.set_attribute("error.type", error)
                    span.set_status(StatusCode.ERROR)
            except Exception:
                logger.exception("GenAI span completion failed")
            finally:
                try:
                    span.end(end_time=observation.start_time + elapsed)
                except Exception:
                    logger.exception("GenAI span export failed")
        try:
            self._durations[observation.category].record(elapsed / 1e9, metric_attributes)
        except Exception:
            logger.exception("GenAI duration recording failed")
        if usage is not None:
            for direction, count in (
                ("input", usage.input_tokens),
                ("output", usage.output_tokens),
            ):
                if count is None:
                    continue
                try:
                    self._usage[direction].add(
                        count, {**metric_attributes, "gen_ai.token.modality": "unknown"}
                    )
                except Exception:
                    logger.exception("GenAI token counter recording failed")
                try:
                    self._tokens[direction].record(count, metric_attributes)
                except Exception:
                    logger.exception("GenAI token histogram recording failed")
        if observation.category == "agent":
            for category, count in (
                ("inference", observation.inference_calls),
                ("tool", observation.tool_calls),
            ):
                try:
                    self._calls[category].record(count, observation.metric_attributes)
                except Exception:
                    logger.exception("GenAI call count recording failed")


def _error_type(error: Exception) -> str:
    return f"{type(error).__module__}.{type(error).__qualname__}"


def _canonical_resource(path: str) -> bool:
    parsed = PurePosixPath(path)
    return bool(
        path
        and path != "."
        and not parsed.is_absolute()
        and ".." not in parsed.parts
        and "\\" not in path
        and parsed.as_posix() == path
    )
