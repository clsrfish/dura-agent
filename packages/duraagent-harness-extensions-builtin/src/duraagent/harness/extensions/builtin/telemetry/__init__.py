"""Optional, nonbinding OpenTelemetry observation for builtin."""

import asyncio
from collections.abc import Awaitable, Callable
from contextvars import ContextVar, Token
from dataclasses import asdict

from opentelemetry import context as otel_context
from opentelemetry._logs import SeverityNumber
from opentelemetry.trace import Span, SpanKind, StatusCode, set_span_in_context

from duraagent.harness.domain._validation import Json
from duraagent.harness.domain.repositories import HistoryEntry
from duraagent.harness.extensions.api import (
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
)
from duraagent.harness.runtime import (
    InvocationContext,
    ModelInvocation,
    RunContext,
    current_observation_context,
)
from duraagent.harness.runtime._contracts import Report

from . import _mapping
from ._config import TelemetryConfig
from ._mapping import InvocationResult
from ._sdk import Scope, diagnose

__all__ = ["TelemetryConfig", "register", "telemetry"]

_active: ContextVar[Scope | None] = ContextVar("duraagent_builtin_telemetry", default=None)


def _open(config: TelemetryConfig, session_id: str, run_id: str | None = None) -> Scope | None:
    try:
        return Scope(config, session_id, run_id)
    except Exception as error:
        diagnose("initialization", error)
        return None


def _owns(scope: Scope | None, session_id: str) -> bool:
    return (
        scope is not None
        and not scope.closed
        and scope.session_id == session_id
        and scope.observation_context is not None
        and scope.observation_context == current_observation_context()
    )


def _start(
    scope: Scope, name: str, kind: SpanKind, attributes: _mapping.Attributes, *, root: bool = False
) -> tuple[Span | None, Token[otel_context.Context] | None]:
    if scope.traces is None:
        return None, None
    span = scope.traces.get_tracer("duraagent.builtin.telemetry", "1").start_span(
        name,
        context=otel_context.Context() if root else None,
        kind=kind,
        attributes=attributes,
    )
    try:
        token = otel_context.attach(set_span_in_context(span))
    except BaseException:
        try:
            span.end()
        except Exception as error:
            diagnose("span initialization cleanup", error)
        raise
    return span, token


def _end(span: Span | None, token: Token[otel_context.Context] | None) -> None:
    try:
        if token is not None:
            otel_context.detach(token)
    finally:
        if span is not None:
            span.end()


def telemetry(config: TelemetryConfig | None = None) -> Extension:
    settings = TelemetryConfig() if config is None else config
    settings.__post_init__()
    enabled = settings.enabled and (settings.traces or settings.logs)
    span_content = settings.capture_content in ("SPAN_ONLY", "SPAN_AND_EVENT")
    event_content = settings.capture_content in ("EVENT_ONLY", "SPAN_AND_EVENT")

    async def run(
        context: RunContext, call_next: Callable[[RunContext], Awaitable[object]]
    ) -> object:
        if not enabled:
            return await call_next(context)
        scope = _open(settings, context.session_id, context.run_id)
        active_token = _active.set(scope)
        span, token = None, None
        isolation_token = None
        attributes = _mapping.identity(context.session_id, context.run_id)
        attributes["gen_ai.operation.name"] = "invoke_agent"
        try:
            if scope is not None:
                try:
                    isolation_token = otel_context.attach(otel_context.Context())
                    span, token = _start(
                        scope, "invoke_agent", SpanKind.INTERNAL, attributes, root=True
                    )
                except Exception as error:
                    diagnose("run span initialization", error)
                    if isolation_token is None:
                        _active.set(None)
            try:
                return await call_next(context)
            except BaseException as error:
                try:
                    attributes["error.type"] = (
                        f"{type(error).__module__}.{type(error).__qualname__}"
                    )
                    if isinstance(error, asyncio.CancelledError):
                        attributes["duraagent.invocation.cancelled"] = True
                    if span is not None:
                        span.set_attributes(attributes)
                        if not isinstance(error, asyncio.CancelledError):
                            span.set_status(StatusCode.ERROR)
                    if scope is not None:
                        scope.emit(
                            "duraagent.run.failed",
                            attributes,
                            severity=SeverityNumber.ERROR,
                            context=otel_context.Context() if isolation_token is None else None,
                        )
                except Exception as observation_error:
                    diagnose("run failure observation", observation_error)
                raise
        finally:
            try:
                _end(span, token)
            except Exception as error:
                diagnose("run span shutdown", error)
            finally:
                try:
                    if isolation_token is not None:
                        otel_context.detach(isolation_token)
                except Exception as error:
                    diagnose("run context shutdown", error)
                finally:
                    _active.reset(active_token)
                    if scope is not None:
                        await scope.close()

    class _TelemetryAroundInterceptor:
        id = "builtin.telemetry"
        version = "1"
        phases = ("around",)

        @property
        def binding(self) -> dict[str, Json]:
            return {}

        async def around(
            self,
            context: InvocationContext,
            call_next: Callable[[], Awaitable[Report]],
        ) -> Report:
            scope = _active.get()
            if not enabled or scope is None or not _owns(scope, context.request.session_id):
                return await call_next()
            span, token = None, None
            attributes: _mapping.Attributes = {}
            try:
                name, kind, attributes = _mapping.invocation(context)
                if scope.run_id is not None:
                    attributes["duraagent.run.id"] = scope.run_id
                span_attributes = attributes.copy()
                if span_content:
                    span_attributes.update(_mapping.content(context))
                span, token = _start(scope, name, kind, span_attributes)
            except Exception as obs_error:
                diagnose("invocation span initialization", obs_error)
            result = InvocationResult()
            try:
                report = await call_next()
                result = InvocationResult(report=report)
                return report
            except BaseException as error:
                result = InvocationResult(
                    report=getattr(error, "report", None),
                    error_type=f"{type(error).__module__}.{type(error).__qualname__}",
                    cancelled=isinstance(error, asyncio.CancelledError),
                )
                raise
            finally:
                try:
                    details = _mapping.result_attributes(result)
                    if isinstance(context, ModelInvocation) and result.error_type is not None:
                        details.setdefault("gen_ai.response.finish_reasons", ["error"])
                    if span is not None:
                        span.set_attributes(details)
                        if span_content:
                            span.set_attributes(_mapping.content(context, result))
                        if "error.type" in details and not result.cancelled:
                            span.set_status(StatusCode.ERROR)
                    log_attributes = {**attributes, **details}
                    if event_content:
                        log_attributes.update(_mapping.content(context, result))
                    scope.emit(
                        "gen_ai.client.inference.operation.details"
                        if isinstance(context, ModelInvocation)
                        else "duraagent.tool.invocation.details",
                        log_attributes,
                        severity=SeverityNumber.DEBUG,
                    )
                except Exception as obs_error:
                    diagnose("invocation observation", obs_error)
                finally:
                    try:
                        _end(span, token)
                    except Exception as obs_error:
                        diagnose("invocation span shutdown", obs_error)

    around_interceptor = _TelemetryAroundInterceptor()

    async def event_commit(
        entry: HistoryEntry, call_next: Callable[[HistoryEntry], Awaitable[object]]
    ) -> object:
        if enabled and settings.logs:
            scope = _active.get()
            owned = not _owns(scope, entry.event.session_id)
            if owned:
                scope = _open(settings, entry.event.session_id)
            if scope is not None:
                try:
                    attributes, severity = _mapping.committed(entry)
                    if scope.run_id is not None:
                        attributes["duraagent.run.id"] = scope.run_id
                    scope.emit(
                        "duraagent.event.committed",
                        attributes,
                        severity=severity,
                        context=otel_context.Context() if owned else None,
                        timestamp=int(entry.recorded_at.timestamp() * 1_000_000_000),
                    )
                except Exception as error:
                    diagnose("committed event observation", error)
                finally:
                    if owned:
                        await scope.close()
        return await call_next(entry)

    return Extension(
        id="builtin.telemetry",
        version="1",
        config=asdict(settings),
        run=(run,),
        model_call=(around_interceptor,),
        tool_call=(around_interceptor,),
        event_commit=(event_commit,),
    )


def register(registry: ExtensionRegistry) -> ExtensionSpec:
    registry.register("builtin.telemetry", "1", TelemetryConfig, telemetry)
    return ExtensionSpec(id="builtin.telemetry", version="1")
