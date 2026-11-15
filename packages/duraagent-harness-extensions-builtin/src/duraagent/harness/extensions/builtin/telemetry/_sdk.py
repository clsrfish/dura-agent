"""Invocation-owned SDK resources with buffered, deadline-bound asynchronous OTLP export."""

import asyncio
import logging
import os
import re
import sys
from collections.abc import Sequence
from io import StringIO
from urllib.parse import unquote, urlsplit
from weakref import WeakValueDictionary

from aiohttp import ClientSession, ClientTimeout
from opentelemetry._logs import LogRecord, SeverityNumber
from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.common._log_encoder import encode_logs
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.metrics import NoOpMeterProvider
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceResponse
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceResponse
from opentelemetry.sdk._logs import LoggerProvider, ReadableLogRecord
from opentelemetry.sdk._logs.export import (
    ConsoleLogRecordExporter,
    InMemoryLogRecordExporter,
    LogRecordExportResult,
    SimpleLogRecordProcessor,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExportResult,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.trace import INVALID_SPAN, set_span_in_context

from duraagent.harness.runtime import current_observation_context

from ._config import TelemetryConfig
from ._mapping import Attributes

logger = logging.getLogger(__name__)
_LIMIT = 2048
_MAX_PAYLOAD = 8 * 1024 * 1024
_export_gates: WeakValueDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = WeakValueDictionary()


def diagnose(stage: str, error: Exception | None = None) -> None:
    logger.warning(
        "OpenTelemetry %s failed (%s)",
        stage,
        "export rejected" if error is None else type(error).__name__,
    )


class _Spans(InMemorySpanExporter):
    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if len(self.get_finished_spans()) + len(spans) > _LIMIT:
            diagnose("span buffer capacity")
            return SpanExportResult.FAILURE
        return super().export(spans)


class _Logs(InMemoryLogRecordExporter):
    def export(self, batch: Sequence[ReadableLogRecord]) -> LogRecordExportResult:
        if len(self.get_finished_logs()) + len(batch) > _LIMIT:
            diagnose("log buffer capacity")
            return LogRecordExportResult.FAILURE
        return super().export(batch)


class _ConsoleBuffer(StringIO):
    def __init__(self):
        super().__init__()
        self.size = 0

    def write(self, value: str) -> int:
        size = len(value.encode("utf-8"))
        if self.size + size > _MAX_PAYLOAD:
            raise ValueError("Console batch exceeds the export size limit")
        self.size += size
        return super().write(value)


def _destination(signal: str) -> tuple[str, dict[str, str]]:
    prefix = f"OTEL_EXPORTER_OTLP_{signal.upper()}"
    endpoint = os.environ.get(f"{prefix}_ENDPOINT")
    if endpoint is None:
        endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
        endpoint = endpoint.rstrip("/") + f"/v1/{signal}"
    parsed = urlsplit(endpoint)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("OTLP endpoint must be HTTP(S), without credentials, query or fragment")
    headers = {}
    raw = os.environ.get(f"{prefix}_HEADERS", os.environ.get("OTEL_EXPORTER_OTLP_HEADERS", ""))
    for item in raw.split(",") if raw else ():
        name, separator, value = item.strip().partition("=")
        value = unquote(value, errors="strict")
        if (
            not separator
            or re.fullmatch(r"[!#$%&'*+.^_`|~0-9a-zA-Z-]+", name) is None
            or "\r" in value
            or "\n" in value
            or name.lower() in ("host", "content-length", "content-type")
        ):
            raise ValueError("Invalid host-side OTLP headers")
        headers[name] = value
    return endpoint, headers


async def _otlp(
    spans: Sequence[ReadableSpan], logs: Sequence[ReadableLogRecord], timeout: float
) -> None:
    gate = _export_gates.setdefault(asyncio.get_running_loop(), asyncio.Lock())
    async with (
        asyncio.timeout(timeout),
        gate,
        ClientSession(timeout=ClientTimeout(total=timeout), trust_env=False) as client,
    ):
        for signal, records in (("traces", spans), ("logs", logs)):
            if not records:
                continue
            try:
                endpoint, headers = _destination(signal)
                payload = (
                    encode_spans(spans).SerializeToString()
                    if signal == "traces"
                    else encode_logs(logs).SerializeToString()
                )
                if len(payload) > _MAX_PAYLOAD:
                    raise ValueError("OTLP batch exceeds the export size limit")
                async with client.post(
                    endpoint,
                    data=payload,
                    headers={**headers, "Content-Type": "application/x-protobuf"},
                    allow_redirects=False,
                ) as response:
                    if response.status != 200:
                        logger.warning(
                            "OpenTelemetry %s export rejected (HTTP %d)",
                            signal,
                            response.status,
                        )
                        continue
                    data = bytearray()
                    async for chunk in response.content.iter_chunked(8192):
                        data.extend(chunk)
                        if len(data) > 65536:
                            raise ValueError("OTLP response exceeds the response size limit")
                    acknowledgement = (
                        ExportTraceServiceResponse.FromString(bytes(data))
                        if signal == "traces"
                        else ExportLogsServiceResponse.FromString(bytes(data))
                    )
                    if acknowledgement.partial_success.ListFields():
                        diagnose(f"{signal} partial export")
            except Exception as error:
                diagnose(f"{signal} export", error)


class Scope:
    def __init__(self, config: TelemetryConfig, session_id: str, run_id: str | None):
        self.config = config
        self.session_id = session_id
        self.run_id = run_id
        self.observation_context = current_observation_context()
        self.closed = False
        self.spans = _Spans()
        self.logs = _Logs()
        self.traces: TracerProvider | None = None
        self.log_provider: LoggerProvider | None = None
        resource = Resource({"service.name": config.service_name})
        meters = NoOpMeterProvider()
        try:
            if config.traces:
                self.traces = TracerProvider(
                    resource=resource,
                    sampler=ALWAYS_ON,
                    shutdown_on_exit=False,
                    meter_provider=meters,
                )
                self.traces.add_span_processor(
                    SimpleSpanProcessor(self.spans, meter_provider=meters)
                )
            if config.logs:
                self.log_provider = LoggerProvider(
                    resource=resource, shutdown_on_exit=False, meter_provider=meters
                )
                self.log_provider.add_log_record_processor(
                    SimpleLogRecordProcessor(self.logs, meter_provider=meters)
                )
        except BaseException:
            self._shutdown()
            raise

    def emit(
        self,
        name: str,
        attributes: Attributes,
        *,
        severity: SeverityNumber = SeverityNumber.INFO,
        context: Context | None = None,
        timestamp: int | None = None,
    ) -> None:
        if self.log_provider is not None and not self.closed:
            # LogRecord otherwise treats an empty Context as the caller's current context.
            if context is not None and not context:
                context = set_span_in_context(INVALID_SPAN, context)
            self.log_provider.get_logger("duraagent.builtin.telemetry", "1").emit(
                LogRecord(
                    event_name=name,
                    timestamp=timestamp,
                    severity_number=severity,
                    severity_text=severity.name,
                    attributes=attributes,
                    context=context,
                )
            )

    def _shutdown(self) -> None:
        self.closed = True
        for provider in (self.traces, self.log_provider):
            if provider is not None:
                try:
                    if not provider.force_flush(
                        timeout_millis=int(self.config.export_timeout * 1000)
                    ):
                        diagnose("flush")
                except Exception as error:
                    diagnose("flush", error)
                try:
                    provider.shutdown()
                except Exception as error:
                    diagnose("shutdown", error)

    async def close(self) -> None:
        if self.closed:
            return
        self._shutdown()
        try:
            await self.deliver(self.spans.get_finished_spans(), self.logs.get_finished_logs())
        except Exception as error:
            diagnose("export", error)
        finally:
            self.spans.clear()
            self.logs.clear()

    async def deliver(
        self, spans: Sequence[ReadableSpan], logs: Sequence[ReadableLogRecord]
    ) -> None:
        if self.config.exporter == "otlp_http":
            await _otlp(spans, logs, float(self.config.export_timeout))
            return
        for signal, records in (("traces", spans), ("logs", logs)):
            if not records:
                continue
            with _ConsoleBuffer() as buffer:
                exporter = (
                    ConsoleSpanExporter(out=buffer)
                    if signal == "traces"
                    else ConsoleLogRecordExporter(out=buffer)
                )
                try:
                    if isinstance(exporter, ConsoleSpanExporter):
                        exporter.export(spans)
                    else:
                        exporter.export(logs)
                    sys.stderr.write(buffer.getvalue())
                    sys.stderr.flush()
                except Exception as error:
                    diagnose(f"console {signal}", error)
                finally:
                    exporter.shutdown()
