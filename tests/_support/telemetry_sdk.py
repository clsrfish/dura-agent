"""Public OpenTelemetry SDK observation fixture for telemetry behavioral tests."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter, SimpleLogRecordProcessor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


@dataclass
class ObservedProvider:
    kind: str
    closed: bool = False


@pytest.fixture
def observed(monkeypatch):
    providers: list[ObservedProvider] = []
    spans: list = []
    logs: list = []
    log_items: list = []

    orig_tp_init = TracerProvider.__init__
    orig_tp_shutdown = TracerProvider.shutdown
    orig_lp_init = LoggerProvider.__init__
    orig_lp_shutdown = LoggerProvider.shutdown

    span_exporters: dict[int, tuple[ObservedProvider, InMemorySpanExporter]] = {}
    log_exporters: dict[int, tuple[ObservedProvider, InMemoryLogRecordExporter]] = {}

    def tp_init(self, *args, **kwargs):
        orig_tp_init(self, *args, **kwargs)
        exporter = InMemorySpanExporter()
        self.add_span_processor(SimpleSpanProcessor(exporter))
        entry = ObservedProvider(kind="traces")
        providers.append(entry)
        span_exporters[id(self)] = (entry, exporter)

    def tp_shutdown(self, *args, **kwargs):
        pair = span_exporters.pop(id(self), None)
        if pair is not None:
            entry, exporter = pair
            spans.extend(exporter.get_finished_spans())
            entry.closed = True
        return orig_tp_shutdown(self, *args, **kwargs)

    def lp_init(self, *args, **kwargs):
        orig_lp_init(self, *args, **kwargs)
        exporter = InMemoryLogRecordExporter()
        self.add_log_record_processor(SimpleLogRecordProcessor(exporter))
        entry = ObservedProvider(kind="logs")
        providers.append(entry)
        log_exporters[id(self)] = (entry, exporter)

    def lp_shutdown(self, *args, **kwargs):
        pair = log_exporters.pop(id(self), None)
        if pair is not None:
            entry, exporter = pair
            finished = exporter.get_finished_logs()
            log_items.extend(finished)
            logs.extend(item.log_record for item in finished)
            entry.closed = True
        return orig_lp_shutdown(self, *args, **kwargs)

    monkeypatch.setattr(TracerProvider, "__init__", tp_init)
    monkeypatch.setattr(TracerProvider, "shutdown", tp_shutdown)
    monkeypatch.setattr(LoggerProvider, "__init__", lp_init)
    monkeypatch.setattr(LoggerProvider, "shutdown", lp_shutdown)

    yield providers, spans, logs, log_items

    assert all(entry.closed for entry in providers)
