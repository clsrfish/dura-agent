import pytest
from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from duraagent.harness.extensions.builtin.telemetry import (
    _sdk,
)


@pytest.fixture
def observed(monkeypatch):
    scopes, spans, logs = [], [], []
    original = _sdk.Scope.__init__

    def initialize(self, *args):
        original(self, *args)
        scopes.append(self)

    async def deliver(self, recorded_spans, recorded_logs):
        assert isinstance(self.spans, InMemorySpanExporter)
        assert isinstance(self.logs, InMemoryLogRecordExporter)
        spans.extend(recorded_spans)
        logs.extend(item.log_record for item in recorded_logs)

    monkeypatch.setattr(_sdk.Scope, "__init__", initialize)
    monkeypatch.setattr(_sdk.Scope, "deliver", deliver)
    yield scopes, spans, logs
    assert all(scope.closed for scope in scopes)
    assert all(
        not scope.spans.get_finished_spans() and not scope.logs.get_finished_logs()
        for scope in scopes
    )
