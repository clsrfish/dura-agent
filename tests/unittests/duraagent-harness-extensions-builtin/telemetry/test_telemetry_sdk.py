"""Behavioral tests for telemetry event-loop hygiene, buffer bounds, and console budgets."""

import asyncio
import gc
import http.server
import json
import threading
import weakref
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

import pytest

from duraagent.harness.domain import ModelToolCall, SessionChoices
from duraagent.harness.extensions.api import BoundTool, Extension, Json, ToolDefinition
from duraagent.harness.extensions.builtin.telemetry import TelemetryConfig, telemetry
from duraagent.harness.runtime import ModelResponse, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.testing import create_store
from tests._support.otlp import collector as collector
from tests._support.otlp import logs as otlp_logs
from tests._support.otlp import spans as otlp_spans
from tests._support.spec import spec


@runtime_checkable
class _AroundInterceptor(Protocol):
    async def around(
        self, context: object, call_next: Callable[[], Awaitable[object]]
    ) -> object: ...


@dataclass(frozen=True)
class _NoArgs:
    pass


async def _run_single_turn(
    tmp_path, name: str, config: TelemetryConfig, prompt: str, *, capsys=None
) -> None:
    store = create_store(location=tmp_path / name, now=lambda: datetime.now(UTC))
    await store.initialize()
    provider = MockModelProvider(
        [ModelResponse(session_id="template", call_id="template", content="ok")]
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(provider.extension(), telemetry(config)),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.create_session(session_id=name)
    await runtime.submit_message(session_id=name, content=prompt)
    if capsys is not None:
        capsys.readouterr()
    await runtime.run(session_id=name)


@spec(
    given="concurrent OTLP telemetry runs on separate event loops",
    when="each loop closes and GC runs",
    then="no closed event loop is retained by the OTLP export gate",
)
def test_telemetry_does_not_retain_closed_event_loops_across_runs(tmp_path, monkeypatch):
    received_paths: list[str] = []

    class _Collector(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            received_paths.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-protobuf")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format, *args):
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Collector)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
    for signal in ("TRACES", "LOGS"):
        monkeypatch.delenv(f"OTEL_EXPORTER_OTLP_{signal}_ENDPOINT", raising=False)
        monkeypatch.delenv(f"OTEL_EXPORTER_OTLP_{signal}_HEADERS", raising=False)

    loops: list[weakref.ReferenceType[asyncio.AbstractEventLoop]] = []

    async def run_concurrent(index: int) -> None:
        loops.append(weakref.ref(asyncio.get_running_loop()))
        config = TelemetryConfig(enabled=True, exporter="otlp_http")
        await asyncio.gather(
            _run_single_turn(tmp_path, f"loop-{index}-a", config, "hello-a"),
            _run_single_turn(tmp_path, f"loop-{index}-b", config, "hello-b"),
        )

    try:
        for index in range(3):
            asyncio.run(run_concurrent(index))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    gc.collect()
    assert len(received_paths) >= 6
    assert all(loop() is None for loop in loops)


@spec(
    given="a single run generating more than 2048 spans and logs",
    when="telemetry exports via OTLP",
    then="each signal retains at most 2048 records and logs an overflow diagnostic",
)
async def test_buffers_keep_exactly_the_declared_capacity_and_diagnose_overflow(
    tmp_path, collector, caplog
):
    requests, _ = collector
    telemetry_ext = telemetry(TelemetryConfig(enabled=True, exporter="otlp_http"))
    telemetry_around = telemetry_ext.tool_call[0]
    assert isinstance(telemetry_around, _AroundInterceptor)

    async def noop(arguments, context) -> Json:
        return {"ok": True}

    class _BurstToolInterceptor:
        id = "burst-tools"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            report = await call_next()

            async def replay():
                return report

            for _ in range(2050):
                await telemetry_around.around(context, replay)
            return report

    tool_ext = Extension(
        id="noop-tools",
        version="1",
        tools=(
            BoundTool(
                definition=ToolDefinition(name="ping"),
                arguments_type=_NoArgs,
                handler=noop,
            ),
        ),
        tool_call=(_BurstToolInterceptor(),),
    )
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                stop_reason="tool_calls",
                tool_calls=(ModelToolCall(tool_call_id="c-0", name="ping", arguments={}),),
            ),
            ModelResponse(session_id="template", call_id="template", content="done"),
        ]
    )
    store = create_store(location=tmp_path / "overflow", now=lambda: datetime.now(UTC))
    await store.initialize()
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(provider.extension(), tool_ext, telemetry_ext),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.create_session(session_id="overflow")
    await runtime.submit_message(session_id="overflow", content="burst")
    requests.clear()
    await runtime.run(session_id="overflow")

    assert len(otlp_spans(requests)) == 2048
    assert len(otlp_logs(requests)) == 2048
    assert "OpenTelemetry span buffer capacity failed" in caplog.text
    assert "OpenTelemetry log buffer capacity failed" in caplog.text


@spec(
    given="telemetry console export for traces or logs",
    when="a run stays under vs exceeds the 8 MiB per-signal budget",
    then="under-budget emits valid JSON and over-budget drops the entire signal with a diagnostic",
)
@pytest.mark.parametrize("signal", ["traces", "logs"])
async def test_console_byte_budget_drops_oversized_signal_not_partial_records(
    tmp_path, signal, capsys, caplog
):
    config = TelemetryConfig(
        enabled=True,
        traces=signal == "traces",
        logs=signal == "logs",
        capture_content="SPAN_ONLY" if signal == "traces" else "EVENT_ONLY",
    )

    capsys.readouterr()
    await _run_single_turn(tmp_path, f"small-{signal}", config, "hello \u00e9")
    small = capsys.readouterr()
    assert small.out == ""
    assert small.err.strip()
    decoded = []
    remaining = small.err.lstrip()
    while remaining:
        item, end = json.JSONDecoder().raw_decode(remaining)
        decoded.append(item)
        remaining = remaining[end:].lstrip()
    assert len(decoded) >= 1
    assert "OpenTelemetry" not in caplog.text

    caplog.clear()
    await _run_single_turn(
        tmp_path, f"oversized-{signal}", config, "x" * (9 * 1024 * 1024), capsys=capsys
    )
    oversized = capsys.readouterr()
    assert oversized.out == ""
    assert oversized.err == ""
    assert f"OpenTelemetry console {signal} failed (ValueError)" in caplog.text


@spec(
    given="both traces and logs enabled with a 4.5 MiB captured prompt",
    when="exporting to console",
    then="combined stderr exceeds 8 MiB because traces and logs enforce independent 8 MiB budgets",
)
async def test_console_traces_and_logs_have_independent_byte_budgets(tmp_path, capsys, caplog):
    config = TelemetryConfig(
        enabled=True,
        traces=True,
        logs=True,
        capture_content="SPAN_AND_EVENT",
    )
    payload = "x" * 4_500_000
    capsys.readouterr()
    await _run_single_turn(tmp_path, "both-signals", config, payload)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert len(captured.err.encode("utf-8")) > 8_388_608
    assert "OpenTelemetry" not in caplog.text
    decoded = []
    remaining = captured.err.lstrip()
    while remaining:
        item, end = json.JSONDecoder().raw_decode(remaining)
        decoded.append(item)
        remaining = remaining[end:].lstrip()
    assert len(decoded) >= 2
