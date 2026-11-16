"""Tests for _sdk.py."""

import asyncio
import gc
import json
import weakref

import pytest

from duraagent.harness.extensions.builtin.telemetry import (
    TelemetryConfig,
    _sdk,
)
from tests._support.telemetry_sdk import observed as observed


def test_export_gate_does_not_retain_closed_event_loops_after_contention():
    loops = []

    async def contend():
        loop = asyncio.get_running_loop()
        loops.append(weakref.ref(loop))
        gate = _sdk._export_gates.setdefault(loop, asyncio.Lock())
        async with gate:
            exporting = asyncio.create_task(_sdk._otlp((), (), 1))
            await asyncio.sleep(0)
            assert not exporting.done()
        await exporting

    for _ in range(3):
        asyncio.run(contend())
    gc.collect()
    assert all(loop() is None for loop in loops)


async def test_buffers_keep_exactly_the_declared_capacity_and_diagnose_overflow(observed, caplog):
    _, spans, logs = observed
    scope = _sdk.Scope(TelemetryConfig(enabled=True), "capacity", "run")
    tracer = scope.traces.get_tracer("capacity")
    for index in range(2049):
        tracer.start_span("capacity").end()
        scope.emit("capacity", {"index": index})
    assert len(scope.spans.get_finished_spans()) == len(scope.logs.get_finished_logs()) == 2048
    assert "span buffer capacity" in caplog.text and "log buffer capacity" in caplog.text
    await scope.close()
    assert len(spans) == len(logs) == 2048


@pytest.mark.parametrize("signal", ["traces", "logs"])
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("extra", [0, 1])
async def test_console_exact_byte_budget_drops_whole_signal_not_partial_records(
    signal, count, extra, capsys, caplog
):
    config = TelemetryConfig(enabled=True, traces=signal == "traces", logs=signal == "logs")

    async def export(payload):
        scope = _sdk.Scope(config, "capacity", "run")
        for index in range(count):
            attrs = {"payload": payload if index == count - 1 else "first", "unicode": "\u00e9"}
            if signal == "traces":
                span = scope.traces.get_tracer("capacity").start_span(
                    "capacity", attributes=attrs, start_time=1
                )
                span.end(end_time=2)
            else:
                scope.emit("capacity", attrs, timestamp=1)
        await scope.close()
        assert scope.closed
        captured = capsys.readouterr()
        assert captured.out == ""
        return captured.err

    overhead = len((await export("")).encode("utf-8"))
    text = await export("x" * (8 * 1024 * 1024 + extra - overhead))
    if extra:
        assert text == ""
        assert f"OpenTelemetry console {signal} failed (ValueError)" in caplog.text
    else:
        assert len(text.encode("utf-8")) == 8_388_608 and "OpenTelemetry" not in caplog.text
        decoded = []
        while text.strip():
            item, end = json.JSONDecoder().raw_decode(text.lstrip())
            decoded.append(item)
            text = text.lstrip()[end:]
        assert len(decoded) == count


async def test_console_traces_and_logs_have_independent_byte_budgets(capsys, caplog):
    scope = _sdk.Scope(TelemetryConfig(enabled=True), "capacity", "run")
    payload = "x" * 4_500_000
    scope.traces.get_tracer("capacity").start_span("capacity", attributes={"value": payload}).end()
    scope.emit("capacity", {"value": payload})
    await scope.close()
    captured = capsys.readouterr()
    assert captured.out == "" and len(captured.err.encode("utf-8")) > 8_388_608
    first, end = json.JSONDecoder().raw_decode(captured.err)
    second = json.loads(captured.err[end:])
    assert first["attributes"]["value"] == second["attributes"]["value"] == payload
    assert "OpenTelemetry" not in caplog.text
