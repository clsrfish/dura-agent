import asyncio

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
    ExportLogsServiceResponse,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)


@pytest.fixture
async def collector(monkeypatch):
    requests = []
    behavior = {"status": 200, "delay": 0, "partial": False}

    async def receive(request):
        data = await request.read()
        message = (
            ExportTraceServiceRequest.FromString(data)
            if request.path == "/v1/traces"
            else ExportLogsServiceRequest.FromString(data)
        )
        requests.append((request.path, dict(request.headers), data, message))
        await asyncio.sleep(behavior["delay"])
        if behavior["status"] != 200:
            return web.Response(status=behavior["status"], text="collector-private-error")
        response = (
            ExportTraceServiceResponse()
            if request.path == "/v1/traces"
            else ExportLogsServiceResponse()
        )
        if behavior["partial"]:
            response.partial_success.error_message = "collector-private-error"
        encoded = response.SerializeToString()
        stream = web.StreamResponse(headers={"Content-Type": "application/x-protobuf"})
        await stream.prepare(request)
        for byte in encoded:
            await stream.write(bytes([byte]))
            await asyncio.sleep(0)
        await stream.write_eof()
        return stream

    app = web.Application(client_max_size=16 * 1024 * 1024)
    app.router.add_post("/v1/{signal:traces|logs}", receive)
    for signal in ("TRACES", "LOGS"):
        monkeypatch.delenv(f"OTEL_EXPORTER_OTLP_{signal}_ENDPOINT", raising=False)
        monkeypatch.delenv(f"OTEL_EXPORTER_OTLP_{signal}_HEADERS", raising=False)
    async with TestServer(app, host="127.0.0.1") as server:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", str(server.make_url("/")).rstrip("/"))
        monkeypatch.setenv(
            "OTEL_EXPORTER_OTLP_HEADERS", "Authorization=Bearer%20test-only-otlp-secret"
        )
        yield requests, behavior


def spans(requests):
    return [
        span
        for path, _, _, message in requests
        if path == "/v1/traces"
        for resource in message.resource_spans
        for scope in resource.scope_spans
        for span in scope.spans
    ]


def logs(requests):
    return [
        log
        for path, _, _, message in requests
        if path == "/v1/logs"
        for resource in message.resource_logs
        for scope in resource.scope_logs
        for log in scope.log_records
    ]


def attributes(item):
    return {attribute.key: attribute.value for attribute in item.attributes}
