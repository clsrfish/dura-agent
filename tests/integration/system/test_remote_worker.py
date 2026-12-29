"""System specification for RemoteToolWorker executing external Tool Calls over Service HTTP/WS."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from aiohttp.test_utils import TestServer

from duraagent.clients.cli.transport import HttpConnection
from duraagent.harness.domain import ModelToolCall, SessionChoices
from duraagent.harness.extensions.api import BoundTool, Extension, ToolDefinition
from duraagent.harness.runtime import ModelResponse, create_runtime
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.application.runtime import RuntimeEndpoint
from duraagent.services.bootstrap import create_app
from duraagent.services.infrastructure.storage import SqliteStore
from duraagent.services.protocol import Json
from tests._support.spec import spec


@dataclass(frozen=True)
class _RemoteCmdArgs:
    cmd: str


def _remote_tool_extension(name: str) -> Extension:
    return Extension(
        id=f"ext-{name}",
        version="1.0.0",
        tools=(
            BoundTool(
                definition=ToolDefinition(name=name, description=f"Remote tool {name}."),
                arguments_type=_RemoteCmdArgs,
                handler=None,
            ),
        ),
    )


@spec(
    given="a RemoteToolWorker connected to a DuraAgent Service over HTTP/WebSocket",
    when="a Session requests a remote tool that succeeds and another that raises an error",
    then=(
        "the worker executes each remote tool, submits succeeded/failed results, "
        "and the Session completes"
    ),
)
async def test_remote_worker_executes_external_tools_and_reports_results(tmp_path: Path) -> None:
    from duraagent.clients.cli.worker import RemoteToolWorker

    store = SqliteStore(location=tmp_path / "service", now=lambda: datetime.now(UTC))
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-remote-ok",
                        name="mac_mini_exec",
                        arguments={"cmd": "uname -m"},
                    ),
                ),
            ),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-remote-err",
                        name="mac_mini_fail",
                        arguments={"cmd": "bad"},
                    ),
                ),
            ),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="Remote work finished",
            ),
        ]
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            provider.extension(),
            _remote_tool_extension("mac_mini_exec"),
            _remote_tool_extension("mac_mini_fail"),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    endpoint = RuntimeEndpoint(runtime)
    service_app = create_app(runtime)

    executed: list[tuple[str, dict[str, Json]]] = []

    async def _handle_exec(arguments: dict[str, Json]) -> Json:
        executed.append(("mac_mini_exec", dict(arguments)))
        return {"stdout": "arm64", "exit_code": 0}

    def _handle_fail(arguments: dict[str, Json]) -> Json:
        executed.append(("mac_mini_fail", dict(arguments)))
        raise RuntimeError("permission denied on worker")

    try:
        async with TestServer(service_app) as service_server:
            service_url = str(service_server.make_url("/")).rstrip("/")
            await endpoint.create(session_id="sess-remote", model="mock/vendor/model")

            connection = HttpConnection(service_url)
            worker = RemoteToolWorker(
                connection=connection,
                handlers={
                    "mac_mini_exec": _handle_exec,
                    "mac_mini_fail": _handle_fail,
                },
            )
            stop_event = asyncio.Event()
            worker_task = asyncio.create_task(worker.run(stop_event=stop_event))
            try:
                await asyncio.sleep(0.05)
                await endpoint.send(session_id="sess-remote", content="run on mac mini")

                deadline = asyncio.get_running_loop().time() + 5.0
                while True:
                    history = await endpoint.history(session_id="sess-remote")
                    if any("Remote work finished" in str(item["event"]) for item in history):
                        break
                    if asyncio.get_running_loop().time() >= deadline:
                        raise TimeoutError("Session did not complete after remote worker execution")
                    await asyncio.sleep(0.03)
            finally:
                stop_event.set()
                await asyncio.wait_for(worker_task, timeout=3.0)

            assert executed == [
                ("mac_mini_exec", {"cmd": "uname -m"}),
                ("mac_mini_fail", {"cmd": "bad"}),
            ]
            history = await endpoint.history(session_id="sess-remote")
            outcomes_by_call_id: dict[str, str] = {}
            names_by_call_id: dict[str, str] = {}
            for item in history:
                record = item["event"].get("record")
                if not isinstance(record, dict):
                    continue
                fields = record.get("fields")
                if not isinstance(fields, dict):
                    continue
                if record.get("type") == "ToolCallRequestEvent":
                    names_by_call_id[str(fields["call_id"])] = str(fields["name"])
                elif record.get("type") == "ToolResultEvent":
                    outcomes_by_call_id[str(fields["call_id"])] = str(fields["outcome"])
            outcomes_by_tool = {
                names_by_call_id[cid]: outcome
                for cid, outcome in outcomes_by_call_id.items()
                if cid in names_by_call_id
            }
            assert outcomes_by_tool == {
                "mac_mini_exec": "succeeded",
                "mac_mini_fail": "failed",
            }
    finally:
        await runtime.close()
