"""Tests for pluggable workspace shell sandbox backends."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

from duraagent.harness.extensions.api import Json, ToolContext
from duraagent.harness.extensions.workspace import (
    DEFAULT_SANDBOX_BACKEND,
    LocalSandboxBackend,
    RunShellArguments,
    SandboxRequest,
    SandboxResult,
    WorkspaceConfig,
    resolve_sandbox_backend,
    workspace,
)
from tests._support.spec import spec


def _ctx() -> ToolContext:
    return ToolContext(session_id="s1", call_id="c1", cancelled=asyncio.Event())


class _FakeSandboxBackend:
    def __init__(self, options: Mapping[str, Json]) -> None:
        self.name = str(options.get("label", "fake-sandbox"))
        self.requests: list[SandboxRequest] = []

    async def execute(
        self,
        request: SandboxRequest,
        *,
        cancelled: asyncio.Event,
    ) -> SandboxResult:
        self.requests.append(request)
        return SandboxResult(
            stdout=f"ran:{request.command}:net={request.allow_network}".encode(),
            stderr=b"",
            exit_code=0,
            timed_out=False,
        )


_LAST_BACKEND: _FakeSandboxBackend | None = None


def custom_sandbox_factory(options: Mapping[str, Json]) -> _FakeSandboxBackend:
    global _LAST_BACKEND
    _LAST_BACKEND = _FakeSandboxBackend(options)
    return _LAST_BACKEND


@spec(
    given="sandbox backend names",
    when="resolving",
    then="default works and invalid fail",
)
def test_resolve_sandbox_backend_defaults_and_errors():
    default = resolve_sandbox_backend(DEFAULT_SANDBOX_BACKEND)
    assert isinstance(default, LocalSandboxBackend)
    assert default.name == "local"

    with pytest.raises(ValueError, match="Unknown sandbox backend"):
        resolve_sandbox_backend("nonexistent-sandbox")

    with pytest.raises(TypeError, match="SandboxBackend"):
        resolve_sandbox_backend(
            "bad",
            backends={"bad": lambda _opts: "not-a-sandbox"},  # type: ignore[arg-type,return-value]
        )


@spec(
    given="a custom sandbox factory",
    when="running shell",
    then="it delegates with options",
)
async def test_workspace_run_shell_delegates_to_custom_sandbox_backend(tmp_path):
    spec = f"{__name__}:custom_sandbox_factory"
    ext = workspace(
        WorkspaceConfig(
            root=str(tmp_path),
            sandbox=spec,
            sandbox_allow_network=True,
            sandbox_options={"label": "docker-mock", "image": "python:3.14"},
        )
    )
    assert isinstance(ext.tools, tuple)
    tools = {t.definition.name: t for t in ext.tools}
    handler = tools["run_shell"].handler
    assert handler is not None
    result = await handler(RunShellArguments(command="echo hi"), _ctx())
    assert isinstance(result, dict)

    assert _LAST_BACKEND is not None
    assert len(_LAST_BACKEND.requests) == 1
    req = _LAST_BACKEND.requests[0]
    assert req.command == "echo hi"
    assert req.workspace_root == tmp_path.resolve()
    assert req.allow_network is True
    assert req.options == {"label": "docker-mock", "image": "python:3.14"}
    assert result["sandbox"] == "docker-mock"
    assert result["stdout"] == "ran:echo hi:net=True"
    assert result["exit_code"] == 0


@spec(
    given="macOS sandbox",
    when="writing files",
    then="workspace succeeds and outside fails",
)
@pytest.mark.skipif(
    sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists(),
    reason="requires macOS sandbox-exec",
)
async def test_macos_sandbox_allows_workspace_writes_and_blocks_outside_writes(tmp_path):
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    outside = Path.home() / ".duraagent_sandbox_probe_should_fail"
    assert not outside.exists()

    ext = workspace(WorkspaceConfig(root=str(ws_dir), sandbox="macos-sandbox"))
    assert isinstance(ext.tools, tuple)
    tools = {t.definition.name: t for t in ext.tools}
    handler = tools["run_shell"].handler
    assert handler is not None

    inside_res = await handler(
        RunShellArguments(command="printf ok > inside.txt && cat inside.txt"),
        _ctx(),
    )
    assert isinstance(inside_res, dict)
    assert inside_res["sandbox"] == "macos-sandbox"
    assert inside_res["exit_code"] == 0
    assert inside_res["stdout"] == "ok"
    assert (ws_dir / "inside.txt").read_text() == "ok"

    outside_res = await handler(
        RunShellArguments(command=f'printf nope > "{outside}"'),
        _ctx(),
    )
    assert isinstance(outside_res, dict)
    assert outside_res["exit_code"] != 0
    assert not outside.exists()
