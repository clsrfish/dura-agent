"""Real-process SIGKILL crash recovery across Service daemon restarts."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from tests._support.spec import spec

TOKEN = "test-only-crash-recovery-token-not-a-credential"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _service_cmd(*args: str) -> list[str]:
    script = Path(sys.executable).parent / "dura-agent-service"
    if script.is_file():
        return [str(script), *args]
    return [sys.executable, "-m", "duraagent.services", *args]


def _wait_for_healthz(base_url: str, proc: subprocess.Popen[str], timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stdout, stderr = proc.communicate(timeout=5)
            raise AssertionError(
                f"dura-agent-service exited early with {proc.returncode}: "
                f"stdout={stdout!r} stderr={stderr!r}"
            )
        try:
            with urllib.request.urlopen(f"{base_url}/healthz", timeout=1.0) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception as error:
            last_error = error
        time.sleep(0.1)
    raise AssertionError(f"Service did not become healthy at {base_url}/healthz: {last_error}")


def _http_json(
    method: str,
    url: str,
    body: dict[str, Any] | None = None,
    *,
    timeout: float = 10.0,
) -> Any:
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Authorization": f"Bearer {TOKEN}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class _ScriptedOpenAIServer:
    """Minimal local OpenAI-compatible HTTP server for deterministic subprocess crash tests."""

    def __init__(self, handler_fn):
        self._handler_fn = handler_fn
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8")) if raw else {}
                with outer._lock:
                    outer.requests.append(payload)
                    index = len(outer.requests) - 1
                result = outer._handler_fn(index, payload)
                encoded = json.dumps(result).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                with contextlib.suppress(BrokenPipeError):
                    self.wfile.write(encoded)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def _openai_text_response(text: str, *, response_id: str = "chatcmpl-1") -> dict[str, Any]:
    return {
        "id": response_id,
        "object": "chat.completion",
        "created": 1700000000,
        "model": "crash-test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    }


def _openai_tool_call_response(
    tool_call_id: str,
    name: str,
    arguments: dict[str, Any],
    *,
    response_id: str = "chatcmpl-tool",
) -> dict[str, Any]:
    return {
        "id": response_id,
        "object": "chat.completion",
        "created": 1700000000,
        "model": "crash-test-model",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": tool_call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
    }


def _write_config(
    config_file: Path,
    *,
    port: int,
    data_dir: Path,
    workspace_dir: Path,
    mock_port: int,
    require_approval: list[str] | None = None,
) -> None:
    approval_block = ""
    if require_approval:
        items = ", ".join(json.dumps(name) for name in require_approval)
        approval_block = f"\n[approval]\nrequire_approval = [{items}]\n"
    config_file.write_text(
        f"""
[service]
host = "127.0.0.1"
port = {port}
shutdown_timeout_seconds = 5.0

[service.auth]
token_env = "DURA_AGENT_TOKEN"
required = true

[storage]
data_dir = "{data_dir.as_posix()}"
{approval_block}
[workspace]
root = "{workspace_dir.as_posix()}"

[providers.local]
type = "openai-compatible"
vendor = "mock"
base_url = "http://127.0.0.1:{mock_port}/v1"
models = ["crash-test-model"]
""",
        encoding="utf-8",
    )


def _start_daemon(config_file: Path, base_url: str) -> subprocess.Popen[str]:
    env = {**os.environ, "DURA_AGENT_TOKEN": TOKEN}
    proc = subprocess.Popen(
        _service_cmd("--config", str(config_file)),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _wait_for_healthz(base_url, proc)
    return proc


def _call_request_fields(call: dict[str, Any]) -> dict[str, Any]:
    return ((call.get("request") or {}).get("record") or {}).get("fields") or {}


def _call_result_fields(call: dict[str, Any]) -> dict[str, Any]:
    return ((call.get("result") or {}).get("record") or {}).get("fields") or {}


def _wait_session_condition(
    base_url: str,
    session_id: str,
    predicate,
    *,
    timeout: float = 15.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        last = _http_json("GET", f"{base_url}/v1/sessions/{session_id}")
        if predicate(last):
            return last
        time.sleep(0.1)
    raise AssertionError(
        f"Session {session_id} did not satisfy condition within {timeout}s; last={last!r}"
    )


@spec(
    given="a Service daemon killed with SIGKILL during an in-flight model call",
    when="restarting the daemon on the same store and posting a continuation",
    then="the interrupted Session resumes and completes the model turn cleanly",
)
def test_sigkill_mid_model_call_recovers_after_daemon_restart(tmp_path: Path):
    first_request_arrived = threading.Event()
    release_first_request = threading.Event()

    def handle_model(index: int, _payload: dict[str, Any]) -> dict[str, Any]:
        if index == 0:
            first_request_arrived.set()
            release_first_request.wait(timeout=15.0)
            return _openai_text_response("should not be delivered to killed process")
        return _openai_text_response("Recovered cleanly after SIGKILL.")

    mock_server = _ScriptedOpenAIServer(handle_model)
    mock_server.start()
    data_dir = tmp_path / "store"
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    config_file = tmp_path / "duraagent.toml"

    proc1: subprocess.Popen[str] | None = None
    proc2: subprocess.Popen[str] | None = None
    try:
        port1 = _free_port()
        base_url1 = f"http://127.0.0.1:{port1}"
        _write_config(
            config_file,
            port=port1,
            data_dir=data_dir,
            workspace_dir=workspace_dir,
            mock_port=mock_server.port,
        )
        proc1 = _start_daemon(config_file, base_url1)

        _http_json(
            "POST",
            f"{base_url1}/v1/sessions",
            {"session_id": "crash-mid-model", "model": "local/mock/crash-test-model"},
        )
        _http_json(
            "POST",
            f"{base_url1}/v1/sessions/crash-mid-model/messages",
            {"content": "Hello before crash"},
        )

        assert first_request_arrived.wait(timeout=10.0), "Model request never reached mock server"
        # Hard crash mid-model-call!
        os.kill(proc1.pid, signal.SIGKILL)
        proc1.wait(timeout=5)
        release_first_request.set()

        # Restart daemon immediately on the exact same SQLite data_dir
        port2 = _free_port()
        base_url2 = f"http://127.0.0.1:{port2}"
        _write_config(
            config_file,
            port=port2,
            data_dir=data_dir,
            workspace_dir=workspace_dir,
            mock_port=mock_server.port,
        )
        proc2 = _start_daemon(config_file, base_url2)

        # Resume the interrupted session and verify it completes cleanly without hanging
        _http_json("POST", f"{base_url2}/v1/sessions/crash-mid-model/continuations", {})
        snapshot = _wait_session_condition(
            base_url2,
            "crash-mid-model",
            lambda s: (
                not s["pending_inputs"] and not s["calls"] and s["usage"]["model_call_count"] == 1
            ),
            timeout=15.0,
        )
        assert snapshot["session_id"] == "crash-mid-model"
        history = _http_json("GET", f"{base_url2}/v1/sessions/crash-mid-model/history")
        assert any(
            (item["event"].get("record") or {}).get("type") == "ModelResultEvent"
            and ((item["event"].get("record") or {}).get("fields") or {}).get("content")
            == "Recovered cleanly after SIGKILL."
            for item in history
        )
    finally:
        release_first_request.set()
        for proc in (proc1, proc2):
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        mock_server.stop()


@spec(
    given="a Service daemon killed with SIGKILL while a shell tool subprocess is executing",
    when="restarting the daemon on the same store and posting a continuation",
    then=(
        "the Session recovers the interrupted tool turn and completes the follow-up model response"
    ),
)
def test_sigkill_mid_tool_execution_recovers_after_daemon_restart(tmp_path: Path):
    marker_file = tmp_path / "workspace" / "tool_started.marker"

    def handle_model(index: int, _payload: dict[str, Any]) -> dict[str, Any]:
        if index == 0:
            return _openai_tool_call_response(
                "tc-sleep",
                "run_shell",
                {
                    "command": (
                        f'{sys.executable} -c "import pathlib, time; '
                        f"pathlib.Path({str(marker_file)!r}).write_text('started'); "
                        f'time.sleep(2)"'
                    )
                },
            )
        return _openai_text_response("Recovered after mid-tool SIGKILL.")

    mock_server = _ScriptedOpenAIServer(handle_model)
    mock_server.start()
    data_dir = tmp_path / "store"
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    config_file = tmp_path / "duraagent.toml"

    proc1: subprocess.Popen[str] | None = None
    proc2: subprocess.Popen[str] | None = None
    try:
        port1 = _free_port()
        base_url1 = f"http://127.0.0.1:{port1}"
        _write_config(
            config_file,
            port=port1,
            data_dir=data_dir,
            workspace_dir=workspace_dir,
            mock_port=mock_server.port,
        )
        proc1 = _start_daemon(config_file, base_url1)

        _http_json(
            "POST",
            f"{base_url1}/v1/sessions",
            {"session_id": "crash-mid-tool", "model": "local/mock/crash-test-model"},
        )
        _http_json(
            "POST",
            f"{base_url1}/v1/sessions/crash-mid-tool/messages",
            {"content": "Run a slow tool"},
        )

        # Wait until the tool subprocess has actually started running
        deadline = time.monotonic() + 10.0
        while not marker_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert marker_file.exists(), "Tool subprocess never started"

        # Hard crash mid-tool!
        os.kill(proc1.pid, signal.SIGKILL)
        proc1.wait(timeout=5)

        # Restart daemon immediately on the same store
        port2 = _free_port()
        base_url2 = f"http://127.0.0.1:{port2}"
        _write_config(
            config_file,
            port=port2,
            data_dir=data_dir,
            workspace_dir=workspace_dir,
            mock_port=mock_server.port,
        )
        proc2 = _start_daemon(config_file, base_url2)

        _http_json("POST", f"{base_url2}/v1/sessions/crash-mid-tool/continuations", {})
        snapshot = _wait_session_condition(
            base_url2,
            "crash-mid-tool",
            lambda s: (
                not s["pending_inputs"]
                and not s["calls"]
                and s["usage"]["model_call_count"] == 2
                and s["usage"]["tool_call_count"] == 1
            ),
            timeout=15.0,
        )
        assert snapshot["session_id"] == "crash-mid-tool"
        history = _http_json("GET", f"{base_url2}/v1/sessions/crash-mid-tool/history")
        assert any(
            (item["event"].get("record") or {}).get("type") == "ModelResultEvent"
            and ((item["event"].get("record") or {}).get("fields") or {}).get("content")
            == "Recovered after mid-tool SIGKILL."
            for item in history
        )
    finally:
        for proc in (proc1, proc2):
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        mock_server.stop()


@spec(
    given="a Service daemon killed with SIGKILL while a Session awaits tool approval",
    when="restarting the daemon and submitting an approval receipt for the pending inquiry",
    then=(
        "the pending inquiry survives restart, the tool executes only after approval, and the "
        "turn completes"
    ),
)
def test_sigkill_pending_approval_preserves_inquiry_and_executes_after_restart(tmp_path: Path):

    def handle_model(index: int, _payload: dict[str, Any]) -> dict[str, Any]:
        if index == 0:
            return _openai_tool_call_response(
                "tc-write",
                "write_file",
                {"path": "approved.txt", "content": "written after crash recovery"},
            )
        return _openai_text_response("File written after restart approval.")

    mock_server = _ScriptedOpenAIServer(handle_model)
    mock_server.start()
    data_dir = tmp_path / "store"
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    config_file = tmp_path / "duraagent.toml"

    proc1: subprocess.Popen[str] | None = None
    proc2: subprocess.Popen[str] | None = None
    try:
        port1 = _free_port()
        base_url1 = f"http://127.0.0.1:{port1}"
        _write_config(
            config_file,
            port=port1,
            data_dir=data_dir,
            workspace_dir=workspace_dir,
            mock_port=mock_server.port,
            require_approval=["write_file"],
        )
        proc1 = _start_daemon(config_file, base_url1)

        _http_json(
            "POST",
            f"{base_url1}/v1/sessions",
            {"session_id": "crash-approval", "model": "local/mock/crash-test-model"},
        )
        _http_json(
            "POST",
            f"{base_url1}/v1/sessions/crash-approval/messages",
            {"content": "Write approved.txt"},
        )

        # Wait until the session is paused waiting for the derived approval inquiry
        waiting_snapshot = _wait_session_condition(
            base_url1,
            "crash-approval",
            lambda s: any(
                c["status"] == "executing" and _call_request_fields(c).get("name") == "inquire"
                for c in s["calls"]
            ),
            timeout=10.0,
        )
        inquiry_calls = [
            c
            for c in waiting_snapshot["calls"]
            if c["status"] == "executing" and _call_request_fields(c).get("name") == "inquire"
        ]
        assert len(inquiry_calls) == 1
        inquiry_call_id = inquiry_calls[0]["call_id"]
        assert not (workspace_dir / "approved.txt").exists()

        # Hard crash while waiting on approval!
        os.kill(proc1.pid, signal.SIGKILL)
        proc1.wait(timeout=5)

        # Restart daemon on the same store
        port2 = _free_port()
        base_url2 = f"http://127.0.0.1:{port2}"
        _write_config(
            config_file,
            port=port2,
            data_dir=data_dir,
            workspace_dir=workspace_dir,
            mock_port=mock_server.port,
            require_approval=["write_file"],
        )
        proc2 = _start_daemon(config_file, base_url2)

        # Verify inquiry is still pending and file still does not exist
        restored = _http_json("GET", f"{base_url2}/v1/sessions/crash-approval")
        assert any(
            c["call_id"] == inquiry_call_id and c["status"] == "executing"
            for c in restored["calls"]
        )
        assert not (workspace_dir / "approved.txt").exists()

        # Approve the pending inquiry after restart
        _http_json(
            "POST",
            f"{base_url2}/v1/sessions/crash-approval/calls/{inquiry_call_id}/receipts",
            {"outcome": "succeeded", "result": {"answer": True}},
        )

        _wait_session_condition(
            base_url2,
            "crash-approval",
            lambda s: (
                not s["pending_inputs"] and not s["calls"] and s["usage"]["model_call_count"] == 2
            ),
            timeout=15.0,
        )
        history = _http_json("GET", f"{base_url2}/v1/sessions/crash-approval/history")
        assert any(
            (item["event"].get("record") or {}).get("type") == "ModelResultEvent"
            and ((item["event"].get("record") or {}).get("fields") or {}).get("content")
            == "File written after restart approval."
            for item in history
        )
        assert (workspace_dir / "approved.txt").read_text(encoding="utf-8") == (
            "written after crash recovery"
        )
    finally:
        for proc in (proc1, proc2):
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        mock_server.stop()
