"""Service daemon CLI startup, health probing, integrated Web UI serving, and SIGTERM shutdown."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from tests._support.spec import spec

TOKEN = "test-only-daemon-service-token-not-a-credential"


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


@spec(
    given="a valid TOML daemon configuration with Bearer auth and a configured provider",
    when="starting the daemon, probing health, status, and models endpoints, and sending SIGTERM",
    then=(
        "health and authenticated endpoints succeed, unauthenticated requests get 401, and SIGTERM "
        "exits 0 without leaking tokens"
    ),
)
def test_daemon_cli_boots_from_toml_probes_endpoints_and_exits_cleanly_on_sigterm(tmp_path: Path):
    port = _free_port()
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    config_file = tmp_path / "duraagent.toml"
    config_file.write_text(
        f"""
[service]
host = "127.0.0.1"
port = {port}
shutdown_timeout_seconds = 10.0

[service.auth]
token_env = "DURA_AGENT_TOKEN"
required = true

[storage]
data_dir = "{(tmp_path / "store").as_posix()}"

[approval]
require_approval = ["write_file"]

[workspace]
root = "{workspace_dir.as_posix()}"

[providers.local]
type = "openai-compatible"
vendor = "ollama"
base_url = "http://127.0.0.1:11434/v1"
models = ["daemon-test-model"]
""",
        encoding="utf-8",
    )

    env = {**os.environ, "DURA_AGENT_TOKEN": TOKEN}
    proc = subprocess.Popen(
        _service_cmd("--config", str(config_file)),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        health = _wait_for_healthz(base_url, proc)
        assert health == {"status": "ok", "ready": True}

        # Verify CLI status subcommand against the running daemon
        status_result = subprocess.run(
            _service_cmd("status", "--config", str(config_file), "--json"),
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert status_result.returncode == 0, status_result.stderr
        status_payload = json.loads(status_result.stdout)
        assert status_payload["ok"] is True
        assert status_payload["healthz"]["status"] == "ok"
        assert status_payload["readyz"]["status"] == "ready"

        # /v1/models rejects unauthenticated requests
        try:
            urllib.request.urlopen(f"{base_url}/v1/models", timeout=5.0)
            raise AssertionError("/v1/models should require Bearer auth")
        except urllib.error.HTTPError as error:
            assert error.code == 401

        # /v1/models succeeds with Bearer auth and lists the configured TOML provider model
        req = urllib.request.Request(
            f"{base_url}/v1/models",
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            assert resp.status == 200
            models = json.loads(resp.read().decode("utf-8"))
            assert [m["name"] for m in models] == ["local/ollama/daemon-test-model"]

        # Send SIGTERM and verify clean exit code 0
        proc.send_signal(signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=15)
        assert proc.returncode == 0, f"Expected exit 0 on SIGTERM, got {proc.returncode}: {stderr}"
        assert TOKEN not in stdout
        assert TOKEN not in stderr
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


@spec(
    given="a TOML configuration containing a plaintext api_key secret",
    when="starting the Service daemon",
    then="startup fails immediately without leaking the secret or creating the data directory",
)
def test_daemon_cli_fails_fast_on_invalid_toml_config(tmp_path: Path):
    bad_config = tmp_path / "invalid.toml"
    bad_config.write_text(
        f"""
[storage]
data_dir = "{(tmp_path / "should-not-exist").as_posix()}"

[providers.openai]
type = "openai"
api_key = "sk-plaintext-must-be-rejected"
""",
        encoding="utf-8",
    )
    result = subprocess.run(
        _service_cmd("--config", str(bad_config)),
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode != 0
    assert "Plaintext secret field 'api_key'" in result.stderr
    assert "sk-plaintext-must-be-rejected" not in result.stderr
    assert not (tmp_path / "should-not-exist").exists()


@spec(
    given="a daemon configured with a static Web UI directory and Bearer auth",
    when="requesting SPA routes, static assets, and /v1 API endpoints",
    then=(
        "SPA routes fall back to index.html publicly, missing assets return 404, and /v1 API "
        "routes enforce Bearer auth and JSON errors"
    ),
)
def test_daemon_cli_serves_integrated_web_ui_with_spa_fallback_and_auth_boundary(tmp_path: Path):
    port = _free_port()
    web_dir = tmp_path / "web-dist"
    (web_dir / "assets").mkdir(parents=True)
    (web_dir / "index.html").write_text("<!doctype html><h1>DuraAgent SPA</h1>", encoding="utf-8")
    (web_dir / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("outside-web-root", encoding="utf-8")

    config_file = tmp_path / "duraagent.toml"
    init_res = subprocess.run(
        _service_cmd(
            "init",
            "--output",
            str(config_file),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--data-dir",
            (tmp_path / "store").as_posix(),
            "--web-dir",
            web_dir.as_posix(),
        ),
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert init_res.returncode == 0, init_res.stderr

    env = {**os.environ, "DURA_AGENT_TOKEN": TOKEN}
    proc = subprocess.Popen(
        _service_cmd("serve", "--config", str(config_file)),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        _wait_for_healthz(base_url, proc)

        # Root and static assets are public even when Bearer auth is enabled
        with urllib.request.urlopen(f"{base_url}/", timeout=5.0) as resp:
            assert resp.status == 200
            assert "DuraAgent SPA" in resp.read().decode("utf-8")

        with urllib.request.urlopen(f"{base_url}/assets/app.js", timeout=5.0) as resp:
            assert resp.status == 200
            assert "console.log('ok');" in resp.read().decode("utf-8")

        # Client-side SPA routes fall back to index.html
        with urllib.request.urlopen(f"{base_url}/sessions/abc-123", timeout=5.0) as resp:
            assert resp.status == 200
            assert "DuraAgent SPA" in resp.read().decode("utf-8")

        # Missing static assets return 404 rather than index.html
        try:
            urllib.request.urlopen(f"{base_url}/assets/missing.js", timeout=5.0)
            raise AssertionError("Missing static asset should return 404")
        except urllib.error.HTTPError as error:
            assert error.code == 404

        # API routes still enforce Bearer auth and never fall back to HTML
        try:
            urllib.request.urlopen(f"{base_url}/v1/models", timeout=5.0)
            raise AssertionError("/v1/models should require Bearer auth")
        except urllib.error.HTTPError as error:
            assert error.code == 401

        req = urllib.request.Request(
            f"{base_url}/v1/does-not-exist",
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
        try:
            urllib.request.urlopen(req, timeout=5.0)
            raise AssertionError("Unknown /v1/ route should return 404 JSON")
        except urllib.error.HTTPError as error:
            assert error.code == 404
            body = json.loads(error.read().decode("utf-8"))
            assert "error" in body

        proc.send_signal(signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=15)
        assert proc.returncode == 0, stderr
        assert f"web_ui={base_url}/" in stdout
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
