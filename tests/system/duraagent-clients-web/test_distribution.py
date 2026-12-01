"""Build and isolated-entry smoke check for the independently installed Web product."""

import os
import socket
import subprocess
import sys
import time
from email.parser import BytesParser
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

from tests._support.paths import ROOT

PACKAGE = ROOT / "packages" / "duraagent-clients-web"


def run(*arguments, cwd):
    result = subprocess.run(arguments, cwd=cwd, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_web_builds_and_serves_packaged_assets_without_other_workspace_packages(tmp_path):
    output = tmp_path / "dist"
    run(
        "uv",
        "build",
        str(PACKAGE),
        "--python",
        sys.executable,
        "--no-build-isolation",
        "--offline",
        "--out-dir",
        str(output),
        cwd=ROOT,
    )
    assert len(list(output.glob("*.tar.gz"))) == 1
    wheels = list(output.glob("*.whl"))
    assert len(wheels) == 1
    with ZipFile(wheels[0]) as wheel:
        names = wheel.namelist()
        payload = {name for name in names if ".dist-info/" not in name}
        assert payload == {
            "duraagent/clients/web/__init__.py",
            "duraagent/clients/web/__main__.py",
            "duraagent/clients/web/host.py",
            "duraagent/clients/web/py.typed",
            "duraagent/clients/web/static/index.html",
            "duraagent/clients/web/static/assets/app.js",
            "duraagent/clients/web/static/assets/style.css",
        }
        metadata_path = next(name for name in names if name.endswith("/METADATA"))
        metadata = BytesParser().parsebytes(wheel.read(metadata_path))
        assert metadata["Name"] == "duraagent-clients-web"
        assert metadata["Requires-Python"] == ">=3.12"
        assert metadata.get_all("Requires-Dist") == ["aiohttp>=3.11"]
        entry = next(name for name in names if name.endswith("/entry_points.txt"))
        assert "dura-agent-web = duraagent.clients.web:main" in wheel.read(entry).decode()

    constraints = tmp_path / "constraints.txt"
    constraints.write_text(
        run(
            "uv",
            "export",
            "--locked",
            "--package",
            "duraagent-clients-web",
            "--no-emit-workspace",
            "--no-hashes",
            "--no-header",
            "--no-annotate",
            cwd=ROOT,
        )
    )
    environment = tmp_path / "venv"
    run("uv", "venv", "--python", sys.executable, str(environment), cwd=tmp_path)
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run(
        "uv",
        "pip",
        "install",
        "--python",
        str(python),
        "--constraints",
        str(constraints),
        str(wheels[0]),
        cwd=tmp_path,
    )
    run(
        str(python),
        "-I",
        "-c",
        """
from importlib.metadata import distributions
from importlib.util import find_spec
import asyncio
from aiohttp import ClientSession
from aiohttp.test_utils import TestServer
import duraagent
import duraagent.clients
import duraagent.clients.web

assert duraagent.__file__ is None
assert duraagent.clients.__file__ is None
assert duraagent.clients.web.__file__ is not None
assert {item.metadata["Name"] for item in distributions()
        if item.metadata["Name"].startswith("duraagent-")} == {"duraagent-clients-web"}
assert find_spec("duraagent.harness") is None
assert find_spec("duraagent.services") is None
assert find_spec("duraagent.clients.cli") is None
assert find_spec("duraagent.clients.web.__main__") is not None
async def check():
    async with TestServer(duraagent.clients.web.create_app()) as host, ClientSession() as http:
        for path, content in [
            ("/", "/assets/app.js"), ("/assets/app.js", "Service token"),
            ("/assets/style.css", "@media"),
        ]:
            async with http.get(host.make_url(path)) as response:
                assert response.status == 200
                assert content in await response.text()
asyncio.run(check())
""",
        cwd=tmp_path,
    )
    run(str(python), "-I", "-m", "duraagent.clients.web", "--help", cwd=tmp_path)
    command = environment / (
        "Scripts/dura-agent-web.exe" if os.name == "nt" else "bin/dura-agent-web"
    )
    assert "--service-url" in run(str(command), "--help", cwd=tmp_path)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    process = subprocess.Popen(
        [str(command), "--port", str(port)],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10
        while True:
            assert process.poll() is None, process.communicate()
            try:
                with urlopen(f"http://127.0.0.1:{port}/", timeout=1) as response:
                    assert response.status == 200 and b"/assets/app.js" in response.read()
                break
            except URLError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
    finally:
        process.terminate()
        try:
            process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate(timeout=5)
