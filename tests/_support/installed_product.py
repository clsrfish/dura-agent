import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
from contextlib import asynccontextmanager
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pytest
from aiohttp import ClientConnectionError, ClientSession, ClientTimeout

from tests._support.browser import TOKEN
from tests._support.distribution import inspect, install, run
from tests._support.paths import ROOT


@pytest.fixture(scope="module")
def installed_product(wheels, tmp_path_factory):
    directory = tmp_path_factory.mktemp("installed-product")
    assert not directory.is_relative_to(ROOT)
    interpreters = {}
    evidence = {"wheels": {}, "installations": {}}
    wheel_files = {}
    for name, path in wheels.items():
        evidence["wheels"][name] = {
            "file": path.name,
            "sha256": sha256(path.read_bytes()).hexdigest(),
        }
        with ZipFile(path) as wheel:
            wheel_files[name] = {
                file: sha256(wheel.read(file)).hexdigest()
                for file in wheel.namelist()
                if file.endswith((".py", ".js", ".css", ".html"))
            }
    assert len(wheels) == len(list((ROOT / "packages").glob("*/pyproject.toml")))
    for role, packages in (
        (
            "host",
            (
                "duraagent-services",
                "duraagent-harness-extensions-builtin",
                "duraagent-harness-extensions-github-copilot",
            ),
        ),
        ("client", ("duraagent-clients-cli", "duraagent-clients-web")),
    ):
        venv = directory / role
        run("uv", "venv", "--python", sys.executable, str(venv), cwd=directory)
        python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        install(python, wheels, packages[0], *(str(wheels[item]) for item in packages[1:]))
        interpreters[role] = python
        expected = (
            {*packages, "duraagent-services-protocol", "duraagent-harness"}
            if role == "host"
            else {*packages, "duraagent-services-protocol"}
        )
        modules = {
            "host": (
                "duraagent.harness.runtime",
                "duraagent.harness.extensions.builtin",
                "duraagent.harness.extensions.builtin.skills",
                "duraagent.harness.extensions.builtin.telemetry",
                "duraagent.harness.extensions.github_copilot",
                "duraagent.services.bootstrap",
                "duraagent.services.protocol",
            ),
            "client": (
                "duraagent.clients.cli",
                "duraagent.clients.web.host",
                "duraagent.services.protocol",
            ),
        }[role]
        identity = inspect(
            python,
            f"""
import importlib
import json
import sys
from hashlib import sha256
from importlib.metadata import distributions
from pathlib import Path
installed = [d for d in distributions() if d.metadata["Name"].startswith("duraagent-")]
assert {{d.metadata["Name"] for d in installed}} == {expected!r}
files = {{}}
for distribution in installed:
    for file in distribution.files:
        if str(file).endswith((".py", ".js", ".css", ".html")):
            path = Path(distribution.locate_file(file)).resolve()
            assert path.is_relative_to(sys.prefix)
            files[str(file)] = sha256(path.read_bytes()).hexdigest()
modules = {{}}
for name in {modules!r}:
    path = Path(importlib.import_module(name).__file__).resolve()
    assert path.is_relative_to(sys.prefix)
    modules[name] = str(path)
print(json.dumps({{"prefix": sys.prefix, "modules": modules, "files": files}}))
""",
        )
        evidence["installations"][role] = json.loads(identity)
        assert evidence["installations"][role]["files"] == {
            file: digest for name in expected for file, digest in wheel_files[name].items()
        }
    shutil.copy2(Path(__file__).with_name("installed_host.py"), directory / "host.py")
    evidence["helper_sha256"] = sha256((directory / "host.py").read_bytes()).hexdigest()
    (directory / "installed-identities.json").write_text(json.dumps(evidence, indent=2))
    if destination := os.environ.get("DURA_WEB_TEST_ARTIFACTS"):
        root = Path(destination)
        root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(directory / "installed-identities.json", root)
    return directory, interpreters


def command(python, name):
    return str(python.parent / (name + ".exe" if os.name == "nt" else name))


def process_environment(directory, *, token=None):
    environment = {
        key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR") if key in os.environ
    }
    environment.update(
        HOME=str(directory),
        USERPROFILE=str(directory),
        GITHUB_COPILOT_TOKEN_DIR=str(directory / "unused-credentials"),
        PYTHONUNBUFFERED="1",
        PYTHONNOUSERSITE="1",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
    )
    if token is not None:
        environment["DURA_AGENT_TOKEN"] = token
    return environment


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


class Process:
    def __init__(self, arguments, directory, environment, name):
        self.path = directory / f"{name}.log"
        self.output = self.path.open("w")
        try:
            self.process = subprocess.Popen(
                arguments,
                cwd=directory,
                env=environment,
                stdout=self.output,
                stderr=subprocess.STDOUT,
            )
        except BaseException:
            self.output.close()
            raise

    def diagnostic(self):
        return self.path.read_text().replace(TOKEN, "<redacted>")

    def check(self):
        assert self.process.poll() is None, self.diagnostic()

    async def stop(self):
        if self.process.poll() is not None:
            assert self.process.returncode == 0, self.diagnostic()
            return
        self.process.terminate()
        try:
            code = await asyncio.to_thread(self.process.wait, 35)
        except subprocess.TimeoutExpired:
            self.process.kill()
            await asyncio.to_thread(self.process.wait, 5)
            pytest.fail(f"Process did not shut down gracefully:\n{self.diagnostic()}")
        assert code == 0, self.diagnostic()


@asynccontextmanager
async def processes(directory):
    started = []

    def start(arguments, environment, name):
        process = Process(arguments, directory, environment, name)
        started.append(process)
        return process

    try:
        yield start
    except BaseException as error:
        for process in started:
            error.add_note(f"{process.path.name}:\n{process.diagnostic()}")
        raise
    finally:
        try:
            results = await asyncio.gather(*(p.stop() for p in started), return_exceptions=True)
            failures = [result for result in results if isinstance(result, BaseException)]
            if failures:
                raise BaseExceptionGroup("Subprocess cleanup failed", failures)
        finally:
            for process in started:
                process.output.close()
                if destination := os.environ.get("DURA_WEB_TEST_ARTIFACTS"):
                    root = Path(destination)
                    root.mkdir(parents=True, exist_ok=True)
                    (root / process.path.name).write_text(process.diagnostic())


async def ready(process, url, *, token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with (
        ClientSession(timeout=ClientTimeout(total=1), headers=headers) as http,
        asyncio.timeout(30),
    ):
        while True:
            process.check()
            try:
                async with http.get(url) as response:
                    assert response.status == 200, await response.text()
                    return await response.text()
            except (ClientConnectionError, TimeoutError):
                await asyncio.sleep(0.05)


async def invoke(arguments, directory, environment, *, expected=0):
    result = await asyncio.to_thread(
        subprocess.run,
        arguments,
        cwd=directory,
        env=environment,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == expected, (result.stdout + result.stderr).replace(
        TOKEN, "<redacted>"
    )
    return result
