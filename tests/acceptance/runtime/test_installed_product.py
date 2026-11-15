"""Delivered wheels used by separate processes, a real browser and an independent CLI."""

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
from time import monotonic
from urllib.parse import quote
from zipfile import ZipFile

import pytest
from aiohttp import ClientConnectionError, ClientSession, ClientTimeout
from playwright.async_api import expect
from test_distribution import ROOT, inspect, install, run
from test_distribution import wheels as wheels
from test_skills import INVALID_FRONTMATTER_CASES, invalid_frontmatter
from test_telemetry import attributes, logs, spans
from test_telemetry import collector as collector
from test_web_browser import TOKEN, choose_runtime, screenshot
from test_web_browser import browser_page as browser_page

pytestmark = pytest.mark.acceptance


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
    assert len(wheels) == 7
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


@pytest.mark.requirement("ARC-002", "ARC-003", "ARC-004", "WEB-001", "WEB-009")
@pytest.mark.architecture("Service", "Client")
@pytest.mark.diagram("architecture/packages.component:dependencies")
async def test_installed_stock_entries_validate_configuration_without_model_credentials(
    installed_product, tmp_path
):
    """Given installed commands, when starting or misconfiguring them, then fail explicitly."""
    _, interpreters = installed_product
    host = command(interpreters["host"], "dura-agent-service")
    cli = command(interpreters["client"], "dura-agent")
    web = command(interpreters["client"], "dura-agent-web")
    provider = command(interpreters["host"], "dura-agent-github-copilot")
    env = process_environment(tmp_path)
    for entry in (host, cli, web, provider):
        assert "usage:" in (await invoke([entry, "--help"], tmp_path, env)).stdout
    cases = (
        ([host, "serve"], env, "at least 32 characters"),
        (
            [host, "--runtime", "invalid", "serve"],
            {**env, "DURA_AGENT_TOKEN": TOKEN},
            "NAME=STORE_DIRECTORY",
        ),
        (
            [host, "--extension", "invalid", "serve"],
            {**env, "DURA_AGENT_TOKEN": TOKEN},
            "MODULE:REGISTER",
        ),
        ([cli, "sessions"], env, "token"),
        ([web, "--service-url", "http://127.0.0.1/path"], env, "origin"),
    )
    for arguments, environment, message in cases:
        result = await invoke(arguments, tmp_path, environment, expected=1)
        assert message.lower() in result.stderr.lower()
        assert result.stdout == ""
    port = free_port()
    async with processes(tmp_path) as start:
        service = start(
            [
                host,
                "--runtime",
                f"main={tmp_path / 'stock-store'}",
                "--port",
                str(port),
                "serve",
            ],
            {**env, "DURA_AGENT_TOKEN": TOKEN},
            "installed-stock-service",
        )
        url = f"http://127.0.0.1:{port}"
        assert json.loads(await ready(service, url + "/v1/runtimes", token=TOKEN)) == {
            "runtimes": ["main"]
        }
        result = await invoke(
            [cli, "--url", url, "sessions"],
            tmp_path,
            {**env, "DURA_AGENT_TOKEN": TOKEN},
        )
        assert json.loads(result.stdout) == []
        result = await invoke(
            [cli, "--url", url, "models"],
            tmp_path,
            {**env, "DURA_AGENT_TOKEN": TOKEN},
        )
        assert json.loads(result.stdout) == []
        result = await invoke([web, "--port", str(port)], tmp_path, env, expected=1)
        assert "address already in use" in result.stderr.lower()
        service.check()


@pytest.mark.requirement(
    "ARC-002", "ARC-003", "ARC-004", "EXT-001", "EXT-003", "MOD-003", "PRO-002"
)
@pytest.mark.architecture("Service", "Concrete extension", "Client")
@pytest.mark.diagram("architecture/packages.component:dependencies")
async def test_installed_copilot_registration_and_saved_configuration_restore_without_credentials(
    installed_product,
    tmp_path,
):
    """Given installed providers, when hosts restart offline, then old bindings survive."""
    _, interpreters = installed_product
    host = command(interpreters["host"], "dura-agent-service")
    cli = command(interpreters["client"], "dura-agent")
    env = process_environment(tmp_path, token=TOKEN)
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    configuration = tmp_path / "config.json"
    configuration.write_text(
        json.dumps(
            {
                "extensions": {
                    "github-copilot": {
                        "instances": [
                            {"provider_id": "work", "timeout": 15.0},
                            {"provider_id": "personal", "timeout": 25.0},
                        ]
                    }
                }
            }
        )
    )
    arguments = [
        host,
        "--runtime",
        f"main={tmp_path / 'provider-store'}",
        "--port",
        str(port),
        "--config",
        str(configuration),
        "--extension",
        "duraagent.harness.extensions.github_copilot:register",
        "serve",
    ]

    async def client(*args):
        result = await invoke([cli, "--url", url, *args], tmp_path, env)
        return json.loads(result.stdout)

    async with processes(tmp_path) as start:
        service = start(arguments, env, "installed-provider-1")
        await ready(service, url + "/v1/runtimes", token=TOKEN)
        original = await client(
            "create",
            "saved",
            "--model",
            "work/vendor/offline",
            "--extension-config",
            json.dumps(
                {
                    "github-copilot": {
                        "instances": [
                            {"provider_id": "work", "timeout": 60.0},
                        ]
                    }
                }
            ),
        )
        assert original["config"]["extension_config"]["github-copilot"] == {
            "instances": [
                {"provider_id": "work", "timeout": 60.0},
            ]
        }
        before = await client("history", "saved")
        binding = before[0]["event"]["record"]["fields"]["binding"]["fields"]
        assert binding["providers"]["tuple"][0]["fields"] == {
            "provider_id": "work",
            "provider_type": "github-copilot",
            "extension_id": "github-copilot",
        }
        await service.stop()
        configuration.write_text(
            json.dumps(
                {
                    "extensions": {
                        "github-copilot": {
                            "instances": [
                                {"provider_id": "today", "timeout": 5.0},
                            ]
                        }
                    }
                }
            )
        )
        service = start(arguments, env, "installed-provider-2")
        await ready(service, url + "/v1/runtimes", token=TOKEN)
        assert (await client("resume", "saved", "--input-id", "offline-resume"))["created"]
        restored = await client("status", "saved")
        assert restored["config"] == original["config"]
        fresh = await client("create", "new", "--model", "today/vendor/offline")
        assert fresh["config"]["extension_config"]["github-copilot"] == {
            "instances": [
                {"provider_id": "today", "timeout": 5.0},
            ]
        }
        assert not (tmp_path / "unused-credentials").exists()
        service.check()


@pytest.mark.requirement("ARC-004", "TEL-001", "TEL-002", "MOD-004")
async def test_installed_stock_telemetry_registration_exports_and_restores_scoped_settings(
    installed_product,
    tmp_path,
    collector,
):
    """Given installed registrations, when execution restarts, then export with saved settings."""
    requests, _ = collector
    directory, interpreters = installed_product
    host = command(interpreters["host"], "dura-agent-service")
    cli = command(interpreters["client"], "dura-agent")
    env = process_environment(tmp_path, token=TOKEN)
    env["PYTHONPATH"] = str(directory)
    env["OTEL_EXPORTER_OTLP_ENDPOINT"] = os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"]
    env["OTEL_EXPORTER_OTLP_HEADERS"] = os.environ["OTEL_EXPORTER_OTLP_HEADERS"]
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    configuration = tmp_path / "telemetry.json"
    configuration.write_text(
        json.dumps(
            {
                "extensions": {
                    "builtin.telemetry": {
                        "enabled": True,
                        "exporter": "otlp_http",
                        "service_name": "global",
                    }
                }
            }
        )
    )
    arguments = [
        host,
        "--runtime",
        f"main={tmp_path / 'telemetry-store'}",
        "--port",
        str(port),
        "--config",
        str(configuration),
        "--extension",
        "host:register_telemetry_provider",
        "--extension",
        "duraagent.harness.extensions.builtin.telemetry:register",
        "serve",
    ]

    async def client(*args):
        result = await invoke([cli, "--url", url, *args], tmp_path, env)
        assert result.stderr == ""
        return json.loads(result.stdout)

    def model_spans(identity):
        return [
            span
            for span in spans(requests)
            if span.name.startswith("chat ")
            and attributes(span)["duraagent.session.id"].string_value == identity
        ]

    async def wait_spans(identity, count):
        async with asyncio.timeout(10):
            while len(model_spans(identity)) < count:
                await asyncio.sleep(0.01)

    async with processes(tmp_path) as start:
        service = start(arguments, env, "installed-telemetry-1")
        await ready(service, url + "/v1/runtimes", token=TOKEN)
        original = await client(
            "create",
            "scoped",
            "--model",
            "installed-test/test/delivery",
            "--extension-config",
            '{"builtin.telemetry":{"service_name":"session","capture_content":"SPAN_ONLY"}}',
        )
        await client("create", "inherited", "--model", "installed-test/test/delivery")
        await client(
            "create",
            "disabled",
            "--model",
            "installed-test/test/delivery",
            "--extension-config",
            '{"builtin.telemetry":{"enabled":false}}',
        )
        for identity in ("scoped", "inherited", "disabled"):
            await client("send", identity, "installed-private-prompt", "--input-id", identity)
        await wait_spans("scoped", 1)
        await wait_spans("inherited", 1)
        async with asyncio.timeout(10):
            while not any(
                item["event"]["record"]["type"] == "ModelResultEvent"
                for item in await client("history", "disabled")
            ):
                await asyncio.sleep(0.01)
        assert model_spans("disabled") == []
        scoped = attributes(model_spans("scoped")[0])
        inherited = attributes(model_spans("inherited")[0])
        assert "gen_ai.input.messages" in scoped and "gen_ai.input.messages" not in inherited
        assert scoped["gen_ai.usage.input_tokens"].int_value == 0
        assert scoped["gen_ai.response.model"].string_value == "actual-model"
        before = await client("history", "scoped")
        assert "test-only-otlp-secret" not in json.dumps(before)
        await service.stop()
        configuration.write_text(
            json.dumps(
                {
                    "extensions": {
                        "builtin.telemetry": {
                            "enabled": False,
                            "service_name": "new",
                        }
                    }
                }
            )
        )
        service = start(arguments, env, "installed-telemetry-2")
        await ready(service, url + "/v1/runtimes", token=TOKEN)
        assert (await client("status", "scoped"))["config"] == original["config"]
        await client("send", "scoped", "again", "--input-id", "again")
        await wait_spans("scoped", 2)
        services = {
            attribute.value.string_value
            for path, _, _, message in requests
            if path == "/v1/traces"
            for resource in message.resource_spans
            if any(
                attributes(span)["duraagent.session.id"].string_value == "scoped"
                for scope in resource.scope_spans
                for span in scope.spans
            )
            for attribute in resource.resource.attributes
            if attribute.key == "service.name"
        }
        assert services == {"session"}
        assert not (tmp_path / "unused-credentials").exists()
        service.check()


@pytest.mark.requirement("ARC-004", "SKL-001", "SKL-002", "SKL-003", "PRO-002")
@pytest.mark.builtin("Agent Skills", "Skill source binding")
@pytest.mark.diagram("extensions/builtin/skills.sequence:discovery")
async def test_installed_stock_skills_registration_calls_tools_and_restores_accepted_sources(
    installed_product, tmp_path
):
    """Given installed Skills, when stock hosts restart, then retain bound tool results."""
    directory, interpreters = installed_product
    host = command(interpreters["host"], "dura-agent-service")
    cli = command(interpreters["client"], "dura-agent")
    env = process_environment(tmp_path, token=TOKEN)
    env["PYTHONPATH"] = str(directory)
    for name in ("alpha", "beta"):
        skill = tmp_path / name / name
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            f'---\nname: {name}\ndescription: "Installed {name} sample. \\U0001F989"\n'
            'license: "\\u8bb8\\u53ef"\ncompatibility: "local \\U0001F989"\n'
            'allowed-tools: "read_skill_resource \\U0001F989"\n'
            'metadata: {"\\U0001F989": "\\u5206\\u6790"}\n---\n'
            f"installed-body-{name}\n"
        )
        (skill / "note.txt").write_text(f"installed-resource-{name}\n")
    configuration = tmp_path / "skills.json"
    configuration.write_text(
        json.dumps({"extensions": {"builtin.skills": {"roots": ["alpha"], "selected": ["alpha"]}}})
    )
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    arguments = [
        host,
        "--runtime",
        f"main={tmp_path / 'skills-store'}",
        "--port",
        str(port),
        "--config",
        str(configuration),
        "--extension",
        "host:register_skills_provider",
        "--extension",
        "duraagent.harness.extensions.builtin.skills:register",
        "serve",
    ]

    async def client(*args):
        result = await invoke([cli, "--url", url, *args], tmp_path, env)
        assert result.stderr == ""
        return json.loads(result.stdout)

    async def completed(identity):
        async with asyncio.timeout(15):
            while True:
                history = await client("history", identity)
                if any(
                    item["event"]["record"]["type"] == "ModelResultEvent"
                    and item["event"]["record"]["fields"]["content"]
                    == "Installed skills completed."
                    for item in history
                ):
                    return history
                await asyncio.sleep(0.02)

    async with processes(tmp_path) as start:
        service = start(arguments, env, "installed-skills-1")
        await ready(service, url + "/v1/runtimes", token=TOKEN)
        await client("create", "inherited", "--model", "installed-test/test/delivery")
        await client(
            "create",
            "scoped",
            "--model",
            "installed-test/test/delivery",
            "--extension-config",
            json.dumps(
                {"builtin.skills": {"roots": [str(tmp_path / "beta")], "selected": ["beta"]}}
            ),
        )
        for identity in ("inherited", "scoped"):
            await client("send", identity, "Use the installed skill", "--input-id", identity)
        before = {identity: await completed(identity) for identity in ("inherited", "scoped")}
        for identity, name in (("inherited", "alpha"), ("scoped", "beta")):
            results = [
                item["event"]["record"]["fields"]["result"]["object"]
                for item in before[identity]
                if item["event"]["record"]["type"] == "ToolResultEvent"
            ]
            assert len(results) == 2
            assert results[0]["instructions"] == f"installed-body-{name}\n"
            assert results[0]["description"] == f"Installed {name} sample. \U0001f989"
            assert results[0]["metadata"]["object"] == {"\U0001f989": "\u5206\u6790"}
            assert results[0]["license"] == "\u8bb8\u53ef"
            assert results[0]["compatibility"] == "local \U0001f989"
            assert results[0]["allowed-tools"] == "read_skill_resource \U0001f989"
            assert results[1]["text"] == f"installed-resource-{name}\n"
        await service.stop()
        configuration.write_text(
            json.dumps(
                {"extensions": {"builtin.skills": {"roots": ["beta"], "selected": ["beta"]}}}
            )
        )
        service = start(arguments, env, "installed-skills-2")
        await ready(service, url + "/v1/runtimes", token=TOKEN)
        for identity in ("inherited", "scoped"):
            assert await client("history", identity) == before[identity]
        (tmp_path / "alpha" / "alpha" / "note.txt").write_text("changed")
        async with ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as http:
            async with http.post(
                url + "/v1/runtimes/main/sessions/inherited/messages",
                json={"content": "not admitted", "input_id": "not-admitted"},
            ) as result:
                assert result.status == 409
                assert (await result.json())["error"]["code"] == "binding_mismatch"
            async with http.post(
                url + "/v1/runtimes/main/sessions",
                json={
                    "session_id": "bad",
                    "model": "installed-test/test/delivery",
                    "extension_config": {"builtin.skills": {"selected": ["missing"]}},
                },
            ) as result:
                assert result.status == 400
                assert (await result.json())["error"]["code"] == "invalid_request"
            for case in INVALID_FRONTMATTER_CASES:
                root = tmp_path / case
                skill = root / "sample"
                skill.mkdir(parents=True)
                (skill / "SKILL.md").write_text(invalid_frontmatter(case), encoding="utf-8")
                async with http.post(
                    url + "/v1/runtimes/main/sessions",
                    json={
                        "session_id": case,
                        "model": "installed-test/test/delivery",
                        "extension_config": {
                            "builtin.skills": {"roots": [str(root)], "selected": ["sample"]}
                        },
                    },
                ) as result:
                    assert result.status == 400, case
                    error = json.loads((await result.read()).decode("utf-8"))["error"]
                    assert error["code"] == "invalid_request"
                    assert error["message"].encode("utf-8")
                async with http.get(url + f"/v1/runtimes/main/sessions/{case}/history") as result:
                    assert result.status == 404
                if case.startswith("length-"):
                    document = (skill / "SKILL.md").read_text()
                    (skill / "SKILL.md").write_text(document.replace("x" * 1024, "x" * 1023))
                    async with http.post(
                        url + "/v1/runtimes/main/sessions",
                        json={
                            "session_id": f"valid-{case}",
                            "model": "installed-test/test/delivery",
                            "extension_config": {
                                "builtin.skills": {"roots": [str(root)], "selected": ["sample"]}
                            },
                        },
                    ) as result:
                        assert result.status == 201, case
            document = tmp_path / "beta" / "beta" / "SKILL.md"
            document.write_text(document.read_text().replace("\\u5206\\u6790", "\\uD800"))
            async with http.post(
                url + "/v1/runtimes/main/sessions/scoped/messages",
                json={"content": "invalid decoded metadata", "input_id": "invalid-unicode"},
            ) as result:
                assert result.status == 409
                assert (await result.json())["error"]["code"] == "binding_mismatch"
        assert await client("history", "inherited") == before["inherited"]
        assert await client("history", "scoped") == before["scoped"]
        assert not (tmp_path / "unused-credentials").exists()
        service.check()


@pytest.mark.requirement(
    "ARC-004",
    "EXT-003",
    "MOD-003",
    "MOD-004",
    "PRO-002",
    "RUN-003",
    "SKL-001",
    "SKL-002",
    "SKL-003",
    "TEL-001",
    "TEL-002",
    "WEB-004",
    "WEB-009",
)
@pytest.mark.builtin("Agent Skills", "Skill source binding", "GenAI telemetry")
@pytest.mark.diagram(
    "extensions/builtin/skills.sequence:discovery",
    "extensions/builtin/telemetry.sequence:invocation",
    "clients/web/browse.sequence:installed-recovery",
)
async def test_installed_combination_preserves_scoped_effects_approval_and_telemetry_on_restart(
    installed_product, tmp_path, browser_page, collector
):
    """Given stock composition, when defaults and hosts change, then saved work finishes once."""
    directory, interpreters = installed_product
    requests, behavior = collector
    page = browser_page
    invocations = tmp_path / "combined-invocations.jsonl"
    env = process_environment(tmp_path, token=TOKEN)
    host_env = {
        **env,
        "PYTHONPATH": str(directory),
        "OTEL_EXPORTER_OTLP_ENDPOINT": os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"],
        "OTEL_EXPORTER_OTLP_HEADERS": os.environ["OTEL_EXPORTER_OTLP_HEADERS"],
    }
    assert host_env["OTEL_EXPORTER_OTLP_ENDPOINT"].startswith("http://127.0.0.1:")
    service_port, web_port = free_port(), free_port()
    url, address = f"http://127.0.0.1:{service_port}", f"http://127.0.0.1:{web_port}"
    prefix = "/v1/runtimes/main/sessions"
    names = {"inherited": "\u5206\u6790", "scoped": "\u5ba1\u9605", "fresh": "\u65b0\u6280\u80fd"}
    providers = {"inherited": "work/\u7814\u7a76", "scoped": "personal %", "fresh": "today"}
    selectors = {
        key: f"{quote(value, safe='')}/test%20vendor/skill%2Fmodel"
        for key, value in providers.items()
    }
    assert selectors["inherited"] == "work%2F%E7%A0%94%E7%A9%B6/test%20vendor/skill%2Fmodel"
    assert selectors["scoped"] == "personal%20%25/test%20vendor/skill%2Fmodel"
    resources = {}
    for identity, name in names.items():
        skill = tmp_path / identity / name
        (skill / "scripts").mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Combined {name} sample. \U0001f989\n"
            "allowed-tools: load_skill read_skill_resource python\n"
            f"metadata: {{'\U0001f989': '{name}'}}\n---\n"
            f"COMBINED_INSTRUCTIONS_{name}: use scripts/\u53c2\u8003.py.\n",
            encoding="utf-8",
        )
        resources[identity] = (
            "from pathlib import Path\n"
            f"Path({str(tmp_path / f'{identity}-script-executed')!r}).touch()\n"
            f"# COMBINED_RESOURCE_{name}\n"
        )
        (skill / "scripts" / "\u53c2\u8003.py").write_text(resources[identity], encoding="utf-8")
    source_hashes = {
        str(path.relative_to(tmp_path)): sha256(path.read_bytes()).hexdigest()
        for identity in names
        for path in (tmp_path / identity).rglob("*")
        if path.is_file()
    }
    configuration = tmp_path / "combined.json"

    def write_defaults(*, fresh=False):
        identity = "fresh" if fresh else "inherited"
        instances = [{"provider_id": providers[identity], "skill": names[identity]}]
        if not fresh:
            instances.insert(0, {"provider_id": providers["scoped"], "skill": names["inherited"]})
        configuration.write_text(
            json.dumps(
                {
                    "session": {"max_operations_per_run": 64},
                    "extensions": {
                        "combined-provider": {
                            "instances": instances,
                            "invocations": str(invocations),
                        },
                        "builtin": {
                            "require_approval": []
                            if fresh
                            else ["load_skill", "read_skill_resource"]
                        },
                        "builtin.skills": {
                            "roots": [str(tmp_path / identity)],
                            "selected": [names[identity]],
                        },
                        "builtin.telemetry": {
                            "enabled": True,
                            "exporter": "otlp_http",
                            "service_name": "combined-new" if fresh else "combined-global",
                            "export_timeout": 10.0,
                        },
                    },
                }
            ),
            encoding="utf-8",
        )

    write_defaults()
    host_arguments = [
        command(interpreters["host"], "dura-agent-service"),
        "--runtime",
        f"main={tmp_path / 'combined-store'}",
        "--port",
        str(service_port),
        "--config",
        str(configuration),
        "--extension",
        "host:register_combined_provider",
        "--extension",
        "duraagent.harness.extensions.builtin:register",
        "--extension",
        "duraagent.harness.extensions.builtin.skills:register",
        "--extension",
        "duraagent.harness.extensions.builtin.telemetry:register",
        "serve",
    ]
    web_arguments = [
        command(interpreters["client"], "dura-agent-web"),
        "--service-url",
        url,
        "--port",
        str(web_port),
    ]

    async def cli(*arguments):
        result = await invoke(
            [command(interpreters["client"], "dura-agent"), "--url", url, *arguments],
            tmp_path,
            env,
        )
        assert result.stderr == ""
        return json.loads(result.stdout)

    def journal(identity=None):
        entries = (
            [json.loads(line) for line in invocations.read_text().splitlines()]
            if invocations.exists()
            else []
        )
        return [entry for entry in entries if identity is None or entry["session_id"] == identity]

    def records(history, kind):
        return [
            item["event"]["record"]["fields"]
            for item in history
            if item["event"]["record"]["type"] == kind
        ]

    async with (
        processes(tmp_path) as start,
        ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as http,
    ):

        async def api(method, path, *, body=None, status=200):
            async with http.request(method, url + path, json=body) as response:
                value = await response.json()
                assert response.status == status, value
                return value

        async def waiting(identity, tool):
            async with asyncio.timeout(15):
                while True:
                    state = await api("GET", f"{prefix}/{identity}")
                    guarded = [
                        call
                        for call in state["calls"]
                        if call["request"]["record"]["fields"].get("name") == tool
                    ]
                    inquiry = [
                        call
                        for call in state["calls"]
                        if call["request"]["record"]["fields"].get("name") == "inquire"
                        and call["start"] is not None
                        and call["result"] is None
                    ]
                    if guarded and inquiry and not state["pending_inputs"]:
                        assert len(guarded) == len(inquiry) == 1
                        assert guarded[0]["start"] is None and guarded[0]["result"] is None
                        origin = inquiry[0]["request"]["record"]["fields"]["origin"]["fields"]
                        assert origin["call_id"] == guarded[0]["call_id"]
                        return state, inquiry[0]["call_id"]
                    await asyncio.sleep(0.02)

        async def completed(identity, skill_identity=None):
            name = names[identity if skill_identity is None else skill_identity]
            async with asyncio.timeout(15):
                while True:
                    state = await api("GET", f"{prefix}/{identity}")
                    history = await api("GET", f"{prefix}/{identity}/history")
                    if (
                        not state["calls"]
                        and not state["pending_inputs"]
                        and any(
                            record["content"] == f"Combined {name} completed."
                            for record in records(history, "ModelResultEvent")
                        )
                    ):
                        return history
                    await asyncio.sleep(0.02)

        async def agrees_with_clients(identity):
            history = await cli("history", identity)
            assert history == await api("GET", f"{prefix}/{identity}/history")
            await expect(page.locator("#selected")).to_have_text(identity)
            await expect(page.locator("#history li")).to_have_count(len(history))
            shown = [
                json.loads(text) for text in await page.locator("#history pre").all_text_contents()
            ]
            assert shown == history
            assert [item["index"] for item in history] == list(range(len(history)))
            return history

        async def answer_web(call_id):
            row = page.locator(".inquiry").filter(has_text=call_id)
            await expect(row.get_by_label("Answer", exact=True)).to_be_enabled()
            await row.get_by_role("button", name="Use boolean true", exact=True).click()
            async with page.expect_response(
                lambda response: (
                    response.request.method == "POST"
                    and "/api/answer?" in response.url
                    and f"call={call_id}" in response.url
                )
            ) as sent:
                await row.get_by_role("button", name="Submit answer", exact=True).click()
            response = await sent.value
            assert response.status == 200
            receipt = await response.json()
            assert receipt["created"]
            return receipt

        async def exported(identity, history):
            deadline = monotonic() + 10
            while True:
                actual = [
                    entry
                    for entry in logs(requests)
                    if attributes(entry)["duraagent.session.id"].string_value == identity
                    and entry.event_name == "duraagent.event.committed"
                ]
                if len(actual) >= len(history):
                    return
                if monotonic() >= deadline:
                    received = {
                        attributes(entry)["duraagent.event.index"].int_value for entry in actual
                    }
                    missing = [
                        (item["index"], item["event"]["record"]["type"])
                        for item in history
                        if item["index"] not in received
                    ]
                    pytest.fail(f"Missing OTLP committed logs for {identity}: {missing}")
                await asyncio.sleep(0.01)

        service = start(host_arguments, host_env, "installed-combined-service-1")
        await ready(service, url + "/v1/runtimes", token=TOKEN)
        web = start(web_arguments, process_environment(tmp_path), "installed-combined-web-1")
        await ready(web, address)
        catalog = await cli("models")
        assert {item["name"] for item in catalog} == {selectors["inherited"], selectors["scoped"]}
        assert {item["provider_type"] for item in catalog} == {"installed-combination"}
        assert all(
            item["name"]
            == selectors[
                next(key for key, value in providers.items() if value == item["provider_id"])
            ]
            for item in catalog
        )
        original = {
            "inherited": await cli("create", "inherited", "--model", selectors["inherited"])
        }
        await choose_runtime(page, address)
        await page.get_by_label("New Session ID", exact=True).fill("scoped")
        await page.get_by_label("Model", exact=True).select_option(label=selectors["scoped"])
        await page.get_by_label("Configuration overrides (JSON)", exact=True).fill(
            json.dumps(
                {
                    "extension_config": {
                        "combined-provider": {
                            "instances": [
                                {"provider_id": providers["scoped"], "skill": names["scoped"]}
                            ]
                        },
                        "builtin.skills": {
                            "roots": [str(tmp_path / "scoped")],
                            "selected": [names["scoped"]],
                        },
                        "builtin.telemetry": {
                            "service_name": "combined-session",
                            "capture_content": "SPAN_AND_EVENT",
                        },
                    },
                }
            )
        )
        await page.get_by_role("button", name="Create Session", exact=True).click()
        await expect(page.locator("#create-status")).to_have_text("Session created.")
        original["scoped"] = await cli("status", "scoped")
        for identity in original:
            config = original[identity]["config"]
            assert config["model"]["name"] == selectors[identity]
            assert config["extension_config"]["builtin"]["require_approval"] == [
                "load_skill",
                "read_skill_resource",
            ]
            assert config["extension_config"]["builtin.skills"] == {
                "roots": [str(tmp_path / identity)],
                "selected": [names[identity]],
            }
            assert config["extension_config"]["combined-provider"]["invocations"] == str(
                invocations
            )
        assert (
            original["inherited"]["config"]["extension_config"]["builtin.telemetry"][
                "capture_content"
            ]
            == "NO_CONTENT"
        )
        receipts = {}
        receipts["input-inherited"] = await cli(
            "send", "inherited", "PRIVATE_PROMPT_inherited", "--input-id", "input-inherited"
        )
        await page.get_by_label("User message", exact=True).fill("PRIVATE_PROMPT_scoped")
        async with page.expect_response(
            lambda response: (
                response.request.method == "POST"
                and "/api/send?" in response.url
                and "session=scoped" in response.url
            )
        ) as sent:
            await page.get_by_role("button", name="Send message", exact=True).click()
        receipts["input-scoped"] = await (await sent.value).json()
        initial_inquiries = {}
        for identity in original:
            _, initial_inquiries[identity] = await waiting(identity, "load_skill")
            assert [entry["kind"] for entry in journal(identity)] == ["model"]
        await agrees_with_clients("scoped")
        receipts["load-scoped"] = await answer_web(initial_inquiries["scoped"])
        receipts["load-inherited"] = await cli(
            "receipt", "inherited", initial_inquiries["inherited"], '{"answer":true}'
        )
        pending, inquiries, before = {}, {}, {}
        for identity in original:
            pending[identity], inquiries[identity] = await waiting(identity, "read_skill_resource")
            before[identity] = await cli("history", identity)
            assert [(entry["kind"], entry.get("tool")) for entry in journal(identity)] == [
                ("model", None),
                ("tool", "load_skill"),
                ("model", None),
            ]
        assert await agrees_with_clients("scoped") == before["scoped"]
        await screenshot(page, "installed-combined-pending.png")
        recorded_before = invocations.read_bytes()
        old_pid = service.process.pid
        await service.stop()
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "reconnecting")
        await web.stop()
        write_defaults(fresh=True)
        assert all(
            sha256((tmp_path / path).read_bytes()).hexdigest() == digest
            for path, digest in source_hashes.items()
        )
        service = start(host_arguments, host_env, "installed-combined-service-2")
        assert service.process.pid != old_pid
        await ready(service, url + "/v1/runtimes", token=TOKEN)
        for identity in original:
            restored, inquiry = await waiting(identity, "read_skill_resource")
            assert inquiry == inquiries[identity]
            assert restored["config"] == original[identity]["config"]
            assert restored["calls"] == pending[identity]["calls"]
            assert await cli("history", identity) == before[identity]
            repeated = await cli(
                "send",
                identity,
                f"PRIVATE_PROMPT_{identity}",
                "--input-id",
                receipts[f"input-{identity}"]["event_id"],
            )
            assert repeated == {**receipts[f"input-{identity}"], "created": False}
            repeated = await cli(
                "receipt", identity, initial_inquiries[identity], '{"answer":true}'
            )
            assert repeated == {**receipts[f"load-{identity}"], "created": False}
            assert await cli("history", identity) == before[identity]
        assert invocations.read_bytes() == recorded_before
        web = start(web_arguments, process_environment(tmp_path), "installed-combined-web-2")
        await ready(web, address)
        await page.reload()
        await expect(page.get_by_role("status")).to_contain_text("Disconnected")
        await expect(page.get_by_label("Service token", exact=True)).to_have_value("")
        await expect(page.locator("#history")).to_be_empty()
        assert await page.evaluate("localStorage.length + sessionStorage.length") == 0
        assert await page.context.cookies() == []
        await choose_runtime(page, address)
        await expect(page.locator("#selected")).to_have_text("No Session selected")
        await page.get_by_label("Saved Session", exact=True).select_option(label="scoped")
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        assert await agrees_with_clients("scoped") == before["scoped"]
        await page.get_by_role("button", name="Stop observation", exact=True).click()
        receipts["resource-scoped"] = await cli(
            "receipt", "scoped", inquiries["scoped"], '{"answer":true}'
        )
        histories = {"scoped": await completed("scoped")}
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "stopped")
        await expect(page.locator("#history li")).to_have_count(len(before["scoped"]))
        await page.get_by_role("button", name="Reconnect observation", exact=True).click()
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        assert await agrees_with_clients("scoped") == histories["scoped"]
        await page.get_by_label("Saved Session", exact=True).select_option(label="inherited")
        receipts["resource-inherited"] = await answer_web(inquiries["inherited"])
        histories["inherited"] = await completed("inherited")
        assert await agrees_with_clients("inherited") == histories["inherited"]
        await screenshot(page, "installed-combined-recovered.png")

        for identity in ("fresh", "failed-export"):
            created = await cli("create", identity, "--model", selectors["fresh"])
            extensions = created["config"]["extension_config"]
            assert extensions["combined-provider"]["instances"] == [
                {"provider_id": providers["fresh"], "skill": names["fresh"]}
            ]
            assert extensions["builtin.skills"]["roots"] == [str(tmp_path / "fresh")]
            assert extensions["builtin"]["require_approval"] == []
            assert extensions["builtin.telemetry"]["service_name"] == "combined-new"
            if identity == "failed-export":
                behavior["status"] = 503
            began = monotonic()
            await cli("send", identity, f"PRIVATE_PROMPT_{identity}", "--input-id", identity)
            histories[identity] = await completed(identity, "fresh")
            await exported(identity, histories[identity])
            assert monotonic() - began < 15
            behavior["status"] = 200
            assert not any(
                event["name"] == "inquire"
                for event in records(histories[identity], "ToolCallRequestEvent")
            )
        assert "OpenTelemetry traces export rejected (HTTP 503)" in service.diagnostic()
        assert "OpenTelemetry logs export rejected (HTTP 503)" in service.diagnostic()
        assert "collector-private-error" not in service.diagnostic()
        assert [item["content"] for item in records(histories["fresh"], "ModelResultEvent")] == [
            item["content"] for item in records(histories["failed-export"], "ModelResultEvent")
        ]

        for identity, history in histories.items():
            await exported(identity, history)
            skill_identity = identity if identity in original else "fresh"
            name, provider = names[skill_identity], providers[skill_identity]
            attempts = journal(identity)
            assert [(entry["kind"], entry.get("tool")) for entry in attempts] == [
                ("model", None),
                ("tool", "load_skill"),
                ("model", None),
                ("tool", "read_skill_resource"),
                ("model", None),
            ]
            assert len({entry["call_id"] for entry in attempts}) == len(attempts) == 5
            model_attempts = [entry for entry in attempts if entry["kind"] == "model"]
            for entry in model_attempts:
                assert entry["provider_id"] == provider
                assert entry["prepared_input"]["model"]["name"] == selectors[skill_identity]
            results = [
                result["result"]["object"]
                for result in records(history, "ToolResultEvent")
                if "instructions" in result["result"].get("object", {})
                or "text" in result["result"].get("object", {})
            ]
            assert len(results) == 2
            assert results[0]["instructions"] == (
                f"COMBINED_INSTRUCTIONS_{name}: use scripts/\u53c2\u8003.py.\n"
            )
            assert results[0]["metadata"]["object"] == {"\U0001f989": name}
            assert results[0]["allowed-tools"] == "load_skill read_skill_resource python"
            assert results[1] == {
                "name": name,
                "path": "scripts/\u53c2\u8003.py",
                "text": resources[skill_identity],
            }
            model_results = records(history, "ModelResultEvent")
            assert {item["call_id"] for item in model_results} == {
                item["call_id"] for item in model_attempts
            }
            for item in model_results:
                assert item["metadata"]["fields"] == {
                    "response_id": f"response-{item['call_id']}",
                    "model": f"actual-{provider}",
                    "input_tokens": 0,
                    "output_tokens": 0,
                }
            captured = identity == "scoped"
            expected_service = {"inherited": "combined-global", "scoped": "combined-session"}.get(
                identity, "combined-new"
            )
            own_spans, own_logs = [], []
            payloads = {"/v1/traces": b"", "/v1/logs": b""}
            for path, headers, data, message in requests:
                assert headers["Authorization"] == "Bearer test-only-otlp-secret"
                assert b"test-only-otlp-secret" not in data and TOKEN.encode() not in data
                bundles = message.resource_spans if path == "/v1/traces" else message.resource_logs
                for resource in bundles:
                    items = (
                        [item for scope in resource.scope_spans for item in scope.spans]
                        if path == "/v1/traces"
                        else [item for scope in resource.scope_logs for item in scope.log_records]
                    )
                    if not any(
                        attributes(item)["duraagent.session.id"].string_value == identity
                        for item in items
                    ):
                        continue
                    assert all(
                        attributes(item)["duraagent.session.id"].string_value == identity
                        for item in items
                    )
                    assert (
                        attributes(resource.resource)["service.name"].string_value
                        == expected_service
                    )
                    (own_spans if path == "/v1/traces" else own_logs).extend(items)
                    payloads[path] += resource.SerializeToString()
            roots = {span.span_id: span for span in own_spans if span.name == "invoke_agent"}
            terminals = [span for span in own_spans if span.name != "invoke_agent"]
            assert len(terminals) == 5
            assert {attributes(span)["duraagent.call.id"].string_value for span in terminals} == {
                entry["call_id"] for entry in attempts
            }
            for span in terminals:
                attrs = attributes(span)
                root = roots[span.parent_span_id]
                assert root.trace_id == span.trace_id and not root.parent_span_id
                assert attrs["gen_ai.conversation.id"].string_value == identity
                assert attrs["duraagent.call.outcome"].string_value == "succeeded"
                if span.name.startswith("chat "):
                    assert span.name == "chat skill/model"
                    assert attrs["duraagent.provider.id"].string_value == provider
                    assert attrs["gen_ai.provider.name"].string_value == "installed-combination"
                    assert attrs["duraagent.model.vendor"].string_value == "test vendor"
                    assert attrs["gen_ai.request.model"].string_value == "skill/model"
                    assert attrs["gen_ai.response.model"].string_value == f"actual-{provider}"
                    assert attrs["gen_ai.response.id"].string_value == (
                        "response-" + attrs["duraagent.call.id"].string_value
                    )
                    assert attrs["gen_ai.usage.input_tokens"].int_value == 0
                    assert attrs["gen_ai.usage.output_tokens"].int_value == 0
                    assert ("gen_ai.input.messages" in attrs) == captured
                else:
                    assert span.name in {
                        "execute_tool load_skill",
                        "execute_tool read_skill_resource",
                    }
                    assert ("gen_ai.tool.call.arguments" in attrs) == captured
                details = [
                    item
                    for item in own_logs
                    if item.event_name
                    in {
                        "gen_ai.client.inference.operation.details",
                        "duraagent.tool.invocation.details",
                    }
                    and attributes(item)["duraagent.call.id"].string_value
                    == attrs["duraagent.call.id"].string_value
                ]
                assert len(details) == 1
                assert details[0].span_id == span.span_id and details[0].trace_id == span.trace_id
                log_attrs = attributes(details[0])
                if span.name.startswith("chat "):
                    for key in (
                        "duraagent.provider.id",
                        "gen_ai.provider.name",
                        "duraagent.model.vendor",
                        "gen_ai.request.model",
                        "gen_ai.response.id",
                        "gen_ai.response.model",
                        "gen_ai.usage.input_tokens",
                        "gen_ai.usage.output_tokens",
                    ):
                        assert log_attrs[key] == attrs[key]
                    assert ("gen_ai.input.messages" in log_attrs) == captured
                else:
                    assert ("gen_ai.tool.call.arguments" in log_attrs) == captured
                    if captured:
                        for values in (attrs, log_attrs):
                            arguments = {
                                item.key: item.value.string_value
                                for item in values["gen_ai.tool.call.arguments"].kvlist_value.values
                            }
                            assert arguments == (
                                {"name": name}
                                if span.name == "execute_tool load_skill"
                                else {"name": name, "path": "scripts/\u53c2\u8003.py"}
                            )
            committed = [
                item for item in own_logs if item.event_name == "duraagent.event.committed"
            ]
            assert len(committed) == len(history)
            assert {
                (
                    attributes(item)["duraagent.event.index"].int_value,
                    attributes(item)["duraagent.event.id"].string_value,
                )
                for item in committed
            } == {
                (item["index"], item["event"]["record"]["fields"]["event_id"]) for item in history
            }
            if identity in original:
                assert {
                    attributes(item)["duraagent.call.waiting_source_id"].string_value
                    for item in committed
                    if "duraagent.call.waiting_source_id" in attributes(item)
                } == {entry["call_id"] for entry in attempts if entry["kind"] == "tool"}
            for payload in payloads.values():
                for marker in (
                    f"PRIVATE_PROMPT_{identity}",
                    f"COMBINED_INSTRUCTIONS_{name}",
                    f"COMBINED_RESOURCE_{name}",
                ):
                    assert (marker.encode() in payload) == captured
                for other in names.values():
                    if other != name:
                        assert f"COMBINED_INSTRUCTIONS_{other}".encode() not in payload
                        assert f"COMBINED_RESOURCE_{other}".encode() not in payload
            assert "test-only-otlp-secret" not in json.dumps(history)
            assert TOKEN not in json.dumps(history)
        traces_by_session = {
            identity: {
                span.trace_id
                for span in spans(requests)
                if attributes(span)["duraagent.session.id"].string_value == identity
            }
            for identity in histories
        }
        assert all(
            not traces_by_session[left] & traces_by_session[right]
            for left in histories
            for right in histories
            if left != right
        )
        stable = invocations.read_bytes(), len(requests)
        for identity, history in histories.items():
            assert await cli("history", identity) == history
            assert not (await cli("status", identity))["pending_inputs"]
        await page.get_by_role("button", name="Refresh", exact=True).click()
        assert await agrees_with_clients("inherited") == histories["inherited"]
        assert (invocations.read_bytes(), len(requests)) == stable

        session_list = await cli("sessions")
        for index, invalid in enumerate(
            (
                {"combined-provider": {"instances": [{"provider_id": 3, "skill": names["fresh"]}]}},
                {"builtin": {"require_approval": ["inquire"]}},
                {"builtin.skills": {"selected": ["missing"]}},
                {"builtin.telemetry": {"capture_content": True}},
            )
        ):
            identity = f"invalid-{index}"
            rejected = await api(
                "POST",
                prefix,
                status=400,
                body={
                    "session_id": identity,
                    "model": selectors["fresh"],
                    "extension_config": invalid,
                },
            )
            assert rejected["error"]["code"] == "invalid_request"
            for suffix in ("", "/history"):
                missing = await api("GET", f"{prefix}/{identity}{suffix}", status=404)
                assert missing["error"]["code"] == "session_not_found"
        assert await cli("sessions") == session_list
        assert (invocations.read_bytes(), len(requests)) == stable

        completed_logs = [item.SerializeToString() for item in logs(requests)]
        completed_spans = [
            item.SerializeToString() for item in spans(requests) if item.name != "invoke_agent"
        ]
        for identity in original:
            repeated = await cli("receipt", identity, inquiries[identity], '{"answer":true}')
            assert repeated == {**receipts[f"resource-{identity}"], "created": False}
            assert await cli("history", identity) == histories[identity]
        await service.stop()
        assert [item.SerializeToString() for item in logs(requests)] == completed_logs
        assert [
            item.SerializeToString() for item in spans(requests) if item.name != "invoke_agent"
        ] == completed_spans
        (tmp_path / "inherited" / names["inherited"] / "scripts" / "\u53c2\u8003.py").write_text(
            "changed"
        )
        (tmp_path / "scoped" / names["scoped"] / "SKILL.md").unlink()
        service = start(host_arguments, host_env, "installed-combined-service-3")
        await ready(service, url + "/v1/runtimes", token=TOKEN)
        for identity in original:
            for action, body in (
                ("messages", {"content": "must not enter history", "input_id": f"bad-{identity}"}),
                ("continuations", {"input_id": f"bad-resume-{identity}"}),
            ):
                rejected = await api("POST", f"{prefix}/{identity}/{action}", body=body, status=409)
                assert rejected["error"]["code"] == "binding_mismatch"
            assert await cli("history", identity) == histories[identity]
            assert not (await cli("status", identity))["pending_inputs"]
        assert invocations.read_bytes() == stable[0]
        await cli("create", "still-valid", "--model", selectors["fresh"])
        await cli("send", "still-valid", "Valid sources remain usable", "--input-id", "still-valid")
        histories["still-valid"] = await completed("still-valid", "fresh")
        await exported("still-valid", histories["still-valid"])
        assert len(journal("still-valid")) == 5
        assert len(journal()) == 25
        assert len({(item["session_id"], item["call_id"]) for item in journal()}) == 25
        assert all(
            sha256((tmp_path / path).read_bytes()).hexdigest() == digest
            for path, digest in source_hashes.items()
            if path.startswith("fresh/")
        )
        assert all(not (tmp_path / f"{identity}-script-executed").exists() for identity in names)
        assert not (tmp_path / "unused-credentials").exists()
        service.check()
        web.check()
        evidence = {"histories": histories, "receipts": receipts, "pending": pending}
        (tmp_path / "combined-evidence.json").write_text(json.dumps(evidence, indent=2))
        otlp = tmp_path / "combined-otlp"
        otlp.mkdir()
        for index, (path, _, data, _) in enumerate(requests):
            (otlp / f"{index:03}-{path.rsplit('/', 1)[1]}.pb").write_bytes(data)
        if destination := os.environ.get("DURA_WEB_TEST_ARTIFACTS"):
            for path in (invocations, tmp_path / "combined-evidence.json"):
                shutil.copy2(path, destination)
            shutil.copytree(otlp, Path(destination) / otlp.name)


@pytest.mark.parametrize("recovery", ["automatic", "explicit"])
@pytest.mark.requirement(
    "ARC-004", "RUN-003", "WEB-001", "WEB-002", "WEB-004", "WEB-006", "WEB-007", "WEB-009"
)
@pytest.mark.diagram("clients/web/browse.sequence:installed-recovery")
async def test_installed_browser_and_cli_recover_durable_approval_across_process_restarts(
    installed_product, tmp_path, browser_page, recovery
):
    """Given installed clients and pending approval, when hosts restart, then recover once."""
    directory, interpreters = installed_product
    page = browser_page
    env = process_environment(tmp_path)
    authorized = process_environment(tmp_path, token=TOKEN)
    service_port, web_port = free_port(), free_port()
    service_url, address = f"http://127.0.0.1:{service_port}", f"http://127.0.0.1:{web_port}"
    effects = tmp_path / "effects.jsonl"
    host_arguments = [
        str(interpreters["host"]),
        "-I",
        str(directory / "host.py"),
        "--store",
        str(tmp_path / "store"),
        "--effects",
        str(effects),
        "--port",
        str(service_port),
    ]
    web_arguments = [
        command(interpreters["client"], "dura-agent-web"),
        "--service-url",
        service_url,
        "--port",
        str(web_port),
    ]

    async def cli(*arguments):
        result = await invoke(
            [command(interpreters["client"], "dura-agent"), "--url", service_url, *arguments],
            tmp_path,
            authorized,
        )
        return json.loads(result.stdout)

    async def agrees_with_cli():
        history = await cli("history", "delivery")
        await expect(page.locator("#history li")).to_have_count(len(history))
        shown = [
            json.loads(text) for text in await page.locator("#history pre").all_text_contents()
        ]
        assert shown == history
        assert [item["index"] for item in history] == list(range(len(history)))
        return history

    async with processes(tmp_path) as start:
        service = start(host_arguments, authorized, f"installed-{recovery}-service-1")
        await ready(service, service_url + "/v1/runtimes", token=TOKEN)
        web = start(web_arguments, env, f"installed-{recovery}-web-1")
        assert "Dura" in await ready(web, address)
        assert await cli("sessions") == []
        models = await cli("models")
        assert len(models) == 1
        model = models[0]["name"]
        await choose_runtime(page, address)
        await page.get_by_label("New Session ID", exact=True).fill("delivery")
        await page.get_by_label("Model", exact=True).select_option(label=model)
        await page.get_by_label("System prompt", exact=True).fill("Use deterministic test tools.")
        await page.get_by_role("button", name="Create Session", exact=True).click()
        await expect(page.locator("#create-status")).to_have_text("Session created.")
        await page.get_by_label("User message", exact=True).fill("Record, then request approval.")
        await page.get_by_role("button", name="Send message", exact=True).click()
        await expect(page.locator(".inquiry")).to_have_count(1, timeout=15000)
        await expect(page.locator(".inquiry").get_by_label("Answer", exact=True)).to_be_enabled()
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        before = await agrees_with_cli()
        initial_effects = effects.read_text().splitlines()
        assert len(initial_effects) == 1
        state = await cli("status", "delivery")
        guarded = next(
            call
            for call in state["calls"]
            if call["request"]["record"]["fields"].get("name") == "guarded_effect"
        )
        assert guarded["start"] is None and guarded["result"] is None
        inquiry_id = next(
            call["call_id"]
            for call in state["calls"]
            if call["request"]["record"]["fields"].get("name") == "inquire"
        )
        await screenshot(page, f"installed-{recovery}-pending.png")

        old_pid = service.process.pid
        await service.stop()
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "reconnecting")
        if recovery == "explicit":
            await expect(page.locator("#stream-status")).to_have_attribute(
                "data-state", "error", timeout=45000
            )
        service = start(host_arguments, authorized, f"installed-{recovery}-service-2")
        assert service.process.pid != old_pid
        await ready(service, service_url + "/v1/runtimes", token=TOKEN)
        if recovery == "explicit":
            receipt = await cli("resume", "delivery", "--input-id", "offline-resume")
            assert receipt["created"]
            await page.get_by_role("button", name="Reconnect observation", exact=True).click()
        await expect(page.locator("#stream-status")).to_have_attribute(
            "data-state", "live", timeout=15000
        )
        history = await agrees_with_cli()
        assert history[: len(before)] == before
        assert effects.read_text().splitlines() == initial_effects
        row = page.locator(".inquiry")
        await expect(row).to_contain_text(inquiry_id)
        await row.get_by_role("button", name="Use boolean true", exact=True).click()
        await row.get_by_role("button", name="Submit answer", exact=True).click()
        await expect(row.locator(".answer-status")).to_contain_text("Answer accepted")
        await expect(page.locator("#history")).to_contain_text(
            "Installed work completed.", timeout=15000
        )
        completed = await agrees_with_cli()
        final_effects = effects.read_text().splitlines()
        assert final_effects[:1] == initial_effects and len(final_effects) == 2
        assert len({json.loads(line)["call_id"] for line in final_effects}) == 2
        assert await cli("sessions") == [{"session_id": "delivery"}]
        retry = await cli("receipt", "delivery", inquiry_id, '{"answer":true}')
        assert not retry["created"]
        assert await cli("history", "delivery") == completed

        await page.get_by_role("button", name="Stop observation", exact=True).click()
        await service.stop()
        service = start(host_arguments, authorized, f"installed-{recovery}-service-3")
        await ready(service, service_url + "/v1/runtimes", token=TOKEN)
        assert await cli("history", "delivery") == completed
        receipt = await cli("send", "delivery", "Offline continuation", "--input-id", "offline")
        assert receipt["created"]
        await page.get_by_role("button", name="Reconnect observation", exact=True).click()
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        await expect(page.locator("#history")).to_contain_text("Offline continuation")
        async with asyncio.timeout(15):
            while True:
                state = await cli("status", "delivery")
                if not state["calls"] and not state["pending_inputs"]:
                    break
                await asyncio.sleep(0.05)
        final = await agrees_with_cli()
        assert final[: len(completed)] == completed and len(final) > len(completed)
        assert effects.read_text().splitlines() == final_effects
        await screenshot(page, f"installed-{recovery}-recovered.png")

        await page.get_by_label("User message", exact=True).fill("Unsent draft")
        await web.stop()
        web = start(web_arguments, env, f"installed-{recovery}-web-2")
        await ready(web, address)
        await page.reload()
        await expect(page.get_by_role("status")).to_contain_text("Disconnected")
        await expect(page.get_by_label("Service token", exact=True)).to_have_value("")
        await expect(page.locator("#history")).to_be_empty()
        assert await page.evaluate("localStorage.length + sessionStorage.length") == 0
        assert await page.context.cookies() == []
        await choose_runtime(page, address)
        await page.get_by_label("Saved Session", exact=True).select_option(label="delivery")
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        await expect(page.get_by_label("User message", exact=True)).to_have_value("")
        assert await agrees_with_cli() == final
        assert effects.read_text().splitlines() == final_effects
        await screenshot(page, f"installed-{recovery}-reloaded.png")
        service.check()
        web.check()
