"""Delivered wheels used by separate processes, a real browser and an independent CLI."""

import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from aiohttp import ClientConnectionError, ClientSession, ClientTimeout
from playwright.async_api import expect
from test_distribution import ROOT, inspect, install, run
from test_distribution import wheels as wheels
from test_web_browser import TOKEN, choose_runtime, screenshot
from test_web_browser import browser_page as browser_page

pytestmark = pytest.mark.acceptance


@pytest.fixture(scope="module")
def installed_product(wheels, tmp_path_factory):
    directory = tmp_path_factory.mktemp("installed-product")
    assert not directory.is_relative_to(ROOT)
    interpreters = {}
    for role, packages in (
        ("host", ("duraagent-services", "duraagent-harness-extensions-builtin")),
        ("client", ("duraagent-clients-cli", "duraagent-clients-web")),
    ):
        venv = directory / role
        run("uv", "venv", "--python", sys.executable, str(venv), cwd=directory)
        python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        install(python, wheels, packages[0], str(wheels[packages[1]]))
        interpreters[role] = python
        expected = (
            {*packages, "duraagent-services-protocol", "duraagent-harness"}
            if role == "host"
            else {*packages, "duraagent-services-protocol"}
        )
        inspect(
            python,
            f"""
import sys
from importlib.metadata import distributions
from pathlib import Path
installed = [d for d in distributions() if d.metadata["Name"].startswith("duraagent-")]
assert {{d.metadata["Name"] for d in installed}} == {expected!r}
for distribution in installed:
    for file in distribution.files:
        if str(file).endswith((".py", ".js", ".css", ".html")):
            assert Path(distribution.locate_file(file)).resolve().is_relative_to(sys.prefix)
""",
        )
    shutil.copy2(Path(__file__).with_name("installed_host.py"), directory / "host.py")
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
    env = process_environment(tmp_path)
    for entry in (host, cli, web):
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
            "MODULE:FACTORY",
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
        result = await invoke([web, "--port", str(port)], tmp_path, env, expected=1)
        assert "address already in use" in result.stderr.lower()
        service.check()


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
