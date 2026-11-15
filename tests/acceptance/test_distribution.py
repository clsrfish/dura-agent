"""Installed-wheel acceptance, independent of editable source imports."""

import os
import shutil
import subprocess
import sys
import tomllib
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[2]
ACCEPTANCE = Path(__file__).resolve().parent
MEMBERS = {
    "duraagent-harness": ("duraagent/harness", set()),
    "duraagent-services-protocol": ("duraagent/services/protocol", set()),
    "duraagent-services": (
        "duraagent/services",
        {"duraagent-harness", "duraagent-services-protocol"},
    ),
    "duraagent-clients-cli": ("duraagent/clients/cli", {"duraagent-services-protocol"}),
    "duraagent-clients-web": ("duraagent/clients/web", set()),
    "duraagent-harness-extensions-builtin": (
        "duraagent/harness/extensions/builtin",
        {"duraagent-harness"},
    ),
    "duraagent-harness-extensions-github-copilot": (
        "duraagent/harness/extensions/github_copilot",
        {"duraagent-harness"},
    ),
}


def run(*arguments, cwd, env=None, timeout=180):
    result = subprocess.run(
        arguments, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


pytestmark = pytest.mark.acceptance


@pytest.fixture(scope="session")
def wheels(tmp_path_factory):
    directory = tmp_path_factory.mktemp("wheels")
    run(
        "uv",
        "build",
        "--all-packages",
        "--wheel",
        "--no-build-isolation",
        "--offline",
        "--out-dir",
        str(directory),
        cwd=ROOT,
    )
    result = {}
    for path in directory.glob("*.whl"):
        with ZipFile(path) as wheel:
            metadata = next(name for name in wheel.namelist() if name.endswith("/METADATA"))
            name = BytesParser().parsebytes(wheel.read(metadata))["Name"]
        result[name] = path
    constraints = run(
        "uv",
        "export",
        "--locked",
        "--all-packages",
        "--no-emit-workspace",
        "--no-hashes",
        "--no-header",
        "--no-annotate",
        cwd=ROOT,
    )
    (directory / "constraints.txt").write_text(
        constraints + "\n" + "\n".join(f"{name} @ {path.as_uri()}" for name, path in result.items())
    )
    return result


@pytest.fixture
def environment(tmp_path):
    directory = tmp_path / "venv"
    run("uv", "venv", "--python", sys.executable, str(directory), cwd=tmp_path)
    return directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def install(environment, wheels, name, *test_dependencies):
    assert name in wheels, f"Required distribution has not been built: {name}"
    run(
        "uv",
        "pip",
        "install",
        "--python",
        str(environment),
        "--constraints",
        str(wheels[name].parent / "constraints.txt"),
        "--find-links",
        str(wheels[name].parent),
        str(wheels[name]),
        *test_dependencies,
        cwd=environment.parent,
    )


def inspect(environment, source):
    return run(str(environment), "-I", "-c", source, cwd=environment.parent)


@pytest.mark.requirement("ARC-001", "ARC-002", "ARC-003", "ARC-004")
@pytest.mark.architecture("Harness", "Service", "Service protocol", "Client")
@pytest.mark.diagram("architecture/packages.component:dependencies")
def test_wheels_own_disjoint_files_and_declare_independent_dependencies(wheels):
    """Given wheels, when inspecting payloads, then files and dependencies have distinct owners."""
    assert set(wheels) == set(MEMBERS)
    owners = {}
    shared = {
        "duraagent",
        "duraagent/harness",
        "duraagent/harness/extensions",
        "duraagent/services",
        "duraagent/clients",
    }
    for name, path in wheels.items():
        prefix, expected_dependencies = MEMBERS[name]
        with ZipFile(path) as wheel:
            files = wheel.namelist()
            payload = [item for item in files if ".dist-info/" not in item]
            assert payload
            assert all(item.startswith(prefix + "/") for item in payload)
            assert prefix + "/py.typed" in payload
            assert not any(namespace + "/__init__.py" in payload for namespace in shared)
            for item in payload:
                assert item not in owners, f"{name} and {owners.get(item)} both own {item}"
                owners[item] = name
            metadata_path = next(item for item in files if item.endswith("/METADATA"))
            metadata = BytesParser().parsebytes(wheel.read(metadata_path))
            requirements = metadata.get_all("Requires-Dist", [])
            dependencies = set()
            for raw in requirements:
                requirement = Requirement(raw)
                dependency = canonicalize_name(requirement.name)
                if dependency.startswith("duraagent-"):
                    dependencies.add(dependency)
                    assert requirement.specifier, f"Unversioned workspace dependency: {raw}"
                assert requirement.url is None, "Published dependencies must use package versions"
            assert dependencies == expected_dependencies
            if name == "duraagent-services-protocol":
                assert not requirements
    assert "duraagent/harness/extensions/builtin/__init__.py" in owners
    assert "duraagent/harness/extensions/api/__init__.py" in owners
    assert not any(name.startswith("duraagent/services/infrastructure/llm/") for name in owners)


@pytest.mark.requirement("ARC-001", "ARC-004")
@pytest.mark.architecture("Harness")
@pytest.mark.diagram("architecture/packages.component:dependencies")
def test_harness_wheel_meets_acceptance_criteria_without_service_or_clients(
    wheels, environment, tmp_path
):
    """Given only the Harness wheel, when used outside the repo, then all Harness criteria pass."""
    install(environment, wheels, "duraagent-harness", "pytest")
    inspect(
        environment,
        """
from importlib.metadata import distributions
from importlib.util import find_spec
import duraagent
import duraagent.harness
assert duraagent.__file__ is None
assert duraagent.harness.__file__ is None
assert {item.metadata["Name"] for item in distributions()
        if item.metadata["Name"].startswith("duraagent-")} == {"duraagent-harness"}
assert find_spec("duraagent.services") is None
assert find_spec("duraagent.clients") is None
assert find_spec("duraagent.harness.extensions.builtin") is None
assert find_spec("duraagent.harness.extensions.github_copilot") is None
assert find_spec("aiohttp") is None
assert find_spec("litellm") is None
assert find_spec("opentelemetry") is None
assert find_spec("yaml") is None
""",
    )
    cases = tmp_path / "harness-acceptance"
    shutil.copytree(
        ACCEPTANCE / "harness", cases / "harness", ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copy2(ACCEPTANCE / "conftest.py", cases / "conftest.py")
    markers = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["pytest"]["ini_options"][
        "markers"
    ]
    (cases / "pytest.ini").write_text(
        "[pytest]\naddopts = --strict-markers\nmarkers =\n"
        + "".join(f"    {marker}\n" for marker in markers)
    )
    run(
        str(environment),
        "-I",
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        "harness",
        cwd=cases,
        timeout=600,
        env={
            **os.environ,
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTEST_ADDOPTS": "",
            "PYTEST_PLUGINS": "",
        },
    )


@pytest.mark.requirement("ARC-002", "ARC-003", "ARC-004")
@pytest.mark.architecture("Service", "Service protocol", "Client")
@pytest.mark.diagram("architecture/packages.component:dependencies")
def test_protocol_and_cli_install_without_harness_or_server(wheels, environment):
    """Given protocol and CLI wheels, when installing them, then no Harness or host is needed."""
    install(environment, wheels, "duraagent-services-protocol")
    inspect(
        environment,
        """
from importlib.util import find_spec
from duraagent.services.protocol import (
    CreateSessionInput, InputReceipt, RequestError, SessionIdentity,
)
request: CreateSessionInput = {"session_id": "session", "model": "provider/vendor/model"}
receipt: InputReceipt = {"session_id": request["session_id"], "event_id": "input", "created": True}
assert receipt["session_id"] == "session"
identity: SessionIdentity = {"session_id": "session"}
assert identity == {"session_id": request["session_id"]}
assert RequestError(code="invalid_request", message="bad").as_dict()["code"] == "invalid_request"
assert find_spec("duraagent.harness") is None
assert find_spec("duraagent.services.application") is None
assert find_spec("aiohttp") is None
assert find_spec("jsonschema") is None
assert find_spec("duraagent.clients") is None
assert find_spec("opentelemetry") is None
""",
    )
    install(environment, wheels, "duraagent-clients-cli")
    inspect(
        environment,
        """
from importlib.util import find_spec
from duraagent.clients.cli import parser
from duraagent.clients.cli.transport import HttpConnection
assert parser().parse_args(["status", "demo"]).session == "demo"
assert parser().parse_args(["--runtime", "research", "sessions"]).command == "sessions"
assert callable(HttpConnection.sessions)
assert find_spec("duraagent.harness") is None
assert find_spec("duraagent.services.application") is None
assert find_spec("litellm") is None
""",
    )
    run(str(environment), "-I", "-m", "duraagent.clients.cli", "--help", cwd=environment.parent)
    install(environment, wheels, "duraagent-services")
    inspect(
        environment,
        """
from importlib.util import find_spec
from duraagent.services.bootstrap import create_app
from duraagent.services.testing import create_store
assert callable(create_app)
assert callable(create_store)
assert find_spec("litellm") is None
assert find_spec("httpx") is None
assert find_spec("duraagent.harness.extensions.builtin") is None
assert find_spec("duraagent.harness.extensions.github_copilot") is None
assert find_spec("opentelemetry") is None
""",
    )
    run(str(environment), "-I", "-m", "duraagent.services", "--help", cwd=environment.parent)


@pytest.mark.requirement("ARC-001", "ARC-004", "EXT-001", "EXT-002", "MOD-003")
@pytest.mark.architecture("Concrete extension", "Harness")
@pytest.mark.diagram("architecture/packages.component:dependencies")
def test_provider_wheel_constructs_offline_without_service_clients_or_eager_sdk_loading(
    wheels, environment
):
    """Given an isolated provider wheel, when registered and removed, then preserve Harness."""
    install(environment, wheels, "duraagent-harness-extensions-github-copilot")
    inspect(
        environment,
        """
import sys
from dataclasses import replace
from importlib.util import find_spec
from duraagent.harness.extensions.api import ExtensionRegistry
from duraagent.harness.extensions.github_copilot import register
import httpx
def forbidden(*args, **kwargs):
    raise AssertionError("Construction allocated a network client")
httpx.AsyncClient = forbidden
httpx.Client = forbidden
registry = ExtensionRegistry()
declaration = register(registry)
configured = registry.configure(replace(declaration, config={"instances": [
    {"provider_id": "work", "timeout": 10},
    {"provider_id": "personal", "timeout": 45.0},
]}))
extension = registry.resolve(configured)
assert [item.provider_id for item in extension.providers] == ["work", "personal"]
assert [item.provider.timeout for item in extension.providers] == [10.0, 45.0]
assert "litellm" not in sys.modules
assert find_spec("litellm") is not None
assert find_spec("duraagent.services") is None
assert find_spec("duraagent.clients") is None
assert find_spec("duraagent.harness.extensions.builtin") is None
""",
    )
    run(
        str(environment),
        "-I",
        "-m",
        "duraagent.harness.extensions.github_copilot",
        "--help",
        cwd=environment.parent,
    )
    executable = environment.parent / (
        "dura-agent-github-copilot.exe" if os.name == "nt" else "dura-agent-github-copilot"
    )
    run(str(executable), "--help", cwd=environment.parent)
    run(
        "uv",
        "pip",
        "uninstall",
        "--python",
        str(environment),
        "duraagent-harness-extensions-github-copilot",
        cwd=environment.parent,
    )
    inspect(
        environment,
        """
from importlib.util import find_spec
from duraagent.harness.extensions.api import BoundProvider, ExtensionRegistry
from duraagent.harness.runtime import Runtime, Provider
assert callable(ExtensionRegistry)
assert find_spec("duraagent.harness.extensions.github_copilot") is None
""",
    )


@pytest.mark.requirement("ARC-001", "ARC-004", "ARC-005", "TEL-001", "SKL-001", "SKL-002")
@pytest.mark.architecture("Harness", "Concrete extension", "Builtin extension")
@pytest.mark.diagram("architecture/packages.component:dependencies")
def test_builtin_installs_without_service_and_can_be_removed_independently(wheels, environment):
    """Given the builtin wheel, when installed and removed, then Harness stays independent."""
    install(environment, wheels, "duraagent-harness-extensions-builtin")
    inspect(
        environment,
        """
from importlib.util import find_spec
import duraagent
import duraagent.harness
import duraagent.harness.extensions
from duraagent.harness.extensions.api import Extension, ExtensionRegistry
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.extensions.builtin.telemetry import register, telemetry, TelemetryConfig
from duraagent.harness.extensions.builtin.skills import (
    SkillsConfig, register as register_skills,
)
from duraagent.harness.runtime import RunContext, current_observation_context
import asyncio
import contextlib
import io
from pathlib import Path
import tempfile
import threading
extension = builtin()
assert isinstance(extension, Extension)
assert any(tool.definition.name == "inquire" for tool in extension.tools)
assert duraagent.__file__ is None
assert duraagent.harness.__file__ is None
assert duraagent.harness.extensions.__file__ is None
assert find_spec("duraagent.services") is None
assert find_spec("duraagent.clients") is None
assert find_spec("opentelemetry.sdk") is not None
assert find_spec("duraagent.harness.extensions.github_copilot") is None
assert find_spec("litellm") is None
assert find_spec("yaml") is not None
registry = ExtensionRegistry()
spec = register(registry)
assert registry.resolve(spec).bind_to_session is False
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory).resolve()
    skill = root / "sample"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\\nname: sample\\ndescription: Sample local task.\\n---\\nInstalled instructions.\\n"
    )
    (skill / "note.txt").write_text("Installed resource.")
    spec = register_skills(registry)
    from dataclasses import replace
    configured = registry.configure(replace(spec, config={"roots": [str(root)]}))
    extension = registry.resolve(configured)
    assert extension.bind_to_session
    assert "Installed instructions" not in str(extension.tools[0].definition)
    async def load():
        result = await extension.tools[0].handler(
            extension.tools[0].arguments_type(name="sample"), session_id="s", call_id="c"
        )
        assert result["instructions"] == "Installed instructions.\\n"
        assert result["resources"] == [
            {"path": "note.txt", "bytes": 19, "format": "utf-8"}
        ]
    asyncio.run(load())
threads = set(threading.enumerate())
observer = telemetry(TelemetryConfig(enabled=True))
failure = ValueError("private")
async def execute(context):
    assert current_observation_context() is None
    raise failure
out, err = io.StringIO(), io.StringIO()
with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
    try:
        asyncio.run(observer.run[0](RunContext(session_id="s"), execute))
    except ValueError as error:
        assert error is failure
    else:
        raise AssertionError("Observation replaced the invocation failure")
assert out.getvalue() == ""
assert "invoke_agent" in err.getvalue()
assert "duraagent.run.failed" in err.getvalue()
assert "chat model" not in err.getvalue()
assert "private" not in err.getvalue()
assert current_observation_context() is None
assert set(threading.enumerate()) == threads
""",
    )
    run(
        "uv",
        "pip",
        "uninstall",
        "--python",
        str(environment),
        "duraagent-harness-extensions-builtin",
        cwd=environment.parent,
    )
    inspect(
        environment,
        """
from importlib.util import find_spec
from duraagent.harness.runtime import Runtime
from duraagent.harness.extensions.api import ExtensionRegistry
assert callable(ExtensionRegistry)
assert find_spec("duraagent.harness.extensions.builtin") is None
""",
    )


@pytest.mark.requirement("ARC-003", "ARC-004", "WEB-001")
@pytest.mark.architecture("Client")
@pytest.mark.diagram(
    "architecture/packages.component:dependencies", "clients/web/browse.sequence:read"
)
def test_web_installs_with_assets_and_runs_without_harness_service_or_cli(wheels, environment):
    """Given the Web wheel, when installed independently, then its entry and local assets work."""
    install(environment, wheels, "duraagent-clients-web")
    inspect(
        environment,
        """
import asyncio
from importlib.metadata import distributions
from importlib.util import find_spec
from aiohttp import ClientSession
from aiohttp.test_utils import TestServer
from duraagent.clients.web import create_app
assert {item.metadata["Name"] for item in distributions()
        if item.metadata["Name"].startswith("duraagent-")} == {"duraagent-clients-web"}
assert find_spec("duraagent.harness") is None
assert find_spec("duraagent.services") is None
assert find_spec("duraagent.clients.cli") is None
async def check():
    async with TestServer(create_app()) as host, ClientSession() as http:
        for path in ("/", "/assets/app.js", "/assets/style.css"):
            async with http.get(host.make_url(path)) as response:
                assert response.status == 200 and await response.read()
asyncio.run(check())
""",
    )
    run(str(environment), "-I", "-m", "duraagent.clients.web", "--help", cwd=environment.parent)
