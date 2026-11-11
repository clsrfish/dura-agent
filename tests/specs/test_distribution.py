"""Workspace and installed-wheel acceptance, independent of editable source imports."""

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
SPECS = Path(__file__).resolve().parent
MEMBERS = {
    "duraagent-harness": ("duraagent/harness", set()),
    "duraagent-services-protocol": ("duraagent/services/protocol", set()),
    "duraagent-services": (
        "duraagent/services",
        {"duraagent-harness", "duraagent-services-protocol"},
    ),
    "duraagent-clients-cli": ("duraagent/clients/cli", {"duraagent-services-protocol"}),
    "duraagent-clients-web": ("duraagent/clients/web", set()),
    "duraagent-harness-extensions-arithmetic": (
        "duraagent/harness/extensions/arithmetic",
        {"duraagent-harness"},
    ),
    "duraagent-harness-extensions-builtin": (
        "duraagent/harness/extensions/builtin",
        {"duraagent-harness"},
    ),
}


def run(*arguments, cwd, env=None, timeout=180):
    result = subprocess.run(
        arguments, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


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


@pytest.mark.spec("ARC-004")
@pytest.mark.diagram("architecture/packages.component:dependencies")
def test_workspace_is_virtual_and_resolves_independent_distribution_members():
    """Given the uv workspace, when resolving members, then each has independent metadata."""
    manifest = tomllib.loads((ROOT / "pyproject.toml").read_text())
    settings = manifest["tool"]["uv"]
    assert settings["package"] is False
    workspace = settings["workspace"]
    paths = {path for pattern in workspace["members"] for path in ROOT.glob(pattern)}
    excluded = {path for pattern in workspace.get("exclude", []) for path in ROOT.glob(pattern)}
    members = {}
    for path in paths - excluded:
        metadata = tomllib.loads((path / "pyproject.toml").read_text())
        name = metadata["project"]["name"]
        assert name == path.name and name not in members
        assert metadata["project"]["version"]
        assert metadata["build-system"]["build-backend"]
        assert settings["sources"][name]["workspace"] is True
        members[name] = path
    assert set(members) == set(MEMBERS)


@pytest.mark.spec("ARC-001", "ARC-002", "ARC-003", "ARC-004")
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
    assert "duraagent/harness/extensions/arithmetic/__init__.py" in owners
    assert "duraagent/harness/extensions/api/__init__.py" in owners


@pytest.mark.spec("ARC-001", "ARC-004")
@pytest.mark.architecture("Harness")
@pytest.mark.diagram("architecture/packages.component:dependencies")
def test_harness_wheel_passes_its_pure_contracts_without_service_or_clients(
    wheels, environment, tmp_path
):
    """Given only the Harness wheel, when running pure contracts outside the repo, then all pass."""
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
assert find_spec("duraagent.harness.extensions.arithmetic") is None
assert find_spec("aiohttp") is None
assert find_spec("litellm") is None
""",
    )
    cases = tmp_path / "harness-specs"
    shutil.copytree(
        SPECS / "harness", cases / "harness", ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copy2(SPECS / "conftest.py", cases / "conftest.py")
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


@pytest.mark.spec("ARC-002", "ARC-003", "ARC-004")
@pytest.mark.architecture("Service", "Service protocol", "Client")
@pytest.mark.diagram("architecture/packages.component:dependencies")
def test_protocol_and_cli_install_without_harness_or_server(wheels, environment):
    """Given protocol and CLI wheels, when installing them, then no Harness or host is needed."""
    install(environment, wheels, "duraagent-services-protocol")
    inspect(
        environment,
        """
from importlib.util import find_spec
from duraagent.services.protocol import RequestError, RuntimeProtocol
assert RequestError(code="invalid_request", message="bad").as_dict()["code"] == "invalid_request"
assert find_spec("duraagent.harness") is None
assert find_spec("duraagent.services.application") is None
assert find_spec("aiohttp") is None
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
assert find_spec("duraagent.harness") is None
assert find_spec("duraagent.services.application") is None
""",
    )
    run(str(environment), "-I", "-m", "duraagent.clients.cli", "--help", cwd=environment.parent)
    install(environment, wheels, "duraagent-services")
    inspect(
        environment,
        """
from importlib.util import find_spec
from duraagent.services.interfaces.server import create_app
from duraagent.services.testing import create_store
assert callable(create_app)
assert callable(create_store)
assert find_spec("litellm") is None
assert find_spec("duraagent.harness.extensions.arithmetic") is None
""",
    )
    run(str(environment), "-I", "-m", "duraagent.services", "--help", cwd=environment.parent)


@pytest.mark.spec("ARC-001", "ARC-004")
@pytest.mark.architecture("Harness", "Concrete extension")
@pytest.mark.diagram("architecture/packages.component:dependencies")
def test_extension_installs_against_harness_only_and_uninstalls_without_removing_harness(
    wheels, environment
):
    """Given a separately installed extension, when removing it, then the Harness remains usable."""
    install(environment, wheels, "duraagent-harness-extensions-arithmetic")
    inspect(
        environment,
        """
import asyncio
from importlib.util import find_spec
import duraagent
import duraagent.harness
import duraagent.harness.extensions
from duraagent.harness.extensions.api import Extension
from duraagent.harness.extensions.arithmetic import AddArguments, arithmetic
from duraagent.harness.runtime import Runtime
extension = arithmetic()
assert isinstance(extension, Extension)
assert asyncio.run(extension.tools[0].handler(
    AddArguments(2, 3), session_id="session", call_id="add"
)) == 5
assert duraagent.__file__ is None
assert duraagent.harness.__file__ is None
assert duraagent.harness.extensions.__file__ is None
assert find_spec("duraagent.services") is None
assert find_spec("duraagent.clients") is None
assert find_spec("aiohttp") is None
""",
    )
    run(
        "uv",
        "pip",
        "uninstall",
        "--python",
        str(environment),
        "duraagent-harness-extensions-arithmetic",
        cwd=environment.parent,
    )
    inspect(
        environment,
        """
from importlib.metadata import distribution, PackageNotFoundError
from duraagent.harness.extensions.api import Extension, ExtensionRegistry
from duraagent.harness.runtime import Runtime
assert callable(ExtensionRegistry)
try:
    distribution("duraagent-harness-extensions-arithmetic")
except PackageNotFoundError:
    pass
else:
    raise AssertionError("Extension distribution was not removed")
assert distribution("duraagent-harness")
""",
    )


@pytest.mark.spec("ARC-004", "ARC-005")
def test_builtin_installs_without_service_and_can_be_removed_independently(wheels, environment):
    """Given the builtin wheel, when installed and removed, then Harness stays independent."""
    install(environment, wheels, "duraagent-harness-extensions-builtin")
    inspect(
        environment,
        """
from importlib.util import find_spec
from duraagent.harness.extensions.builtin import builtin
extension = builtin()
assert any(tool.definition.name == "inquire" for tool in extension.tools)
assert find_spec("duraagent.services") is None
assert find_spec("duraagent.clients") is None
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
