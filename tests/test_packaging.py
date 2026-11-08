import os
import re
import subprocess
import sys
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
MEMBERS = {
    "duraagent-harness": ("duraagent/harness", set()),
    "duraagent-services-protocol": ("duraagent/services/protocol", set()),
    "duraagent-services": (
        "duraagent/services",
        {"duraagent-harness", "duraagent-services-protocol"},
    ),
    "duraagent-clients-cli": ("duraagent/clients/cli", {"duraagent-services-protocol"}),
    "duraagent-harness-extensions-arithmetic": (
        "duraagent/harness/extensions/arithmetic",
        {"duraagent-harness"},
    ),
}


def run(*arguments, cwd):
    result = subprocess.run(arguments, cwd=cwd, capture_output=True, text=True, timeout=180)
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
    assert set(result) == set(MEMBERS)
    constraints = run(
        "uv",
        "export",
        "--locked",
        "--all-packages",
        "--no-dev",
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


def install(environment, wheels, name):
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
        cwd=environment.parent,
    )


def inspect(environment, source):
    return run(str(environment), "-I", "-c", source, cwd=environment.parent)


def test_wheels_own_disjoint_files_and_declare_independent_dependencies(wheels):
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
            for requirement in requirements:
                match = re.match(r"[A-Za-z0-9._-]+", requirement)
                assert match, requirement
                dependency = match.group().lower().replace("_", "-").replace(".", "-")
                if dependency.startswith("duraagent-"):
                    dependencies.add(dependency)
                    assert ">=0.1.0" in requirement and "<0.2" in requirement
                assert "@" not in requirement, "Published dependencies must not use local paths"
            assert dependencies == expected_dependencies
            if name == "duraagent-services-protocol":
                assert not requirements
    assert "duraagent/harness/extensions/arithmetic/__init__.py" in owners
    assert "duraagent/harness/extensions/api/__init__.py" in owners


def test_protocol_and_cli_install_without_sdk_or_server(wheels, environment):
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
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
assert callable(create_app)
assert find_spec("litellm") is None
assert find_spec("duraagent.harness.extensions.arithmetic") is None
""",
    )
    run(str(environment), "-I", "-m", "duraagent.services", "--help", cwd=environment.parent)


def test_extension_installs_against_sdk_only_and_uninstalls_without_removing_sdk(
    wheels, environment
):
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
from duraagent.harness.extensions.arithmetic import AddArguments, approved_arithmetic
from duraagent.harness.runtime import Runtime
extension = approved_arithmetic()
assert isinstance(extension, Extension)
assert asyncio.run(extension.tools[0].handler(AddArguments(2, 3))) == 5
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
