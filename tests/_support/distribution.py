import subprocess
import sys
from email.parser import BytesParser
from zipfile import ZipFile

import pytest

from tests._support.paths import ROOT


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
        "--python",
        sys.executable,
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
