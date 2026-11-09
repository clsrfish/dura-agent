"""Acceptance of the Web client shell as an independently installed distribution."""

import os
import subprocess
import sys
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "packages" / "duraagent-clients-web"


def run(*arguments, cwd):
    result = subprocess.run(arguments, cwd=cwd, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_web_shell_builds_and_installs_without_other_workspace_packages(tmp_path):
    output = tmp_path / "dist"
    run(
        "uv",
        "build",
        str(PACKAGE),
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
            "duraagent/clients/web/py.typed",
        }
        metadata_path = next(name for name in names if name.endswith("/METADATA"))
        metadata = BytesParser().parsebytes(wheel.read(metadata_path))
        assert metadata["Name"] == "duraagent-clients-web"
        assert metadata["Requires-Python"] == ">=3.12"
        assert not metadata.get_all("Requires-Dist", [])
        assert not any(name.endswith("/entry_points.txt") for name in names)

    environment = tmp_path / "venv"
    run("uv", "venv", "--python", sys.executable, str(environment), cwd=tmp_path)
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run(
        "uv",
        "pip",
        "install",
        "--python",
        str(python),
        "--offline",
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
import duraagent
import duraagent.clients
import duraagent.clients.web

assert duraagent.__file__ is None
assert duraagent.clients.__file__ is None
assert duraagent.clients.web.__file__ is not None
assert {item.metadata["Name"] for item in distributions()} == {"duraagent-clients-web"}
assert find_spec("duraagent.harness") is None
assert find_spec("duraagent.services") is None
assert find_spec("duraagent.clients.cli") is None
assert find_spec("duraagent.clients.web.__main__") is None
assert not any(not name.startswith("_") for name in vars(duraagent.clients.web))
""",
        cwd=tmp_path,
    )
