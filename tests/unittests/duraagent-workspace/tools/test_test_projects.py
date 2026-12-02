import os
import subprocess
import sys

import pytest

from tests._support.paths import ROOT
from tools import test_projects


def project(root, kind, owner, *, fails=False):
    directory = root / "tests" / kind / owner
    directory.mkdir(parents=True)
    (directory / "pytest.ini").write_text(
        "[pytest]\ntestpaths = .\naddopts = --strict-markers --import-mode=importlib\n"
        f"markers =\n    {owner}: this project's own marker\n"
    )
    (directory / "conftest.py").write_text(
        f"import pytest\n@pytest.fixture\ndef selected():\n    return {owner!r}\n"
    )
    for name in ("left", "right"):
        nested = directory / name
        nested.mkdir()
        (nested / "test_same.py").write_text(
            "import os\nfrom pathlib import Path\nimport pytest\n"
            f"@pytest.mark.{owner}\n"
            "def test_configuration(selected, request, tmp_path):\n"
            f"    assert selected == {owner!r}\n"
            "    assert request.config.rootpath == Path(__file__).resolve().parents[1]\n"
            "    assert tmp_path.is_dir()\n"
            "    Path('pid').write_text(str(os.getpid()))\n"
            f"    assert {not fails!r}\n"
        )
    return directory


@pytest.mark.requirement("GOV-001")
def test_each_project_keeps_configuration_fixtures_and_process_identity(tmp_path, monkeypatch):
    """Given separate projects, when aggregated, then keep config, fixtures and processes local."""
    first = project(tmp_path, "unittests", "first")
    second = project(tmp_path, "integration", "second")
    (tmp_path / "tests" / "conftest.py").write_text(
        "raise AssertionError('Parent fixtures must not load into independent projects')\n"
    )
    monkeypatch.setattr(test_projects, "ROOT", tmp_path)
    assert test_projects.projects(tmp_path / "tests") == (first, second)
    assert test_projects.main(["--basetemp", str(tmp_path / "temporary"), "--", "-q"]) == 0
    pids = {int((directory / "pid").read_text()) for directory in (first, second)}
    assert len(pids) == 2 and os.getpid() not in pids
    assert (tmp_path / "temporary" / "unittests" / "first").is_dir()
    assert (tmp_path / "temporary" / "integration" / "second").is_dir()


@pytest.mark.requirement("GOV-001")
def test_kind_selection_does_not_collect_other_projects(tmp_path, monkeypatch):
    """Given a selected level, when running projects, then other levels are not collected."""
    first = project(tmp_path, "unittests", "first")
    second = project(tmp_path, "integration", "second", fails=True)
    monkeypatch.setattr(test_projects, "ROOT", tmp_path)
    assert test_projects.main(["--kind", "unittests"]) == 0
    assert (first / "pid").is_file()
    assert not (second / "pid").exists()


@pytest.mark.requirement("GOV-001")
def test_project_failure_propagates_after_remaining_projects_run(tmp_path, monkeypatch, capfd):
    """Given a failed project, when aggregating results, then run its peers and return failure."""
    first = project(tmp_path, "unittests", "first", fails=True)
    second = project(tmp_path, "integration", "second")
    monkeypatch.setattr(test_projects, "ROOT", tmp_path)
    assert test_projects.main([]) == 1
    assert all((directory / "pid").is_file() for directory in (first, second))
    output = capfd.readouterr().out
    assert "FAIL unittests/first (exit 1)" in output
    assert "PASS integration/second (exit 0)" in output


@pytest.mark.requirement("GOV-001")
def test_project_without_configuration_is_an_error(tmp_path, monkeypatch, capsys):
    """Given a project without config, when discovering it, then reject ambiguous collection."""
    first = project(tmp_path, "unittests", "first")
    (first.parent / "missing").mkdir()
    monkeypatch.setattr(test_projects, "ROOT", tmp_path)
    with pytest.raises(SystemExit) as caught:
        test_projects.main([])
    assert caught.value.code == 2
    assert "no pytest.ini" in capsys.readouterr().err
    assert not (first / "pid").exists()


@pytest.mark.requirement("GOV-001")
def test_unknown_or_empty_selection_is_an_error(tmp_path):
    """Given an unknown or empty level, when discovering projects, then fail explicitly."""
    with pytest.raises(ValueError, match="Unknown test kind"):
        test_projects.projects(tmp_path, "unknown")
    with pytest.raises(ValueError, match="No pytest projects"):
        test_projects.projects(tmp_path)


@pytest.mark.requirement("GOV-001")
def test_parallel_jobs_preserve_isolation_order_and_failure_propagation(
    tmp_path, monkeypatch, capsys
):
    """Given --jobs > 1, when running projects, then keep isolation, result order, and failures."""
    first = project(tmp_path, "unittests", "first", fails=True)
    second = project(tmp_path, "integration", "second")
    monkeypatch.setattr(test_projects, "ROOT", tmp_path)
    assert test_projects.main(["--jobs", "2", "--basetemp", str(tmp_path / "temporary")]) == 1
    pids = {int((directory / "pid").read_text()) for directory in (first, second)}
    assert len(pids) == 2 and os.getpid() not in pids
    output = capsys.readouterr().out
    assert output.index("=== unittests/first ===") < output.index("=== integration/second ===")
    assert "FAIL unittests/first (exit 1)" in output
    assert "PASS integration/second (exit 0)" in output


@pytest.mark.requirement("GOV-001")
def test_invalid_jobs_value_is_rejected(tmp_path, monkeypatch):
    """Given --jobs < 1, when parsing arguments, then exit with usage error."""
    project(tmp_path, "unittests", "first")
    monkeypatch.setattr(test_projects, "ROOT", tmp_path)
    with pytest.raises(SystemExit) as caught:
        test_projects.main(["--jobs", "0"])
    assert caught.value.code == 2


@pytest.mark.requirement("GOV-001")
def test_recursive_repository_collection_is_rejected():
    """Given root recursive pytest, when invoked, then require independent project execution."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "tests"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 4
    assert "independent pytest projects" in result.stderr
    assert "tools/test_projects.py" in result.stderr
