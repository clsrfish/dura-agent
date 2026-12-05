"""Tests for the unified tools/check.py verification runner."""

import pytest

from tools.check import Step, build_steps, run_steps


def test_build_steps_covers_expected_profiles():
    assert [s.name for s in build_steps("lint")] == [
        "ruff-format",
        "ruff-check",
        "pyright",
        "web-typecheck",
    ]
    assert [s.name for s in build_steps("web")] == [
        "web-typecheck",
        "web-test",
        "web-build",
    ]
    assert [s.name for s in build_steps("fast")] == [
        "ruff-format",
        "ruff-check",
        "pyright",
        "web-typecheck",
        "web-test",
        "pytest-unittests",
    ]
    assert [s.name for s in build_steps("all")] == [
        "ruff-format",
        "ruff-check",
        "pyright",
        "web-typecheck",
        "web-test",
        "web-build",
        "pytest-all",
    ]
    with pytest.raises(ValueError, match="Unknown profile"):
        build_steps("nonexistent")


def test_run_steps_is_silent_on_success(capsys):
    executed: list[str] = []

    def ok_runner(step: Step) -> tuple[int, str]:
        executed.append(step.name)
        return 0, "noisy tool output\n"

    code = run_steps(build_steps("web"), runner=ok_runner)
    captured = capsys.readouterr()
    assert code == 0
    assert executed == ["web-typecheck", "web-test", "web-build"]
    assert captured.out == ""
    assert captured.err == ""


def test_run_steps_stops_on_failure_with_action_guide(capsys):
    executed: list[str] = []

    def fail_second(step: Step) -> tuple[int, str]:
        executed.append(step.name)
        if step.name == "ruff-check":
            return 1, "F401 unused import\n"
        return 0, ""

    code = run_steps(build_steps("lint"), runner=fail_second)
    captured = capsys.readouterr()
    assert code == 1
    assert executed == ["ruff-format", "ruff-check"]
    assert "FAILED: ruff-check (exit 1)" in captured.err
    assert "F401 unused import" in captured.err
    assert "Action: Run: uv run --no-sync ruff check --fix" in captured.err
