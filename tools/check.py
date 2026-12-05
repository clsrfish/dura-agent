"""Unified verification entrypoint for local development and AI agents.

Silent on success (exit 0). On failure, prints the failing step output and a
concrete command to reproduce or fix it.
"""

import argparse
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "packages" / "duraagent-clients-web"
PYTHON_TARGETS = ("packages", "tests", "examples", "tools")


@dataclass(frozen=True)
class Step:
    name: str
    command: tuple[str, ...]
    cwd: Path = ROOT
    hint: str | None = None


def build_steps(profile: str, *, jobs: int = 4) -> tuple[Step, ...]:
    ruff_format = Step(
        name="ruff-format",
        command=(sys.executable, "-m", "ruff", "format", "--check", *PYTHON_TARGETS),
        hint=f"Run: uv run --no-sync ruff format {' '.join(PYTHON_TARGETS)}",
    )
    ruff_check = Step(
        name="ruff-check",
        command=(sys.executable, "-m", "ruff", "check", *PYTHON_TARGETS),
        hint=f"Run: uv run --no-sync ruff check --fix {' '.join(PYTHON_TARGETS)}",
    )
    pyright = Step(
        name="pyright",
        command=(sys.executable, "-m", "pyright"),
        hint="Run: uv run --no-sync pyright",
    )
    web_typecheck = Step(
        name="web-typecheck",
        command=("pnpm", "--dir", str(WEB_DIR), "run", "typecheck"),
        hint="Run: pnpm --dir packages/duraagent-clients-web run typecheck",
    )
    web_test = Step(
        name="web-test",
        command=("pnpm", "--dir", str(WEB_DIR), "test"),
        hint="Run: pnpm --dir packages/duraagent-clients-web test",
    )
    web_build = Step(
        name="web-build",
        command=("pnpm", "--dir", str(WEB_DIR), "run", "build"),
        hint="Run: pnpm --dir packages/duraagent-clients-web run build",
    )
    py_unittests = Step(
        name="pytest-unittests",
        command=(
            sys.executable,
            str(ROOT / "tools" / "test_projects.py"),
            "--kind",
            "unittests",
            "-j",
            str(jobs),
        ),
        hint="Run: uv run --no-sync python tools/test_projects.py --kind unittests",
    )
    py_all_tests = Step(
        name="pytest-all",
        command=(
            sys.executable,
            str(ROOT / "tools" / "test_projects.py"),
            "-j",
            str(jobs),
        ),
        hint="Run: uv run --no-sync python tools/test_projects.py",
    )

    profiles: dict[str, tuple[Step, ...]] = {
        "lint": (ruff_format, ruff_check, pyright, web_typecheck),
        "web": (web_typecheck, web_test, web_build),
        "fast": (ruff_format, ruff_check, pyright, web_typecheck, web_test, py_unittests),
        "all": (ruff_format, ruff_check, pyright, web_typecheck, web_test, web_build, py_all_tests),
    }
    if profile not in profiles:
        raise ValueError(f"Unknown profile: {profile!r}. Choose from {', '.join(profiles)}.")
    return profiles[profile]


def _default_runner(step: Step) -> tuple[int, str]:
    result = subprocess.run(
        step.command,
        cwd=step.cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    return result.returncode, result.stdout


def run_steps(
    steps: Sequence[Step],
    *,
    verbose: bool = False,
    runner: Callable[[Step], tuple[int, str]] = _default_runner,
) -> int:
    for step in steps:
        if verbose:
            print(f"[check] {step.name} ...", flush=True)
        code, output = runner(step)
        if code != 0:
            sys.stderr.write(f"FAILED: {step.name} (exit {code})\n")
            if output.strip():
                sys.stderr.write(output.rstrip() + "\n")
            if step.hint:
                sys.stderr.write(f"Action: {step.hint}\n")
            return code
    return 0


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run DuraAgent verification checks (silent on success; action guide on failure)."
        )
    )
    parser.add_argument(
        "profile",
        nargs="?",
        default="fast",
        choices=("lint", "web", "fast", "all"),
        help="Check profile to run (default: fast).",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=_positive_int,
        default=4,
        help="Parallel pytest project workers (default: 4).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print each step name as it runs.",
    )
    args = parser.parse_args(argv)
    steps = build_steps(args.profile, jobs=args.jobs)
    return run_steps(steps, verbose=args.verbose)


if __name__ == "__main__":
    raise SystemExit(main())
