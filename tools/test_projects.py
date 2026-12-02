"""Run each selected pytest project in its own interpreter and working directory."""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KINDS = ("unittests", "integration", "system", "acceptance")


def projects(root: Path, kind: str | None = None) -> tuple[Path, ...]:
    if kind is not None and kind not in KINDS:
        raise ValueError(f"Unknown test kind: {kind}")
    selected = []
    for name in (kind,) if kind else KINDS:
        directory = root / name
        if not directory.exists():
            continue
        for project in sorted(directory.iterdir()):
            if not project.is_dir() or project.name.startswith((".", "_")):
                continue
            if not (project / "pytest.ini").is_file():
                raise ValueError(f"Test project has no pytest.ini: {project}")
            selected.append(project)
    if not selected:
        raise ValueError(f"No pytest projects found in {root} for {kind or 'all kinds'}")
    return tuple(selected)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def _run_project(
    project: Path,
    pytest_args: list[str],
    basetemp: Path | None,
    *,
    capture: bool,
) -> tuple[str, int, str]:
    identity = project.relative_to(ROOT / "tests").as_posix()
    command = [sys.executable, "-m", "pytest", *(pytest_args or ["-q"])]
    if basetemp is not None:
        directory = basetemp.resolve() / identity
        directory.parent.mkdir(parents=True, exist_ok=True)
        command.extend(("--basetemp", str(directory)))
    if not capture:
        print(f"\n=== {identity} ===", flush=True)
        result = subprocess.run(command, cwd=project, check=False)
        return identity, result.returncode, ""
    result = subprocess.run(
        command,
        cwd=project,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    return identity, result.returncode, result.stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=KINDS, help="Run only this test level")
    parser.add_argument(
        "--basetemp", type=Path, help="Parent of distinct per-project pytest temporary directories"
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=_positive_int,
        default=1,
        help="Maximum number of pytest projects to run in parallel (default: 1)",
    )
    parser.add_argument(
        "pytest_args", nargs=argparse.REMAINDER, help="Common pytest options after -- (default: -q)"
    )
    args = parser.parse_args(argv)
    try:
        selected = projects(ROOT / "tests", args.kind)
    except ValueError as error:
        parser.error(str(error))
    pytest_args = args.pytest_args
    if pytest_args[:1] == ["--"]:
        pytest_args = pytest_args[1:]
    results: list[tuple[str, int]] = []
    if args.jobs == 1 or len(selected) <= 1:
        for project in selected:
            identity, code, _ = _run_project(project, pytest_args, args.basetemp, capture=False)
            results.append((identity, code))
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            futures = [
                executor.submit(_run_project, project, pytest_args, args.basetemp, capture=True)
                for project in selected
            ]
            for future in futures:
                identity, code, output = future.result()
                print(f"\n=== {identity} ===", flush=True)
                if output:
                    print(output, end="" if output.endswith("\n") else "\n", flush=True)
                results.append((identity, code))
    print("\n=== Project results ===", flush=True)
    for identity, code in results:
        print(f"{'PASS' if code == 0 else 'FAIL'} {identity} (exit {code})", flush=True)
    return int(any(code != 0 for _, code in results))


if __name__ == "__main__":
    raise SystemExit(main())
