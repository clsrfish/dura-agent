"""Run each selected pytest project in its own interpreter and working directory."""

import argparse
import subprocess
import sys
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=KINDS, help="Run only this test level")
    parser.add_argument(
        "--basetemp", type=Path, help="Parent of distinct per-project pytest temporary directories"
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
    results = []
    for project in selected:
        identity = project.relative_to(ROOT / "tests").as_posix()
        command = [sys.executable, "-m", "pytest", *(pytest_args or ["-q"])]
        if args.basetemp is not None:
            directory = args.basetemp.resolve() / identity
            directory.parent.mkdir(parents=True, exist_ok=True)
            command.extend(("--basetemp", str(directory)))
        print(f"\n=== {identity} ===", flush=True)
        result = subprocess.run(command, cwd=project, check=False)
        results.append((identity, result.returncode))
    print("\n=== Project results ===", flush=True)
    for identity, code in results:
        print(f"{'PASS' if code == 0 else 'FAIL'} {identity} (exit {code})", flush=True)
    return int(any(code != 0 for _, code in results))


if __name__ == "__main__":
    raise SystemExit(main())
