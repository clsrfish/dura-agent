from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

DEFAULT_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        "node_modules",
        ".venv",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
    }
)


def resolve_workspace_path(root: Path, raw_path: str, *, allow_empty: bool = False) -> Path:
    """Resolve raw_path within root, rejecting traversal and symlinks that escape root."""
    if not isinstance(raw_path, str) or "\0" in raw_path:
        raise ValueError("Invalid workspace path")
    stripped = raw_path.strip()
    if not stripped:
        if allow_empty:
            return root
        raise ValueError("Path must not be empty")
    candidate = Path(stripped)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve(strict=False)
    if not resolved.is_relative_to(root):
        raise ValueError(f"Path escapes workspace root: {raw_path!r}")
    return resolved


def relative_display(root: Path, path: Path) -> str:
    rel = path.relative_to(root).as_posix()
    return rel or "."


def walk_workspace_files(
    root: Path, base: Path, *, ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS
) -> Iterator[Path]:
    """Yield regular files under base whose resolved paths stay within root."""
    for current, dirnames, filenames in os.walk(base, followlinks=False):
        current_path = Path(current)
        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            if dirname in ignored_dirs:
                continue
            dir_path = current_path / dirname
            if dir_path.is_symlink():
                continue
            if dir_path.resolve(strict=False).is_relative_to(root):
                kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            file_path = current_path / filename
            try:
                resolved = file_path.resolve(strict=True)
            except OSError:
                continue
            if not resolved.is_relative_to(root):
                continue
            if not resolved.is_file():
                continue
            yield file_path
