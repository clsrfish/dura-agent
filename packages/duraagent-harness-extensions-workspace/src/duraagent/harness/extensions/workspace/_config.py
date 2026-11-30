from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path


def _positive_int(value: object, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a positive finite number")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return numeric


@dataclass(frozen=True, kw_only=True)
class WorkspaceConfig:
    root: str
    default_timeout_seconds: float | int = 30.0
    max_timeout_seconds: float | int = 300.0
    max_output_chars: int = 32_000
    max_file_bytes: int = 1_048_576
    max_results: int = 200
    shell_executable: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.root, str) or not self.root.strip() or "\0" in self.root:
            raise ValueError("Workspace root must be a non-empty directory path")
        resolved_root = Path(self.root).expanduser().resolve(strict=False)
        if not resolved_root.is_dir():
            raise ValueError(f"Workspace root does not exist or is not a directory: {self.root!r}")

        default_timeout = _positive_float(self.default_timeout_seconds, "default_timeout_seconds")
        max_timeout = _positive_float(self.max_timeout_seconds, "max_timeout_seconds")
        if default_timeout > max_timeout:
            raise ValueError("default_timeout_seconds must not exceed max_timeout_seconds")

        _positive_int(self.max_output_chars, "max_output_chars")
        _positive_int(self.max_file_bytes, "max_file_bytes")
        _positive_int(self.max_results, "max_results")

        if self.shell_executable is not None and (
            not isinstance(self.shell_executable, str)
            or not self.shell_executable.strip()
            or "\0" in self.shell_executable
        ):
            raise ValueError("shell_executable must be a non-empty string or null")

        object.__setattr__(self, "root", str(resolved_root))
        object.__setattr__(self, "default_timeout_seconds", default_timeout)
        object.__setattr__(self, "max_timeout_seconds", max_timeout)

    @property
    def root_path(self) -> Path:
        return Path(self.root)
