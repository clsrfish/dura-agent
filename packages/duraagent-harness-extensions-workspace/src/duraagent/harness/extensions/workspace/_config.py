from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from duraagent.harness.extensions.api import Json

from ._sandbox import DEFAULT_SANDBOX_BACKEND


def _is_json_value(value: object) -> bool:
    if value is None or isinstance(value, str | bool | int | float):
        return not (isinstance(value, float) and not math.isfinite(value))
    if isinstance(value, list):
        return all(_is_json_value(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _is_json_value(v) for k, v in value.items())
    return False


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
    sandbox: str = DEFAULT_SANDBOX_BACKEND
    sandbox_allow_network: bool = False
    sandbox_options: dict[str, Json] = field(default_factory=dict)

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

        if not isinstance(self.sandbox, str) or not self.sandbox.strip() or "\0" in self.sandbox:
            raise ValueError("sandbox must be a non-empty string")
        if not isinstance(self.sandbox_allow_network, bool):
            raise ValueError("sandbox_allow_network must be a boolean")
        if not isinstance(self.sandbox_options, dict) or not all(
            isinstance(k, str) and _is_json_value(v) for k, v in self.sandbox_options.items()
        ):
            raise ValueError("sandbox_options must be a JSON object")

        object.__setattr__(self, "root", str(resolved_root))
        object.__setattr__(self, "default_timeout_seconds", default_timeout)
        object.__setattr__(self, "max_timeout_seconds", max_timeout)
        object.__setattr__(self, "sandbox", self.sandbox.strip())
        object.__setattr__(self, "sandbox_options", dict(self.sandbox_options))

    @property
    def root_path(self) -> Path:
        return Path(self.root)
