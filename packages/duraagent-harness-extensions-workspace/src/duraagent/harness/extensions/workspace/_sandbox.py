"""Pluggable shell execution sandbox backends for the workspace extension."""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import importlib.metadata
import logging
import os
import shutil
import signal
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, cast, runtime_checkable

from duraagent.harness.extensions.api import Json

logger = logging.getLogger(__name__)

SANDBOX_BACKEND_ENTRY_POINT_GROUP = "duraagent.sandbox_backends"
DEFAULT_SANDBOX_BACKEND = "local"
_KILL_GRACE_SECONDS = 0.5


@dataclass(frozen=True, kw_only=True)
class SandboxRequest:
    """Parameters for a single sandboxed shell command execution."""

    command: str
    workspace_root: Path
    workdir: Path
    timeout_seconds: float
    shell_executable: str | None = None
    allow_network: bool = False
    options: Mapping[str, Json] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class SandboxResult:
    """Outcome of executing a command inside a sandbox backend."""

    stdout: bytes
    stderr: bytes
    exit_code: int | None
    timed_out: bool


@runtime_checkable
class SandboxBackend(Protocol):
    """Protocol implemented by workspace shell execution backends."""

    @property
    def name(self) -> str: ...

    async def execute(
        self,
        request: SandboxRequest,
        *,
        cancelled: asyncio.Event,
    ) -> SandboxResult: ...


SandboxBackendFactory = Callable[[Mapping[str, Json]], SandboxBackend]


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            await proc.wait()
            return
        except OSError:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
    else:
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=_KILL_GRACE_SECONDS)
        return
    except TimeoutError:
        pass
    if proc.returncode is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            await proc.wait()
            return
        except OSError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
    else:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
    await proc.wait()


async def _run_process(
    proc: asyncio.subprocess.Process,
    *,
    timeout_seconds: float,
    cancelled: asyncio.Event,
) -> SandboxResult:
    communicate_task = asyncio.create_task(proc.communicate())
    cancel_task = asyncio.create_task(cancelled.wait())
    timed_out = False
    stdout_bytes = b""
    stderr_bytes = b""
    try:
        done, _ = await asyncio.wait(
            (communicate_task, cancel_task),
            timeout=timeout_seconds,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if cancel_task in done or cancelled.is_set():
            await _terminate_process(proc)
            communicate_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await communicate_task
            raise asyncio.CancelledError("Tool call cancelled")
        if communicate_task in done:
            stdout_bytes, stderr_bytes = communicate_task.result()
        else:
            timed_out = True
            await _terminate_process(proc)
            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    communicate_task, timeout=_KILL_GRACE_SECONDS
                )
            except TimeoutError, asyncio.CancelledError:
                communicate_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await communicate_task
    except asyncio.CancelledError:
        await _terminate_process(proc)
        if not communicate_task.done():
            communicate_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await communicate_task
        raise
    finally:
        if not cancel_task.done():
            cancel_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await cancel_task

    return SandboxResult(
        stdout=stdout_bytes,
        stderr=stderr_bytes,
        exit_code=None if timed_out else proc.returncode,
        timed_out=timed_out,
    )


class LocalSandboxBackend:
    """Default unsandboxed local subprocess execution backend."""

    name = "local"

    async def execute(
        self,
        request: SandboxRequest,
        *,
        cancelled: asyncio.Event,
    ) -> SandboxResult:
        if cancelled.is_set():
            raise asyncio.CancelledError("Tool call cancelled")
        proc = await asyncio.create_subprocess_shell(
            request.command,
            cwd=str(request.workdir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            executable=request.shell_executable,
            start_new_session=(os.name == "posix"),
        )
        return await _run_process(
            proc,
            timeout_seconds=request.timeout_seconds,
            cancelled=cancelled,
        )


def _sbpl_quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _build_seatbelt_profile(request: SandboxRequest) -> str:
    writable_subpaths: list[str] = []
    seen: set[str] = set()
    candidates = [
        request.workspace_root,
        request.workspace_root.resolve(strict=False),
        Path(tempfile.gettempdir()),
        Path(tempfile.gettempdir()).resolve(strict=False),
        Path("/tmp"),
        Path("/private/tmp"),
    ]
    for candidate in candidates:
        text = str(candidate)
        if text not in seen:
            seen.add(text)
            writable_subpaths.append(text)

    rules = [
        "(version 1)",
        "(allow default)",
        "(deny file-write*)",
        (
            '(allow file-write* (literal "/dev/null") (literal "/dev/stdout") '
            '(literal "/dev/stderr") (literal "/dev/tty"))'
        ),
    ]
    for path_text in writable_subpaths:
        rules.append(f"(allow file-write* (subpath {_sbpl_quote(path_text)}))")
    if not request.allow_network:
        rules.append("(deny network-outbound)")
        rules.append("(deny network-inbound)")
    return "\n".join(rules)


class MacOSSandboxBackend:
    """macOS Seatbelt (sandbox-exec) backend confining writes to the workspace and temp dirs."""

    name = "macos-sandbox"

    def __init__(self, *, executable: str | None = None) -> None:
        self._executable = executable or shutil.which("sandbox-exec") or "/usr/bin/sandbox-exec"

    async def execute(
        self,
        request: SandboxRequest,
        *,
        cancelled: asyncio.Event,
    ) -> SandboxResult:
        if cancelled.is_set():
            raise asyncio.CancelledError("Tool call cancelled")
        if sys.platform != "darwin" or not Path(self._executable).exists():
            raise RuntimeError("macos-sandbox backend requires macOS with /usr/bin/sandbox-exec")
        shell = request.shell_executable or "/bin/sh"
        profile = _build_seatbelt_profile(request)
        proc = await asyncio.create_subprocess_exec(
            self._executable,
            "-p",
            profile,
            shell,
            "-c",
            request.command,
            cwd=str(request.workdir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        return await _run_process(
            proc,
            timeout_seconds=request.timeout_seconds,
            cancelled=cancelled,
        )


class BwrapSandboxBackend:
    """Linux bubblewrap (bwrap) backend confining writes to the workspace root."""

    name = "bwrap"

    def __init__(self, *, executable: str | None = None) -> None:
        self._executable = executable or shutil.which("bwrap") or "bwrap"

    async def execute(
        self,
        request: SandboxRequest,
        *,
        cancelled: asyncio.Event,
    ) -> SandboxResult:
        if cancelled.is_set():
            raise asyncio.CancelledError("Tool call cancelled")
        if shutil.which(self._executable) is None and not Path(self._executable).exists():
            raise RuntimeError("bwrap sandbox backend requires bubblewrap (bwrap) on PATH")
        shell = request.shell_executable or "/bin/sh"
        ws_root = str(request.workspace_root.resolve(strict=False))
        args = [
            self._executable,
            "--ro-bind",
            "/",
            "/",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
            "--bind",
            ws_root,
            ws_root,
            "--chdir",
            str(request.workdir.resolve(strict=False)),
            "--die-with-parent",
        ]
        if not request.allow_network:
            args.append("--unshare-net")
        args.extend([shell, "-c", request.command])
        proc = await asyncio.create_subprocess_exec(
            *args,
            cwd=str(request.workdir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        return await _run_process(
            proc,
            timeout_seconds=request.timeout_seconds,
            cancelled=cancelled,
        )


def _local_factory(_options: Mapping[str, Json]) -> SandboxBackend:
    return LocalSandboxBackend()


def _macos_factory(_options: Mapping[str, Json]) -> SandboxBackend:
    return MacOSSandboxBackend()


def _bwrap_factory(_options: Mapping[str, Json]) -> SandboxBackend:
    return BwrapSandboxBackend()


def _auto_factory(_options: Mapping[str, Json]) -> SandboxBackend:
    if sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").exists():
        return MacOSSandboxBackend()
    if sys.platform.startswith("linux") and shutil.which("bwrap") is not None:
        return BwrapSandboxBackend()
    return LocalSandboxBackend()


_BUILTIN_SANDBOX_BACKENDS: dict[str, SandboxBackendFactory] = {
    "local": _local_factory,
    "macos-sandbox": _macos_factory,
    "bwrap": _bwrap_factory,
    "auto": _auto_factory,
}


def discover_sandbox_backends() -> dict[str, SandboxBackendFactory]:
    """Return built-in plus installed ``duraagent.sandbox_backends`` entry-point factories."""
    backends: dict[str, SandboxBackendFactory] = dict(_BUILTIN_SANDBOX_BACKENDS)
    eps = importlib.metadata.entry_points().select(group=SANDBOX_BACKEND_ENTRY_POINT_GROUP)
    for ep in eps:
        try:
            loaded = ep.load()
        except Exception as exc:
            logger.warning("Failed to load sandbox backend entry point %r: %s", ep.name, exc)
            continue
        if callable(loaded):
            backends[ep.name] = cast(SandboxBackendFactory, loaded)
        else:
            logger.warning("Sandbox backend entry point %r is not callable", ep.name)
    return backends


def _load_factory_from_spec(spec: str) -> SandboxBackendFactory:
    module_name, _, attr = spec.partition(":")
    if not module_name.strip() or not attr.strip():
        raise ValueError(f"Invalid sandbox backend spec {spec!r}; expected 'module:factory'")
    module = importlib.import_module(module_name.strip())
    factory = getattr(module, attr.strip(), None)
    if not callable(factory):
        raise ValueError(f"Sandbox backend {spec!r} is not callable")
    return cast(SandboxBackendFactory, factory)


def resolve_sandbox_backend(
    backend: str = DEFAULT_SANDBOX_BACKEND,
    *,
    options: Mapping[str, Json] | None = None,
    backends: Mapping[str, SandboxBackendFactory] | None = None,
) -> SandboxBackend:
    """Resolve and instantiate a SandboxBackend by registered name or ``module:factory``."""
    if not isinstance(backend, str) or not backend.strip():
        raise ValueError("sandbox backend name must be a non-empty string")
    name = backend.strip()
    catalog = dict(backends) if backends is not None else discover_sandbox_backends()
    if name in catalog:
        factory = catalog[name]
    elif ":" in name:
        factory = _load_factory_from_spec(name)
    else:
        available = ", ".join(sorted(catalog))
        raise ValueError(f"Unknown sandbox backend {name!r}; available backends: {available}")

    instance = factory(dict(options) if options is not None else {})
    if not isinstance(instance, SandboxBackend):
        raise TypeError(
            f"Sandbox backend factory for {name!r} must return a SandboxBackend, "
            f"got {type(instance).__name__}"
        )
    return instance
