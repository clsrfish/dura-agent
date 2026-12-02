from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import math
import os
import re
import signal
from dataclasses import dataclass
from pathlib import Path

from duraagent.harness.extensions.api import BoundTool, Json, ToolContext, ToolDefinition

from ._config import WorkspaceConfig
from ._paths import (
    DEFAULT_IGNORED_DIRS,
    relative_display,
    resolve_workspace_path,
    walk_workspace_files,
)
from ._truncation import truncate_text

READ_ONLY_TOOL_NAMES: tuple[str, ...] = ("read_file", "glob_files", "grep_text")
WRITE_TOOL_NAMES: tuple[str, ...] = ("write_file", "edit_file", "run_shell")
WORKSPACE_TOOL_NAMES: tuple[str, ...] = (
    "read_file",
    "write_file",
    "edit_file",
    "glob_files",
    "grep_text",
    "run_shell",
)

_KILL_GRACE_SECONDS = 0.5


@dataclass(frozen=True)
class ReadFileArguments:
    path: str
    offset: int = 1
    limit: int = 200


@dataclass(frozen=True)
class WriteFileArguments:
    path: str
    content: str


@dataclass(frozen=True)
class EditFileArguments:
    path: str
    old_str: str
    new_str: str
    replace_all: bool = False


@dataclass(frozen=True)
class GlobFilesArguments:
    pattern: str
    path: str = "."
    max_results: int | None = None


@dataclass(frozen=True)
class GrepTextArguments:
    pattern: str
    path: str = "."
    glob: str | None = None
    case_sensitive: bool = True
    max_results: int | None = None


@dataclass(frozen=True)
class RunShellArguments:
    command: str
    cwd: str = "."
    timeout_seconds: float | int | None = None


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Translate a POSIX glob pattern with ** support into an anchored regex."""
    cleaned = pattern.strip()
    while cleaned.startswith("./"):
        cleaned = cleaned.removeprefix("./")
    cleaned = cleaned.lstrip("/")
    parts = cleaned.split("/")
    regex_parts: list[str] = []
    idx = 0
    while idx < len(parts):
        part = parts[idx]
        if part == "**":
            if idx == len(parts) - 1:
                regex_parts.append(".*")
            else:
                regex_parts.append("(?:.*/)?")
            idx += 1
            continue
        segment = fnmatch.translate(part)
        # fnmatch.translate wraps with (?s:...) and \z/\Z; extract the inner pattern.
        if segment.endswith((r"\z", r"\Z")):
            segment = segment[:-2]
        if segment.startswith("(?s:") and segment.endswith(")"):
            segment = segment[4:-1]
        if idx < len(parts) - 1:
            regex_parts.append(segment + "/")
        else:
            regex_parts.append(segment)
        idx += 1
    return re.compile(r"\A" + "".join(regex_parts) + r"\Z")


def _read_utf8_text(path: Path, max_file_bytes: int) -> str:
    size = path.stat().st_size
    if size > max_file_bytes:
        raise ValueError(f"File exceeds maximum allowed size ({size} > {max_file_bytes} bytes)")
    raw = path.read_bytes()
    if b"\x00" in raw:
        raise ValueError("File appears to be binary")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("File is not valid UTF-8 text") from error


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


def build_workspace_tools(config: WorkspaceConfig) -> tuple[BoundTool, ...]:
    root = config.root_path
    binding: dict[str, Json] = {"root": config.root}

    async def read_file(arguments: ReadFileArguments, context: ToolContext) -> Json:
        if type(arguments.offset) is not int or arguments.offset < 1:
            raise ValueError("offset must be a positive integer")
        if type(arguments.limit) is not int or arguments.limit < 1:
            raise ValueError("limit must be a positive integer")
        target = resolve_workspace_path(root, arguments.path)
        if not target.exists():
            raise ValueError(f"File not found: {arguments.path!r}")
        if not target.is_file():
            raise ValueError(f"Path is not a regular file: {arguments.path!r}")
        text = _read_utf8_text(target, config.max_file_bytes)
        lines = text.splitlines()
        total_lines = len(lines)
        start_index = arguments.offset - 1
        end_index = start_index + arguments.limit
        selected = lines[start_index:end_index]
        numbered = "\n".join(
            f"{arguments.offset + idx}: {line}" for idx, line in enumerate(selected)
        )
        content, char_truncated = truncate_text(numbered, config.max_output_chars)
        return {
            "path": relative_display(root, target),
            "offset": arguments.offset,
            "lines_returned": len(selected),
            "total_lines": total_lines,
            "truncated": char_truncated or end_index < total_lines,
            "content": content,
        }

    async def write_file(arguments: WriteFileArguments, context: ToolContext) -> Json:
        target = resolve_workspace_path(root, arguments.path)
        if target.exists() and target.is_dir():
            raise ValueError(f"Cannot write to a directory: {arguments.path!r}")
        created = not target.exists()
        target.parent.mkdir(parents=True, exist_ok=True)
        # Re-verify confinement after creating parent directories.
        if not target.resolve(strict=False).is_relative_to(root):
            raise ValueError(f"Path escapes workspace root: {arguments.path!r}")
        data = arguments.content.encode("utf-8")
        target.write_bytes(data)
        return {
            "path": relative_display(root, target),
            "bytes_written": len(data),
            "created": created,
        }

    async def edit_file(arguments: EditFileArguments, context: ToolContext) -> Json:
        if not arguments.old_str:
            raise ValueError("old_str must not be empty")
        target = resolve_workspace_path(root, arguments.path)
        if not target.exists():
            raise ValueError(f"File not found: {arguments.path!r}")
        if not target.is_file():
            raise ValueError(f"Path is not a regular file: {arguments.path!r}")
        text = _read_utf8_text(target, config.max_file_bytes)
        count = text.count(arguments.old_str)
        if count == 0:
            raise ValueError("old_str not found in file")
        if count > 1 and not arguments.replace_all:
            raise ValueError(
                f"old_str matched {count} times; provide more context or set replace_all=true"
            )
        if arguments.replace_all:
            updated = text.replace(arguments.old_str, arguments.new_str)
            replacements = count
        else:
            updated = text.replace(arguments.old_str, arguments.new_str, 1)
            replacements = 1
        target.write_bytes(updated.encode("utf-8"))
        return {
            "path": relative_display(root, target),
            "replacements": replacements,
        }

    async def glob_files(arguments: GlobFilesArguments, context: ToolContext) -> Json:
        if not arguments.pattern.strip():
            raise ValueError("pattern must not be empty")
        cap = config.max_results
        if arguments.max_results is not None:
            if type(arguments.max_results) is not int or arguments.max_results < 1:
                raise ValueError("max_results must be a positive integer")
            cap = min(arguments.max_results, config.max_results)
        base = resolve_workspace_path(root, arguments.path, allow_empty=True)
        if not base.exists() or not base.is_dir():
            raise ValueError(f"Directory not found: {arguments.path!r}")
        matcher = _glob_to_regex(arguments.pattern)
        ignored = frozenset(
            name for name in DEFAULT_IGNORED_DIRS if name not in arguments.pattern.split("/")
        )
        matched: list[str] = []
        for file_path in walk_workspace_files(root, base, ignored_dirs=ignored):
            rel = file_path.relative_to(base).as_posix()
            if matcher.match(rel):
                matched.append(relative_display(root, file_path))
        matched.sort()
        truncated = len(matched) > cap
        matches: list[Json] = list(matched[:cap])
        return {
            "path": relative_display(root, base),
            "pattern": arguments.pattern,
            "matches": matches,
            "truncated": truncated,
        }

    async def grep_text(arguments: GrepTextArguments, context: ToolContext) -> Json:
        if not arguments.pattern:
            raise ValueError("pattern must not be empty")
        flags = 0 if arguments.case_sensitive else re.IGNORECASE
        try:
            regex = re.compile(arguments.pattern, flags)
        except re.error as error:
            raise ValueError(f"Invalid regular expression: {error}") from error
        cap = config.max_results
        if arguments.max_results is not None:
            if type(arguments.max_results) is not int or arguments.max_results < 1:
                raise ValueError("max_results must be a positive integer")
            cap = min(arguments.max_results, config.max_results)
        target = resolve_workspace_path(root, arguments.path, allow_empty=True)
        if not target.exists():
            raise ValueError(f"Path not found: {arguments.path!r}")
        glob_matcher = _glob_to_regex(arguments.glob) if arguments.glob else None

        if target.is_file():
            candidates = [target]
            base = target.parent
        else:
            candidates = sorted(
                walk_workspace_files(root, target),
                key=lambda item: item.relative_to(root).as_posix(),
            )
            base = target

        matches: list[Json] = []
        truncated = False
        for file_path in candidates:
            if glob_matcher is not None:
                rel_to_base = file_path.relative_to(base).as_posix()
                if not (glob_matcher.match(rel_to_base) or glob_matcher.match(file_path.name)):
                    continue
            try:
                text = _read_utf8_text(file_path, config.max_file_bytes)
            except OSError, ValueError:
                continue
            rel_display = relative_display(root, file_path)
            for lineno, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    if len(matches) >= cap:
                        truncated = True
                        break
                    line_text, _ = truncate_text(line, min(config.max_output_chars, 2_000))
                    matches.append({"path": rel_display, "line": lineno, "text": line_text})
            if truncated:
                break
        return {
            "pattern": arguments.pattern,
            "matches": matches,
            "truncated": truncated,
        }

    async def run_shell(arguments: RunShellArguments, context: ToolContext) -> Json:
        if not arguments.command.strip():
            raise ValueError("command must not be empty")
        workdir = resolve_workspace_path(root, arguments.cwd, allow_empty=True)
        if not workdir.exists() or not workdir.is_dir():
            raise ValueError(f"Working directory not found: {arguments.cwd!r}")
        if arguments.timeout_seconds is None:
            timeout = float(config.default_timeout_seconds)
        else:
            if isinstance(arguments.timeout_seconds, bool) or not isinstance(
                arguments.timeout_seconds, int | float
            ):
                raise ValueError("timeout_seconds must be a positive finite number")
            timeout = float(arguments.timeout_seconds)
            if not math.isfinite(timeout) or timeout <= 0:
                raise ValueError("timeout_seconds must be a positive finite number")
            if timeout > float(config.max_timeout_seconds):
                raise ValueError(
                    f"timeout_seconds exceeds max_timeout_seconds ({config.max_timeout_seconds})"
                )

        if context.is_cancelled:
            raise asyncio.CancelledError("Tool call cancelled")

        proc = await asyncio.create_subprocess_shell(
            arguments.command,
            cwd=str(workdir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            executable=config.shell_executable,
            start_new_session=(os.name == "posix"),
        )
        communicate_task = asyncio.create_task(proc.communicate())
        cancel_task = asyncio.create_task(context.cancelled.wait())
        timed_out = False
        stdout_bytes = b""
        stderr_bytes = b""
        try:
            done, _ = await asyncio.wait(
                (communicate_task, cancel_task),
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_task in done or context.is_cancelled:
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

        stdout_raw = stdout_bytes.decode("utf-8", errors="replace")
        stderr_raw = stderr_bytes.decode("utf-8", errors="replace")
        stdout_text, out_truncated = truncate_text(stdout_raw, config.max_output_chars)
        stderr_budget = max(1, config.max_output_chars - len(stdout_text))
        stderr_text, err_truncated = truncate_text(stderr_raw, stderr_budget)
        return {
            "command": arguments.command,
            "cwd": relative_display(root, workdir),
            "exit_code": None if timed_out else proc.returncode,
            "timed_out": timed_out,
            "stdout": stdout_text,
            "stderr": stderr_text,
            "truncated": out_truncated or err_truncated,
        }

    return (
        BoundTool(
            definition=ToolDefinition(
                name="read_file",
                description=(
                    "Read UTF-8 text from a file within the workspace root with 1-based line "
                    "numbers and optional offset/limit."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "offset": {"type": "integer", "minimum": 1},
                        "limit": {"type": "integer", "minimum": 1},
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
                binding=binding,
            ),
            arguments_type=ReadFileArguments,
            handler=read_file,
        ),
        BoundTool(
            definition=ToolDefinition(
                name="write_file",
                description=(
                    "Create or overwrite a UTF-8 file within the workspace root, creating parent "
                    "directories if needed."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                    "additionalProperties": False,
                },
                binding=binding,
            ),
            arguments_type=WriteFileArguments,
            handler=write_file,
        ),
        BoundTool(
            definition=ToolDefinition(
                name="edit_file",
                description=(
                    "Replace old_str with new_str in an existing UTF-8 file within the workspace "
                    "root. Fails if 0 matches or >1 matches unless replace_all is true."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_str": {"type": "string"},
                        "new_str": {"type": "string"},
                        "replace_all": {"type": "boolean"},
                    },
                    "required": ["path", "old_str", "new_str"],
                    "additionalProperties": False,
                },
                binding=binding,
            ),
            arguments_type=EditFileArguments,
            handler=edit_file,
        ),
        BoundTool(
            definition=ToolDefinition(
                name="glob_files",
                description="Find files under the workspace root matching a POSIX glob pattern.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "path": {"type": "string"},
                        "max_results": {"type": "integer", "minimum": 1},
                    },
                    "required": ["pattern"],
                    "additionalProperties": False,
                },
                binding=binding,
            ),
            arguments_type=GlobFilesArguments,
            handler=glob_files,
        ),
        BoundTool(
            definition=ToolDefinition(
                name="grep_text",
                description=(
                    "Search UTF-8 files under the workspace root for lines matching a regular "
                    "expression."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "path": {"type": "string"},
                        "glob": {"type": "string"},
                        "case_sensitive": {"type": "boolean"},
                        "max_results": {"type": "integer", "minimum": 1},
                    },
                    "required": ["pattern"],
                    "additionalProperties": False,
                },
                binding=binding,
            ),
            arguments_type=GrepTextArguments,
            handler=grep_text,
        ),
        BoundTool(
            definition=ToolDefinition(
                name="run_shell",
                description=(
                    "Run a shell command with cwd confined to the workspace root, bounded by "
                    "timeout and cancellation."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "cwd": {"type": "string"},
                        "timeout_seconds": {"type": "number", "exclusiveMinimum": 0},
                    },
                    "required": ["command"],
                    "additionalProperties": False,
                },
                binding=binding,
            ),
            arguments_type=RunShellArguments,
            handler=run_shell,
        ),
    )
