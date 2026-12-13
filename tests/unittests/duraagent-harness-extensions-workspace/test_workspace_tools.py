"""Unit tests for the local workspace tools extension contracts."""

from __future__ import annotations

import asyncio
import os
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from duraagent.harness.domain import (
    CallOrigin,
    CallStartedEvent,
    ModelCallRequestEvent,
    ModelResultEvent,
    ModelToolCall,
    Session,
    SessionCreatedEvent,
    ToolCallRequestEvent,
    ToolResponse,
)
from duraagent.harness.extensions.api import ExtensionRegistry, ToolContext
from duraagent.harness.extensions.workspace import (
    WORKSPACE_TOOL_NAMES,
    EditFileArguments,
    GlobFilesArguments,
    GrepTextArguments,
    OutputTruncationInterceptor,
    ReadFileArguments,
    RunShellArguments,
    WorkspaceConfig,
    WriteFileArguments,
    register,
    workspace,
)
from duraagent.harness.runtime import Continue, ExecutionPoint
from tests._support.spec import spec


def _tool_map(root: Path, **kwargs: Any) -> dict[str, Any]:
    ext = workspace(WorkspaceConfig(root=str(root), **kwargs))
    assert isinstance(ext.tools, tuple)
    return {tool.definition.name: tool for tool in ext.tools}


def _ctx(*, cancelled: asyncio.Event | None = None) -> ToolContext:
    return ToolContext(
        session_id="session-1",
        call_id="call-1",
        cancelled=cancelled or asyncio.Event(),
    )


@spec(
    given="valid and invalid workspace configs",
    when="validated",
    then="constraints hold",
)
def test_config_and_registry_validation(tmp_path):
    registry = ExtensionRegistry()
    spec = register(registry)
    configured = registry.configure(
        replace(
            spec,
            config={
                "root": str(tmp_path),
                "default_timeout_seconds": 5,
                "max_timeout_seconds": 20,
                "max_output_chars": 4096,
            },
        )
    )
    extension = registry.resolve(configured)
    assert isinstance(extension.tools, tuple)
    assert tuple(tool.definition.name for tool in extension.tools) == WORKSPACE_TOOL_NAMES
    assert extension.config["root"] == str(tmp_path.resolve())
    assert extension.config["default_timeout_seconds"] == 5.0

    missing = tmp_path / "does-not-exist"
    with pytest.raises(ValueError, match="does not exist"):
        WorkspaceConfig(root=str(missing))

    file_target = tmp_path / "file.txt"
    file_target.write_text("hi")
    with pytest.raises(ValueError, match="not a directory"):
        WorkspaceConfig(root=str(file_target))

    with pytest.raises(ValueError, match="must not exceed"):
        WorkspaceConfig(root=str(tmp_path), default_timeout_seconds=10, max_timeout_seconds=5)

    with pytest.raises(ValueError, match="positive integer"):
        WorkspaceConfig(root=str(tmp_path), max_output_chars=0)


@spec(
    given="workspace file tools",
    when="writing, reading, and editing",
    then="rules enforce",
)
async def test_read_write_and_edit_file(tmp_path):
    tools = _tool_map(tmp_path, max_file_bytes=256)

    write_result = await tools["write_file"].handler(
        WriteFileArguments(path="sub/hello.txt", content="alpha\nbeta\ngamma\nbeta\n"),
        _ctx(),
    )
    assert write_result == {"path": "sub/hello.txt", "bytes_written": 22, "created": True}

    read_result = await tools["read_file"].handler(
        ReadFileArguments(path="sub/hello.txt", offset=2, limit=2),
        _ctx(),
    )
    assert read_result == {
        "path": "sub/hello.txt",
        "offset": 2,
        "lines_returned": 2,
        "total_lines": 4,
        "truncated": True,
        "content": "2: beta\n3: gamma",
    }

    # Ambiguous edit fails cleanly when replace_all is False
    with pytest.raises(ValueError, match="matched 2 times"):
        await tools["edit_file"].handler(
            EditFileArguments(path="sub/hello.txt", old_str="beta", new_str="BETA"),
            _ctx(),
        )

    # Missing match fails cleanly
    with pytest.raises(ValueError, match="not found"):
        await tools["edit_file"].handler(
            EditFileArguments(path="sub/hello.txt", old_str="missing", new_str="x"),
            _ctx(),
        )

    # Unique replacement succeeds
    edit_one = await tools["edit_file"].handler(
        EditFileArguments(path="sub/hello.txt", old_str="gamma", new_str="GAMMA"),
        _ctx(),
    )
    assert edit_one == {"path": "sub/hello.txt", "replacements": 1}

    # replace_all replaces every occurrence
    edit_all = await tools["edit_file"].handler(
        EditFileArguments(path="sub/hello.txt", old_str="beta", new_str="BETA", replace_all=True),
        _ctx(),
    )
    assert edit_all == {"path": "sub/hello.txt", "replacements": 2}
    assert (tmp_path / "sub/hello.txt").read_text() == "alpha\nBETA\nGAMMA\nBETA\n"

    # Binary and oversized files are rejected
    (tmp_path / "bin.dat").write_bytes(b"\x00\x01\x02")
    with pytest.raises(ValueError, match="binary"):
        await tools["read_file"].handler(ReadFileArguments(path="bin.dat"), _ctx())

    (tmp_path / "big.txt").write_text("x" * 300)
    with pytest.raises(ValueError, match="maximum allowed size"):
        await tools["read_file"].handler(ReadFileArguments(path="big.txt"), _ctx())


@spec(
    given="workspace files",
    when="globbing and grepping",
    then="filters and limits apply",
)
async def test_glob_and_grep_respect_filters_limits_and_ignored_dirs(tmp_path):
    (tmp_path / "top.py").write_text("def hello():\n    return 'world'\n")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/mod.py").write_text("HELLO = 1\n")
    (tmp_path / "pkg/notes.md").write_text("hello markdown\n")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git/config").write_text("hello git\n")
    (tmp_path / "pkg/blob.bin").write_bytes(b"hello\x00binary")

    tools = _tool_map(tmp_path, max_results=50)

    glob_res = await tools["glob_files"].handler(GlobFilesArguments(pattern="**/*.py"), _ctx())
    assert glob_res == {
        "path": ".",
        "pattern": "**/*.py",
        "matches": ["pkg/mod.py", "top.py"],
        "truncated": False,
    }

    glob_capped = await tools["glob_files"].handler(
        GlobFilesArguments(pattern="**/*", max_results=2), _ctx()
    )
    assert len(glob_capped["matches"]) == 2
    assert glob_capped["truncated"] is True

    grep_res = await tools["grep_text"].handler(
        GrepTextArguments(pattern="hello", glob="*.py", case_sensitive=False),
        _ctx(),
    )
    assert grep_res == {
        "pattern": "hello",
        "matches": [
            {"path": "pkg/mod.py", "line": 1, "text": "HELLO = 1"},
            {"path": "top.py", "line": 1, "text": "def hello():"},
        ],
        "truncated": False,
    }

    with pytest.raises(ValueError, match="Invalid regular expression"):
        await tools["grep_text"].handler(GrepTextArguments(pattern="[unclosed"), _ctx())


@spec(
    given="traversal or escaping symlinks",
    when="tools run",
    then="access outside fails",
)
async def test_workspace_confinement_rejects_traversal_and_escaping_symlinks(tmp_path):
    root = tmp_path / "workspace"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("top-secret")

    if os.name == "posix":
        (root / "escape_file").symlink_to(secret)
        (root / "escape_dir").symlink_to(outside)

    tools = _tool_map(root)

    for bad_path in ("../outside/secret.txt", str(secret)):
        with pytest.raises(ValueError, match="escapes workspace root"):
            await tools["read_file"].handler(ReadFileArguments(path=bad_path), _ctx())
        with pytest.raises(ValueError, match="escapes workspace root"):
            await tools["write_file"].handler(
                WriteFileArguments(path=bad_path, content="x"), _ctx()
            )
        with pytest.raises(ValueError, match="escapes workspace root"):
            await tools["edit_file"].handler(
                EditFileArguments(path=bad_path, old_str="top", new_str="x"), _ctx()
            )
        with pytest.raises(ValueError, match="escapes workspace root"):
            await tools["run_shell"].handler(
                RunShellArguments(command="echo hi", cwd=bad_path), _ctx()
            )

    if os.name == "posix":
        with pytest.raises(ValueError, match="escapes workspace root"):
            await tools["read_file"].handler(ReadFileArguments(path="escape_file"), _ctx())
        with pytest.raises(ValueError, match="escapes workspace root"):
            await tools["write_file"].handler(
                WriteFileArguments(path="escape_dir/new.txt", content="x"), _ctx()
            )
        # glob_files and grep_text must skip escaping symlinks rather than leaking outside files
        glob_res = await tools["glob_files"].handler(GlobFilesArguments(pattern="**/*"), _ctx())
        assert glob_res["matches"] == []
        grep_res = await tools["grep_text"].handler(GrepTextArguments(pattern="top-secret"), _ctx())
        assert grep_res["matches"] == []


@spec(
    given="shell commands",
    when="running",
    then="output truncation, timeout, and cancel work",
)
async def test_run_shell_output_timeout_and_cancellation(tmp_path):
    tools = _tool_map(
        tmp_path,
        default_timeout_seconds=5.0,
        max_timeout_seconds=10.0,
        max_output_chars=120,
    )
    py = sys.executable

    ok = await tools["run_shell"].handler(
        RunShellArguments(
            command=f"\"{py}\" -c \"import sys; print('out'); print('err', file=sys.stderr)\""
        ),
        _ctx(),
    )
    assert ok["exit_code"] == 0
    assert ok["timed_out"] is False
    assert ok["stdout"].strip() == "out"
    assert ok["stderr"].strip() == "err"
    assert ok["truncated"] is False

    # Large output is truncated
    large = await tools["run_shell"].handler(
        RunShellArguments(command=f'"{py}" -c "print(\'A\' * 500)"'),
        _ctx(),
    )
    assert large["truncated"] is True
    assert len(large["stdout"]) <= 120

    # Timeout terminates the command and marks timed_out=True
    timed = await tools["run_shell"].handler(
        RunShellArguments(command=f'"{py}" -c "import time; time.sleep(30)"', timeout_seconds=0.15),
        _ctx(),
    )
    assert timed["timed_out"] is True
    assert timed["exit_code"] is None

    # Exceeding max_timeout_seconds is rejected
    with pytest.raises(ValueError, match="max_timeout_seconds"):
        await tools["run_shell"].handler(
            RunShellArguments(command="echo hi", timeout_seconds=999), _ctx()
        )

    # Cancellation via ToolContext.cancelled terminates the process cleanly
    cancel_event = asyncio.Event()
    task = asyncio.create_task(
        tools["run_shell"].handler(
            RunShellArguments(
                command=f'"{py}" -c "import time; time.sleep(30)"', timeout_seconds=5
            ),
            _ctx(cancelled=cancel_event),
        )
    )
    await asyncio.sleep(0.1)
    cancel_event.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2.0)


def _session_with_tool_call(call_id: str, tool_name: str) -> Session:
    return Session(
        (
            SessionCreatedEvent(session_id="s1"),
            ModelCallRequestEvent(session_id="s1", call_id="m1"),
            CallStartedEvent(session_id="s1", call_id="m1"),
            ModelResultEvent(
                session_id="s1",
                call_id="m1",
                content="",
                tool_calls=(ModelToolCall(tool_call_id="tc1", name=tool_name, arguments={}),),
            ),
            ToolCallRequestEvent(
                session_id="s1",
                call_id=call_id,
                origin=CallOrigin(
                    call_id="m1",
                    status="completed",
                    point="result",
                    key="tc1",
                ),
                name=tool_name,
                arguments={},
            ),
        )
    )


@spec(
    given="dotfile glob patterns",
    when="glob_files runs",
    then="leading dots are preserved",
)
async def test_glob_preserves_leading_dot_in_dotfile_patterns(tmp_path):
    (tmp_path / ".env").write_text("SECRET=1\n")
    (tmp_path / "env").write_text("NOT_DOT=1\n")
    (tmp_path / ".github/workflows").mkdir(parents=True)
    (tmp_path / ".github/workflows/ci.yml").write_text("name: ci\n")

    tools = _tool_map(tmp_path)

    env_res = await tools["glob_files"].handler(GlobFilesArguments(pattern="./.env"), _ctx())
    assert env_res["matches"] == [".env"]

    gh_res = await tools["glob_files"].handler(GlobFilesArguments(pattern="./.github/**"), _ctx())
    assert gh_res["matches"] == [".github/workflows/ci.yml"]


@spec(
    given="a timed-out shell command when os.killpg raises ProcessLookupError or PermissionError",
    when="run_shell terminates it",
    then="it falls back and reaps cleanly without hanging",
)
@pytest.mark.parametrize("killpg_error", [ProcessLookupError, PermissionError])
async def test_run_shell_terminates_timed_out_process_cleanly(tmp_path, monkeypatch, killpg_error):
    if hasattr(os, "killpg"):

        def _failing_killpg(pgid, sig):
            raise killpg_error("simulated killpg failure")

        monkeypatch.setattr(os, "killpg", _failing_killpg)
    tools = _tool_map(tmp_path)
    result = await tools["run_shell"].handler(
        RunShellArguments(command="sleep 10", timeout_seconds=1),
        _ctx(),
    )
    assert result["timed_out"] is True
    assert result["exit_code"] is None


@spec(
    given="tool reports",
    when="intercepting",
    then="workspace output truncates with metadata",
)
async def test_output_truncation_interceptor_scopes_to_workspace_and_preserves_metadata():
    interceptor = OutputTruncationInterceptor(max_output_chars=100)
    point = ExecutionPoint(
        origin_id="workspace",
        origin_version="1",
        hook="tool_call",
        phase="after",
        point="workspace-output-truncation",
    )
    received_at = datetime.now(UTC)

    # Non-workspace tool reports are never mutated.
    other_session = _session_with_tool_call("c-other", "inquire")
    other_report = ToolResponse(
        session_id="s1",
        call_id="c-other",
        result={"answer": "x" * 300, "content": "y" * 300},
        received_at=received_at,
    )
    assert await interceptor.intercept(other_session, "c-other", point, report=other_report) == (
        Continue()
    )

    # Small workspace report passes through unchanged.
    read_session = _session_with_tool_call("c1", "read_file")
    small_report = ToolResponse(
        session_id="s1",
        call_id="c1",
        result={"path": "a.txt", "content": "short", "truncated": False},
        received_at=received_at,
    )
    assert await interceptor.intercept(read_session, "c1", point, report=small_report) == Continue()

    # Large read_file content is truncated while preserving metadata.
    large_report = ToolResponse(
        session_id="s1",
        call_id="c1",
        result={"path": "a.txt", "content": "x" * 200, "truncated": False},
        received_at=received_at,
    )
    decision_large = await interceptor.intercept(read_session, "c1", point, report=large_report)
    assert isinstance(decision_large.report, ToolResponse)
    assert decision_large.report.received_at == received_at
    assert isinstance(decision_large.report.result, dict)
    assert decision_large.report.result["path"] == "a.txt"
    assert decision_large.report.result["truncated"] is True
    assert len(str(decision_large.report.result["content"])) <= 100

    # run_shell with a long command preserves command, cwd, and stdout without corruption.
    shell_session = _session_with_tool_call("c-sh", "run_shell")
    long_cmd = "echo " + "A" * 120
    shell_report = ToolResponse(
        session_id="s1",
        call_id="c-sh",
        result={
            "command": long_cmd,
            "cwd": ".",
            "exit_code": 0,
            "timed_out": False,
            "stdout": "ok\n",
            "stderr": "",
            "truncated": False,
        },
        received_at=received_at,
    )
    assert await interceptor.intercept(shell_session, "c-sh", point, report=shell_report) == (
        Continue()
    )

    # grep_text drops trailing matches cleanly instead of corrupting fields.
    grep_session = _session_with_tool_call("c-grep", "grep_text")
    grep_report = ToolResponse(
        session_id="s1",
        call_id="c-grep",
        result={
            "pattern": "hit",
            "matches": [
                {"path": "a.py", "line": i, "text": f"hit number {i} with padding"}
                for i in range(1, 10)
            ],
            "truncated": False,
        },
        received_at=received_at,
    )
    decision_grep = await interceptor.intercept(grep_session, "c-grep", point, report=grep_report)
    assert isinstance(decision_grep.report, ToolResponse)
    assert isinstance(decision_grep.report.result, dict)
    assert decision_grep.report.result["pattern"] == "hit"
    assert decision_grep.report.result["truncated"] is True
    kept_matches = decision_grep.report.result["matches"]
    assert isinstance(kept_matches, list) and len(kept_matches) < 9
    assert all(
        isinstance(item, dict)
        and item["path"] == "a.py"
        and isinstance(item["text"], str)
        and "[truncated]" not in item["text"]
        for item in kept_matches
    )
