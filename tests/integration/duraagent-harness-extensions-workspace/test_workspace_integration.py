"""Integration tests for the workspace extension with Harness Runtime and builtin approval."""

from __future__ import annotations

import sys
from dataclasses import dataclass

import pytest

from duraagent.harness.domain import ModelToolCall, ToolResultEvent
from duraagent.harness.extensions.api import BoundTool, Extension, Json, ToolContext, ToolDefinition
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.extensions.workspace import (
    WRITE_TOOL_NAMES,
    WorkspaceConfig,
    workspace,
)
from duraagent.harness.runtime import ModelResponse, SessionBindingError
from duraagent.harness.testing import MockModelProvider
from tests._support.spec import spec


@spec(
    given="the workspace tools extension in a Harness Runtime",
    when="write, edit, read, glob, grep, and shell tools execute",
    then="all operations complete end to end",
)
async def test_workspace_tools_end_to_end_in_runtime(make_runtime, tmp_path):
    ext = workspace(WorkspaceConfig(root=str(tmp_path), max_output_chars=200))
    py = sys.executable
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-write",
                        name="write_file",
                        arguments={"path": "src/app.py", "content": "x = 1\ny = 2\n"},
                    ),
                ),
            ),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-edit",
                        name="edit_file",
                        arguments={"path": "src/app.py", "old_str": "y = 2", "new_str": "y = 42"},
                    ),
                ),
            ),
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-read",
                        name="read_file",
                        arguments={"path": "src/app.py"},
                    ),
                    ModelToolCall(
                        tool_call_id="tc-glob",
                        name="glob_files",
                        arguments={"pattern": "**/*.py"},
                    ),
                    ModelToolCall(
                        tool_call_id="tc-grep",
                        name="grep_text",
                        arguments={"pattern": "42"},
                    ),
                    ModelToolCall(
                        tool_call_id="tc-shell",
                        name="run_shell",
                        arguments={"command": f'"{py}" -c "print(\'Z\' * 400)"'},
                    ),
                ),
            ),
            ModelResponse(session_id="template", call_id="template", content="all done"),
        ]
    )

    runtime, _ = await make_runtime(provider, extensions=(ext,))
    await runtime.submit_message(session_id="ws-session", content="Update and inspect app.py")
    await runtime.run(session_id="ws-session")
    session = await runtime.restore(session_id="ws-session")

    assert session.quiescent
    assert (tmp_path / "src/app.py").read_text() == "x = 1\ny = 42\n"

    results = [event for event in session.history if isinstance(event, ToolResultEvent)]
    assert len(results) == 6
    assert all(event.outcome == "succeeded" for event in results)

    by_id = {event.call_id: event.result for event in results}
    # Find the shell result (truncated to max_output_chars)
    shell_result = next(
        res for res in by_id.values() if isinstance(res, dict) and "exit_code" in res
    )
    assert shell_result["exit_code"] == 0
    assert shell_result["truncated"] is True
    stdout = shell_result["stdout"]
    assert isinstance(stdout, str)
    assert len(stdout) <= 200


@spec(
    given="workspace tools with builtin ToolApproval enabled",
    when="read-only vs write/shell tools run",
    then="run read-only tools immediately and pause write/shell tools for approval",
)
@pytest.mark.parametrize("approved", [True, False])
async def test_workspace_tools_integrate_with_builtin_tool_approval(
    make_runtime, tmp_path, approved
):
    (tmp_path / "existing.txt").write_text("hello\n")
    extensions = (
        workspace(WorkspaceConfig(root=str(tmp_path))),
        builtin(require_approval=WRITE_TOOL_NAMES),
    )

    provider = MockModelProvider(
        [
            # First turn: read_file should run immediately without approval.
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-read",
                        name="read_file",
                        arguments={"path": "existing.txt"},
                    ),
                ),
            ),
            # Second turn: write_file requires approval via builtin ToolApproval.
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-write",
                        name="write_file",
                        arguments={"path": "created.txt", "content": "approved content"},
                    ),
                ),
            ),
            ModelResponse(session_id="template", call_id="template", content="finished"),
        ]
    )

    runtime, _ = await make_runtime(provider, extensions=extensions)
    await runtime.submit_message(session_id="approval-session", content="Read then write")
    await runtime.run(session_id="approval-session")

    waiting = await runtime.restore(session_id="approval-session")
    # read_file already completed, while write_file is paused waiting on inquire
    completed_reads = [
        event
        for event in waiting.history
        if isinstance(event, ToolResultEvent)
        and isinstance(event.result, dict)
        and event.result.get("path") == "existing.txt"
    ]
    assert len(completed_reads) == 1
    assert not (tmp_path / "created.txt").exists()

    write_call = next(
        call for call in waiting.calls.values() if getattr(call.request, "name", "") == "write_file"
    )
    inquiry_call = next(
        call for call in waiting.calls.values() if getattr(call.request, "name", "") == "inquire"
    )
    assert write_call.status == "before" and write_call.waiting

    await runtime.submit_tool_result(
        session_id="approval-session",
        call_id=inquiry_call.request.call_id,
        outcome="succeeded",
        result={"answer": approved},
    )
    await runtime.run(session_id="approval-session")

    finished = await runtime.restore(session_id="approval-session")
    assert finished.quiescent
    results = {
        event.call_id: event for event in finished.history if isinstance(event, ToolResultEvent)
    }
    if approved:
        assert results[write_call.request.call_id].outcome == "succeeded"
        assert (tmp_path / "created.txt").read_text() == "approved content"
    else:
        assert results[write_call.request.call_id].outcome == "failed"
        assert not (tmp_path / "created.txt").exists()


@spec(
    given="a persisted Session bound to a workspace root",
    when="restored with a different workspace root",
    then="fail with SessionBindingError",
)
async def test_workspace_root_binding_cannot_change_on_restore(make_runtime, tmp_path):
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    root_a.mkdir()
    root_b.mkdir()

    runtime_a, _ = await make_runtime(
        MockModelProvider([]),
        extensions=(workspace(WorkspaceConfig(root=str(root_a))),),
    )
    await runtime_a.submit_message(session_id="bound-session", content="Hi")

    runtime_b, _ = await make_runtime(
        MockModelProvider([]),
        extensions=(workspace(WorkspaceConfig(root=str(root_b))),),
    )
    with pytest.raises(SessionBindingError):
        await runtime_b.run(session_id="bound-session")


@dataclass(frozen=True)
class _CustomArgs:
    size: int


@spec(
    given="OutputTruncationInterceptor enabled alongside unrelated extension tools",
    when="a non-workspace tool returns a large report",
    then="leave its report untouched",
)
async def test_workspace_truncation_does_not_mutate_non_workspace_tools(make_runtime, tmp_path):

    async def big_payload(arguments: _CustomArgs, context: ToolContext) -> Json:
        return {"content": "Z" * arguments.size}

    custom_ext = Extension(
        id="custom",
        version="1",
        tools=(
            BoundTool(
                definition=ToolDefinition(
                    name="big_payload",
                    input_schema={
                        "type": "object",
                        "properties": {"size": {"type": "integer"}},
                        "required": ["size"],
                        "additionalProperties": False,
                    },
                ),
                arguments_type=_CustomArgs,
                handler=big_payload,
            ),
        ),
    )
    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="template",
                call_id="template",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-custom",
                        name="big_payload",
                        arguments={"size": 250},
                    ),
                ),
            ),
            ModelResponse(session_id="template", call_id="template", content="done"),
        ]
    )

    runtime, _ = await make_runtime(
        provider,
        extensions=(
            workspace(WorkspaceConfig(root=str(tmp_path), max_output_chars=50)),
            custom_ext,
        ),
    )
    await runtime.submit_message(session_id="mixed-session", content="Run custom tool")
    await runtime.run(session_id="mixed-session")
    session = await runtime.restore(session_id="mixed-session")

    result = next(event for event in session.history if isinstance(event, ToolResultEvent))
    assert result.outcome == "succeeded"
    assert result.result == {"content": "Z" * 250}
