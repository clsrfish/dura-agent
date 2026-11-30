"""Local workspace tools extension (files, search, shell) for the DuraAgent Harness."""

from __future__ import annotations

from dataclasses import asdict

from duraagent.harness.extensions.api import (
    CallContributions,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
)

from ._config import WorkspaceConfig
from ._tools import (
    READ_ONLY_TOOL_NAMES,
    WORKSPACE_TOOL_NAMES,
    WRITE_TOOL_NAMES,
    EditFileArguments,
    GlobFilesArguments,
    GrepTextArguments,
    ReadFileArguments,
    RunShellArguments,
    WriteFileArguments,
    build_workspace_tools,
)
from ._truncation import OutputTruncationInterceptor

__all__ = [
    "READ_ONLY_TOOL_NAMES",
    "WORKSPACE_TOOL_NAMES",
    "WRITE_TOOL_NAMES",
    "EditFileArguments",
    "GlobFilesArguments",
    "GrepTextArguments",
    "OutputTruncationInterceptor",
    "ReadFileArguments",
    "RunShellArguments",
    "WorkspaceConfig",
    "WriteFileArguments",
    "register",
    "workspace",
]


def workspace(config: WorkspaceConfig) -> Extension:
    """Create a workspace tools Extension bound to the configured root directory."""
    if not isinstance(config, WorkspaceConfig):
        raise TypeError("workspace() requires a WorkspaceConfig instance")
    return Extension(
        id="workspace",
        version="1",
        config=asdict(config),
        tools=build_workspace_tools(config),
        tool_call=CallContributions(
            interceptors=(
                OutputTruncationInterceptor(
                    config.max_output_chars, tool_names=WORKSPACE_TOOL_NAMES
                ),
            )
        ),
    )


def register(registry: ExtensionRegistry) -> ExtensionSpec:
    """Register the workspace extension with an ExtensionRegistry."""
    registry.register("workspace", "1", WorkspaceConfig, workspace)
    return ExtensionSpec(id="workspace", version="1")
