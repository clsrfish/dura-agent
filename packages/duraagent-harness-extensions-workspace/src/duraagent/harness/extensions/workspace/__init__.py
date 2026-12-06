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
from ._sandbox import (
    DEFAULT_SANDBOX_BACKEND,
    SANDBOX_BACKEND_ENTRY_POINT_GROUP,
    BwrapSandboxBackend,
    LocalSandboxBackend,
    MacOSSandboxBackend,
    SandboxBackend,
    SandboxBackendFactory,
    SandboxRequest,
    SandboxResult,
    discover_sandbox_backends,
    resolve_sandbox_backend,
)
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
    "DEFAULT_SANDBOX_BACKEND",
    "READ_ONLY_TOOL_NAMES",
    "SANDBOX_BACKEND_ENTRY_POINT_GROUP",
    "WORKSPACE_TOOL_NAMES",
    "WRITE_TOOL_NAMES",
    "BwrapSandboxBackend",
    "EditFileArguments",
    "GlobFilesArguments",
    "GrepTextArguments",
    "LocalSandboxBackend",
    "MacOSSandboxBackend",
    "OutputTruncationInterceptor",
    "ReadFileArguments",
    "RunShellArguments",
    "SandboxBackend",
    "SandboxBackendFactory",
    "SandboxRequest",
    "SandboxResult",
    "WorkspaceConfig",
    "WriteFileArguments",
    "discover_sandbox_backends",
    "register",
    "resolve_sandbox_backend",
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
