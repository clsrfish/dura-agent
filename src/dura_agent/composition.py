from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import JsonValue

from dura_agent.core.execution import bind_interceptors
from dura_agent.core.model import ModelProvider
from dura_agent.core.profile import AgentProfile
from dura_agent.core.session import AgentSessionConfig
from dura_agent.core.session.models import ExtensionBinding, SessionBinding
from dura_agent.core.storage import RuntimeStore, ToolExecutionStore
from dura_agent.core.tools import ToolRegistry
from dura_agent.extensions.builtin import default_extension_registry
from dura_agent.extensions.builtin.tools import builtin_tools_extension
from dura_agent.extensions.contracts import Extension
from dura_agent.extensions.registry import ExtensionRegistry
from dura_agent.runtime.engine import AgentRuntime
from dura_agent.runtime.execution.handler import build_operation_handler


def create_runtime(
    *,
    store: RuntimeStore,
    provider: ModelProvider,
    tool_executions: ToolExecutionStore,
    default_session_config: AgentSessionConfig | None = None,
    default_session_metadata: dict[str, JsonValue] | None = None,
    run_lease_seconds: int = 3600,
    operation_timeout_seconds: float = 300,
    extensions: Sequence[Extension] = (),
    profile_name: str | None = None,
    bind_config: bool = False,
) -> AgentRuntime:
    _validate_extension_ids(extensions)
    tools = ToolRegistry(
        tuple(tool for extension in extensions for tool in extension.tools)
    ).snapshot()
    model_interceptors = tuple(
        item for extension in extensions for item in extension.model_call.interceptors
    )
    tool_interceptors = tuple(
        item for extension in extensions for item in extension.tool_call.interceptors
    )
    extension_bindings: list[ExtensionBinding] = []
    for extension in extensions:
        points: list[Literal["tools", "model_call", "tool_call"]] = []
        if extension.tools:
            points.append("tools")
        if extension.model_call.control_wrappers or extension.model_call.interceptors:
            points.append("model_call")
        if extension.tool_call.control_wrappers or extension.tool_call.interceptors:
            points.append("tool_call")
        if points:
            extension_bindings.append(
                ExtensionBinding(
                    id=extension.id,
                    version=extension.version,
                    config=extension.config,
                    points=tuple(points),
                )
            )
    binding = SessionBinding(
        profile_name=profile_name,
        config=default_session_config if bind_config else None,
        tools=tuple(sorted(tools.definitions(), key=lambda item: item.name)),
        interceptors=bind_interceptors(model_interceptors, tool_interceptors),
        extensions=tuple(extension_bindings),
    )
    operation_handler = build_operation_handler(
        provider=provider,
        tools=tools,
        tool_executions=tool_executions,
        model_call_observers=tuple(
            item for extension in extensions for item in extension.model_call.observers
        ),
        model_call_wrappers=tuple(
            item for extension in extensions for item in extension.model_call.control_wrappers
        ),
        tool_call_observers=tuple(
            item for extension in extensions for item in extension.tool_call.observers
        ),
        tool_call_wrappers=tuple(
            item for extension in extensions for item in extension.tool_call.control_wrappers
        ),
    )
    return AgentRuntime(
        store=store,
        operation_handler=operation_handler,
        model_tools=tools.definitions(),
        run_observers=tuple(item for extension in extensions for item in extension.run),
        default_session_config=default_session_config,
        default_session_metadata=default_session_metadata,
        session_binding=binding,
        run_lease_seconds=run_lease_seconds,
        model_call_interceptors=model_interceptors,
        tool_call_interceptors=tool_interceptors,
        event_observers=tuple(item for extension in extensions for item in extension.event_commit),
        operation_timeout_seconds=operation_timeout_seconds,
    )


def create_runtime_for_profile(
    *,
    store: RuntimeStore,
    provider: ModelProvider,
    tool_executions: ToolExecutionStore,
    profile: AgentProfile,
    default_max_operations_per_run: int = 32,
    run_lease_seconds: int = 3600,
    operation_timeout_seconds: float = 300,
    extension_registry: ExtensionRegistry | None = None,
    extensions: Sequence[Extension] = (),
) -> AgentRuntime:
    builtins = (
        (builtin_tools_extension(enabled=profile.builtin_tools, skills=profile.skills),)
        if profile.builtin_tools or profile.skills
        else ()
    )
    registrations = (
        default_extension_registry() if extension_registry is None else extension_registry
    )
    contributions = registrations.resolve_all(profile.extensions)
    _validate_extension_ids((*builtins, *contributions, *extensions))
    session_config = session_config_from_profile(
        profile,
        default_max_operations_per_run=default_max_operations_per_run,
    )
    return create_runtime(
        store=store,
        provider=provider,
        tool_executions=tool_executions,
        default_session_config=session_config,
        default_session_metadata=profile.metadata,
        profile_name=profile.name,
        bind_config=True,
        run_lease_seconds=run_lease_seconds,
        extensions=(*builtins, *contributions, *extensions),
        operation_timeout_seconds=operation_timeout_seconds,
    )


def session_config_from_profile(
    profile: AgentProfile,
    *,
    default_max_operations_per_run: int,
) -> AgentSessionConfig:
    return AgentSessionConfig(
        max_operations_per_run=(
            profile.max_operations_per_run
            if profile.max_operations_per_run is not None
            else default_max_operations_per_run
        ),
        system_prompt=profile.system_prompt,
        model=profile.model,
    )


def _validate_extension_ids(extensions: Sequence[Extension]) -> None:
    if len({extension.id for extension in extensions}) != len(extensions):
        raise ValueError("duplicate extension contribution")
