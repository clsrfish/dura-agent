from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

from pydantic import JsonValue

from dura_agent.core.model import ModelProvider
from dura_agent.core.profile import AgentProfile
from dura_agent.core.session import AgentSessionConfig
from dura_agent.core.storage import RuntimeStore, ToolExecutionStore
from dura_agent.core.tools import ToolRegistry
from dura_agent.extensions.builtin import default_extension_registry
from dura_agent.extensions.builtin.tools import builtin_tools_extension
from dura_agent.extensions.builtin.tools.skills import SkillCatalog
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
) -> AgentRuntime:
    _validate_extension_ids(extensions)
    tools = ToolRegistry(
        tuple(tool for extension in extensions for tool in extension.tools)
    ).snapshot()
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
        default_session_metadata={
            **(default_session_metadata or {}),
            "runtime.tools": [
                definition.model_dump(mode="json")
                for definition in sorted(tools.definitions(), key=lambda item: item.name)
            ],
            "runtime.tool_extensions": [
                {"id": extension.id, "version": extension.version}
                for extension in extensions
                if extension.tools
            ],
            "runtime.call_extensions": [
                {"id": extension.id, "version": extension.version, "hook": hook}
                for extension in extensions
                for hook, point in (
                    ("model_call", extension.model_call),
                    ("tool_call", extension.tool_call),
                )
                if point.control_wrappers
            ],
        },
        run_lease_seconds=run_lease_seconds,
        model_call_interceptors=tuple(
            item for extension in extensions for item in extension.model_call.interceptors
        ),
        tool_call_interceptors=tuple(
            item for extension in extensions for item in extension.tool_call.interceptors
        ),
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
    metadata = session_metadata_from_profile(profile)
    metadata["agent.skills"] = [
        snapshot for snapshot in SkillCatalog.from_resources(profile.skills).snapshots()
    ]
    metadata["agent.execution_fingerprint"] = _fingerprint(
        {
            "profile": metadata["agent.profile_fingerprint"],
            "session_config": session_config.model_dump(mode="json"),
            "execution_extensions": [
                spec.model_dump(mode="json")
                for spec, contribution in zip(profile.extensions, contributions, strict=True)
                if _has_call_controls(contribution) or contribution.tools
            ],
        }
    )
    return create_runtime(
        store=store,
        provider=provider,
        tool_executions=tool_executions,
        default_session_config=session_config,
        default_session_metadata=metadata,
        run_lease_seconds=run_lease_seconds,
        extensions=(*builtins, *contributions, *extensions),
        operation_timeout_seconds=operation_timeout_seconds,
    )


def session_metadata_from_profile(
    profile: AgentProfile,
    *,
    overrides: dict[str, JsonValue] | None = None,
) -> dict[str, JsonValue]:
    metadata = dict(profile.metadata)
    metadata["agent.profile_name"] = profile.name
    metadata["agent.profile_fingerprint"] = _profile_fingerprint(profile)
    if overrides:
        reserved = {
            "agent.profile_name",
            "agent.profile_fingerprint",
            "agent.execution_fingerprint",
            "agent.skills",
        }
        if reserved.intersection(overrides):
            raise ValueError("profile binding metadata cannot be overridden")
        metadata.update(overrides)
    return metadata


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


def _profile_fingerprint(profile: AgentProfile) -> str:
    payload = {
        "system_prompt": profile.system_prompt,
        "model": profile.model.model_dump(mode="json") if profile.model else None,
        "max_operations_per_run": profile.max_operations_per_run,
        "builtin_tools": sorted(profile.builtin_tools),
        "skills": SkillCatalog.from_resources(profile.skills).snapshots(),
    }
    return _fingerprint(payload)


def _fingerprint(payload: object) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _validate_extension_ids(extensions: Sequence[Extension]) -> None:
    if len({extension.id for extension in extensions}) != len(extensions):
        raise ValueError("duplicate extension contribution")


def _has_call_controls(extension: Extension) -> bool:
    return bool(
        extension.model_call.control_wrappers
        or extension.tool_call.control_wrappers
        or extension.model_call.interceptors
        or extension.tool_call.interceptors
    )
