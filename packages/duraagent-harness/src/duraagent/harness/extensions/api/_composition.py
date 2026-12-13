from __future__ import annotations

from dataclasses import replace

from duraagent.harness.domain._validation import revalidated
from duraagent.harness.domain.value_objects import (
    ExtensionRequirement,
    InterceptorBinding,
    ProviderBinding,
    SessionBinding,
)

from ._contracts import (
    BoundProvider,
    BoundTool,
    Extension,
    Interceptor,
    ModelContextProjector,
    Wrapper,
)


class CompositionConflict(ValueError):
    """Conflicting identities between extension contributions."""


class Composition:
    def __init__(self, extensions: tuple[Extension, ...]):
        if any(not isinstance(extension, Extension) for extension in extensions):
            raise TypeError("Composition requires Extension bundles")
        if len({extension.id for extension in extensions}) != len(extensions):
            raise CompositionConflict("Duplicate extension identities")
        # Canonicalize by extension.id so SessionBinding and contribution tables
        # are deterministic regardless of registration order.
        ordered = tuple(sorted(extensions, key=lambda item: item.id))
        self.extensions = ordered
        self.tools: dict[str, BoundTool] = {}
        self.providers: dict[str, BoundProvider] = {}
        self.model_context_projectors: list[ModelContextProjector] = []
        self.interceptors: dict[str, list[Interceptor]] = {"model_call": [], "tool_call": []}
        self.wrappers: dict[str, list[tuple[str, Wrapper]]] = {
            hook: [] for hook in ("run", "event_commit")
        }
        bindings: list[InterceptorBinding] = []
        seen_interceptors: set[tuple[str, str]] = set()
        provider_bindings: list[ProviderBinding] = []
        requirements: list[ExtensionRequirement] = []
        for original in ordered:
            extension = replace(original)
            resolved_tools = list(extension.resolve_tools())
            for tool in resolved_tools:
                tool = replace(tool, definition=revalidated(tool.definition))
                if tool.definition.name in self.tools:
                    raise CompositionConflict("Duplicate tool names")
                self.tools[tool.definition.name] = tool
            points: list[str] = []
            if resolved_tools:
                points.append("tools")
            for contribution in extension.providers:
                provider = replace(contribution)
                if provider.provider_id in self.providers:
                    raise CompositionConflict(
                        f"Duplicate provider identity: {provider.provider_id}"
                    )
                self.providers[provider.provider_id] = provider
                provider_bindings.append(
                    ProviderBinding(
                        provider_id=provider.provider_id,
                        provider_type=provider.provider_type,
                        extension_id=extension.id,
                    )
                )
            if extension.providers:
                points.append("providers")
            for hook in ("model_call", "tool_call"):
                hook_interceptors: tuple[Interceptor, ...] = getattr(extension, hook)
                for interceptor in hook_interceptors:
                    binding = InterceptorBinding(
                        id=interceptor.id,
                        version=interceptor.version,
                        hook=hook,
                        phases=interceptor.phases,
                        config=interceptor.binding,
                    )
                    if set(binding.phases) & {"before", "after", "on_error"} and not callable(
                        getattr(interceptor, "intercept", None)
                    ):
                        raise TypeError(
                            "Interceptors with before/after/on_error phases "
                            "must provide callable intercept"
                        )
                    if "around" in binding.phases and not callable(
                        getattr(interceptor, "around", None)
                    ):
                        raise TypeError(
                            "Interceptors with around phase must provide callable around"
                        )
                    key = (hook, binding.id)
                    if key in seen_interceptors:
                        raise CompositionConflict("Duplicate interceptor identity within hook")
                    seen_interceptors.add(key)
                    self.interceptors[hook].append(interceptor)
                    bindings.append(binding)
                if hook_interceptors:
                    points.append(f"{hook}:intercept")
            self.model_context_projectors.extend(extension.model_context)
            points.extend(f"model_context:{index}" for index in range(len(extension.model_context)))
            self.wrappers["run"].extend(("run", wrapper) for wrapper in extension.run)
            self.wrappers["event_commit"].extend(
                ("event_commit", wrapper) for wrapper in extension.event_commit
            )
            points.extend("run" for _ in extension.run)
            requirement = ExtensionRequirement(
                id=extension.id,
                version=extension.version,
                config=extension.config,
                points=tuple(points),
                required=bool(points),
            )
            requirements.append(requirement)
        self.binding = SessionBinding(
            tools=tuple(tool.definition for tool in self.tools.values()),
            providers=tuple(provider_bindings),
            interceptors=tuple(bindings),
            extensions=tuple(requirements),
        )
