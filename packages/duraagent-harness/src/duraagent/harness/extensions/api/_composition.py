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
    InvocationObserver,
    ModelInputProjector,
    RetryPolicy,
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
        self.extensions = extensions
        self.tools: dict[str, BoundTool] = {}
        self.providers: dict[str, BoundProvider] = {}
        self.model_input_projectors: list[ModelInputProjector] = []
        self.wrapper_origins: dict[str, tuple[str, str]] = {}
        self.interceptors = {"model_call": [], "tool_call": []}
        self.observers: dict[str, list[InvocationObserver]] = {"model_call": [], "tool_call": []}
        self.retry_policies: dict[str, list[RetryPolicy]] = {"model_call": [], "tool_call": []}
        self.wrappers: dict[str, list[tuple[str, Wrapper]]] = {
            hook: [] for hook in ("model_call", "tool_call", "run", "event_commit")
        }
        bindings = []
        provider_bindings = []
        requirements = []
        for original in extensions:
            extension = replace(original)
            resolved_tools: list[BoundTool] = list(extension.tools)
            if extension.tools_provider is not None:
                dynamic_tools = extension.tools_provider()
                if any(not isinstance(tool, BoundTool) for tool in dynamic_tools):
                    raise TypeError("Tool contributions must be BoundTool values")
                resolved_tools.extend(dynamic_tools)
            for tool in resolved_tools:
                tool = replace(tool, definition=revalidated(tool.definition))
                if tool.definition.name in self.tools:
                    raise CompositionConflict("Duplicate tool names")
                self.tools[tool.definition.name] = tool
            points = []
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
                contribution = getattr(extension, hook)
                self.observers[hook].extend(contribution.invocation)
                self.retry_policies[hook].extend(contribution.retry_policies)
                for interceptor in contribution.interceptors:
                    if not callable(getattr(interceptor, "intercept", None)):
                        raise TypeError("Interceptors must provide a callable intercept operation")
                    binding = InterceptorBinding(
                        id=interceptor.id,
                        version=interceptor.version,
                        hook=hook,
                        phases=interceptor.phases,
                        config=interceptor.binding,
                    )
                    if any(item.id == binding.id and item.hook == hook for item in bindings):
                        raise CompositionConflict("Duplicate interceptor identity within hook")
                    bindings.append(binding)
                    self.interceptors[hook].append(interceptor)
                if contribution.interceptors:
                    points.append(f"{hook}:intercept")
                for index in range(len(contribution.wrappers)):
                    point = f"{hook}:wrap:{index}"
                    points.append(point)
                for index in range(len(contribution.retry_policies)):
                    points.append(f"{hook}:retry:{index}")
            self.model_input_projectors.extend(extension.model_input)
            points.extend(f"model_input:{index}" for index in range(len(extension.model_input)))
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
                required=extension.bind_to_session and bool(points),
            )
            for hook in ("model_call", "tool_call"):
                self.wrapper_origins.update(
                    (point, (extension.id, extension.version))
                    for point in requirement.execution_points(hook)
                )
                self.wrappers[hook].extend(
                    zip(
                        requirement.execution_points(hook),
                        getattr(extension, hook).wrappers,
                        strict=True,
                    )
                )
            requirements.append(requirement)
        self.binding = SessionBinding(
            tools=tuple(tool.definition for tool in self.tools.values()),
            providers=tuple(provider_bindings),
            interceptors=tuple(bindings),
            extensions=tuple(requirements),
        )
