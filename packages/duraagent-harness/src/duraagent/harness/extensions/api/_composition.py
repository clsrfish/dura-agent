from __future__ import annotations

from dataclasses import replace

from duraagent.harness.domain._validation import revalidated
from duraagent.harness.domain.value_objects import (
    ExtensionRequirement,
    InterceptorBinding,
    SessionBinding,
)

from ._contracts import BoundTool, Extension


class Composition:
    def __init__(self, extensions: tuple[Extension, ...]):
        if any(not isinstance(extension, Extension) for extension in extensions):
            raise TypeError("Composition requires Extension bundles")
        if len({extension.id for extension in extensions}) != len(extensions):
            raise ValueError("Duplicate extension identities")
        self.extensions = extensions
        self.tools: dict[str, BoundTool] = {}
        self.interceptors = {"model_call": [], "tool_call": []}
        self.wrappers = {"model_call": [], "tool_call": [], "run": [], "event_commit": []}
        self.wrapper_points: dict[str, list[str]] = {"model_call": [], "tool_call": []}
        bindings = []
        requirements = []
        for original in extensions:
            extension = replace(original)
            for tool in extension.tools:
                tool = replace(tool, definition=revalidated(tool.definition))
                if tool.definition.name in self.tools:
                    raise ValueError("Duplicate tool names")
                self.tools[tool.definition.name] = tool
            points = []
            if extension.tools:
                points.append("tools")
            for hook in ("model_call", "tool_call"):
                contribution = getattr(extension, hook)
                for interceptor in contribution.interceptors:
                    binding = InterceptorBinding(
                        id=interceptor.id,
                        version=interceptor.version,
                        hook=hook,
                        phases=interceptor.phases,
                        config=interceptor.binding,
                    )
                    if any(item.id == binding.id and item.hook == hook for item in bindings):
                        raise ValueError("Duplicate interceptor identity within hook")
                    bindings.append(binding)
                    self.interceptors[hook].append(interceptor)
                self.wrappers[hook].extend(contribution.wrappers)
                if contribution.interceptors:
                    points.append(f"{hook}:intercept")
                for index in range(len(contribution.wrappers)):
                    point = f"{hook}:wrap:{index}"
                    points.append(point)
                    self.wrapper_points[hook].append(f"{extension.id}:{point}")
            self.wrappers["run"].extend(extension.run)
            self.wrappers["event_commit"].extend(extension.event_commit)
            points.extend("run" for _ in extension.run)
            if points and extension.bind_to_session:
                requirements.append(
                    ExtensionRequirement(
                        id=extension.id,
                        version=extension.version,
                        config=extension.config,
                        points=tuple(points),
                    )
                )
        self.binding = SessionBinding(
            tools=tuple(tool.definition for tool in self.tools.values()),
            interceptors=tuple(bindings),
            extensions=tuple(requirements),
        )
