"""Configuration, proposals, reports and decisions without independent lifecycles."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

from ._validation import Json, aware_time, finite_json, json_equal, nonblank, valid_schema

if TYPE_CHECKING:
    from .events import ModelResultEvent, ToolResultEvent


def _is_subsequence(required: tuple[str, ...], candidate: tuple[str, ...]) -> bool:
    iterator = iter(candidate)
    return all(item in iterator for item in required)


@dataclass(frozen=True, kw_only=True)
class CallOrigin:
    call_id: str
    status: str
    point: str
    key: str

    def __post_init__(self):
        nonblank(self.call_id, "source Call")
        nonblank(self.point, "processing point")
        nonblank(self.key, "derivation key")
        if self.status not in {"before", "executing", "completed"}:
            raise ValueError("Invalid source Call status")


@dataclass(frozen=True, kw_only=True)
class ContentBlock:
    type: str
    text: str | None = None
    media_type: str | None = None
    data: str | None = None
    name: str | None = None

    def __post_init__(self):
        if self.type not in {"text", "image", "file"}:
            raise ValueError("ContentBlock type must be 'text', 'image', or 'file'")
        if self.name is not None:
            nonblank(self.name, "content block name")
        if self.type == "text":
            if not isinstance(self.text, str):
                raise ValueError("Text content block requires text")
        elif self.type == "image":
            if not isinstance(self.media_type, str) or not self.media_type.startswith("image/"):
                raise ValueError("Image content block requires an image/* media_type")
            if not isinstance(self.data, str) or not self.data.strip():
                raise ValueError("Image content block requires base64 data")
        elif self.type == "file":
            nonblank(self.name, "file content block name")
            nonblank(self.media_type, "file content block media_type")
            has_text = isinstance(self.text, str)
            has_data = isinstance(self.data, str) and bool(self.data.strip())
            if not has_text and not has_data:
                raise ValueError("File content block requires text or base64 data")


@dataclass(frozen=True, kw_only=True)
class ModelSettings:
    name: str = "default"
    reasoning_effort: str | None = None
    context_window_tokens: int | None = None

    def __post_init__(self):
        nonblank(self.name, "model name")
        if self.reasoning_effort is not None:
            nonblank(self.reasoning_effort, "reasoning effort")
        if self.context_window_tokens is not None and (
            type(self.context_window_tokens) is not int or self.context_window_tokens <= 0
        ):
            raise ValueError("context_window_tokens must be positive")


@dataclass(frozen=True, kw_only=True)
class Profile:
    name: str
    system_prompt: str = ""
    model: ModelSettings = field(default_factory=ModelSettings)
    tools: tuple[str, ...] = ()

    def __post_init__(self):
        nonblank(self.name, "profile name")
        if not isinstance(self.system_prompt, str):
            raise ValueError("system_prompt must be text")
        if not isinstance(self.model, ModelSettings):
            raise ValueError("model must be ModelSettings")
        if not isinstance(self.tools, tuple | list):
            raise ValueError("Tool choices must be a sequence of names")
        for name in self.tools:
            nonblank(name, "tool choice")
        if len(set(self.tools)) != len(self.tools):
            raise ValueError("Duplicate tool choices")
        object.__setattr__(self, "tools", tuple(self.tools))


@dataclass(frozen=True, kw_only=True)
class SessionChoices:
    system_prompt: str = ""
    model: ModelSettings = field(default_factory=ModelSettings)
    max_operations_per_run: int = 16
    tools: tuple[str, ...] | None = None

    def __post_init__(self):
        if not isinstance(self.system_prompt, str) or not isinstance(self.model, ModelSettings):
            raise ValueError("Invalid Session instructions or model choices")
        if type(self.max_operations_per_run) is not int or self.max_operations_per_run <= 0:
            raise ValueError("max_operations_per_run must be a positive integer")
        if self.tools is not None:
            if not isinstance(self.tools, tuple | list):
                raise ValueError("Tool choices must be a sequence of names")
            for name in self.tools:
                nonblank(name, "tool choice")
            if len(set(self.tools)) != len(self.tools):
                raise ValueError("Duplicate tool choices")
            object.__setattr__(self, "tools", tuple(self.tools))


@dataclass(frozen=True, kw_only=True)
class ToolDefinition:
    name: str
    description: str = ""
    input_schema: dict[str, Json] = field(default_factory=dict)
    version: str = "1"
    binding: dict[str, Json] = field(default_factory=dict)

    def __post_init__(self):
        nonblank(self.name, "tool name")
        nonblank(self.version, "tool version")
        valid_schema(self.input_schema)
        finite_json(self.binding)
        object.__setattr__(self, "input_schema", deepcopy(self.input_schema))
        object.__setattr__(self, "binding", deepcopy(self.binding))


@dataclass(frozen=True, kw_only=True)
class InterceptorBinding:
    hook: str
    id: str
    version: str
    phases: tuple[str, ...] = ("before", "after")
    config: dict[str, Json] = field(default_factory=dict)

    def __post_init__(self):
        nonblank(self.id, "interceptor identity")
        nonblank(self.version, "interceptor version")
        if self.hook not in {"model_call", "tool_call"}:
            raise ValueError("Unknown interception hook")
        if not self.phases or len(set(self.phases)) != len(self.phases):
            raise ValueError("Interceptor phases must be nonempty and unique")
        if not set(self.phases) <= {"before", "around", "after", "on_error"}:
            raise ValueError("Unknown interceptor phase")
        finite_json(self.config)
        object.__setattr__(self, "phases", tuple(self.phases))
        object.__setattr__(self, "config", deepcopy(self.config))


@dataclass(frozen=True, kw_only=True)
class ExtensionRequirement:
    id: str
    version: str
    config: dict[str, Json] = field(default_factory=dict)
    points: tuple[str, ...] = ()
    required: bool = True

    def __post_init__(self):
        nonblank(self.id, "extension identity")
        nonblank(self.version, "extension version")
        if not isinstance(self.config, dict) or type(self.required) is not bool:
            raise ValueError("Invalid extension configuration or requirement")
        finite_json(self.config)
        object.__setattr__(self, "config", deepcopy(self.config))
        object.__setattr__(self, "points", tuple(self.points))

    def execution_points(self, hook: str) -> tuple[str, ...]:
        return tuple(
            f"{self.id}:{point}" for point in self.points if point.startswith(f"{hook}:wrap:")
        )


@dataclass(frozen=True, kw_only=True)
class ProviderBinding:
    provider_id: str
    provider_type: str
    extension_id: str

    def __post_init__(self):
        nonblank(self.provider_id, "provider identity")
        nonblank(self.provider_type, "provider type")
        nonblank(self.extension_id, "provider extension identity")


@dataclass(frozen=True, kw_only=True)
class SessionBinding:
    tools: tuple[ToolDefinition, ...] = ()
    providers: tuple[ProviderBinding, ...] = ()
    interceptors: tuple[InterceptorBinding, ...] = ()
    extensions: tuple[ExtensionRequirement, ...] = ()

    def __post_init__(self):
        if any(not isinstance(tool, ToolDefinition) for tool in self.tools):
            raise ValueError("Invalid bound tool")
        if any(not isinstance(rule, InterceptorBinding) for rule in self.interceptors):
            raise ValueError("Invalid bound interceptor")
        if len({tool.name for tool in self.tools}) != len(self.tools):
            raise ValueError("Duplicate bound tools")
        if any(not isinstance(provider, ProviderBinding) for provider in self.providers):
            raise ValueError("Invalid bound provider")
        if len({provider.provider_id for provider in self.providers}) != len(self.providers):
            raise ValueError("Duplicate bound providers")
        if len({(rule.hook, rule.id) for rule in self.interceptors}) != len(self.interceptors):
            raise ValueError("Duplicate bound interceptors")
        if any(not isinstance(value, ExtensionRequirement) for value in self.extensions):
            raise ValueError("Invalid execution requirement")
        if len({value.id for value in self.extensions}) != len(self.extensions):
            raise ValueError("Duplicate extension requirements")
        provider_extensions = {
            item.id for item in self.extensions if item.required and "providers" in item.points
        }
        if any(provider.extension_id not in provider_extensions for provider in self.providers):
            raise ValueError("Bound providers require an owning required provider extension")
        for name in ("tools", "providers", "interceptors", "extensions"):
            object.__setattr__(self, name, deepcopy(tuple(getattr(self, name))))

    def matches(self, other: SessionBinding) -> bool:
        if not isinstance(other, SessionBinding):
            return False
        other_tools = {tool.name: tool for tool in other.tools}
        for tool in self.tools:
            candidate = other_tools.get(tool.name)
            if candidate is None:
                return False
            if (
                candidate.version != tool.version
                or not json_equal(tool.input_schema, candidate.input_schema)
                or not json_equal(tool.binding, candidate.binding)
            ):
                return False

        other_providers = {provider.provider_id: provider for provider in other.providers}
        for provider in self.providers:
            candidate = other_providers.get(provider.provider_id)
            if candidate is None:
                return False
            if (
                candidate.provider_type != provider.provider_type
                or candidate.extension_id != provider.extension_id
            ):
                return False

        if len(self.interceptors) != len(other.interceptors):
            return False
        for hook in ("model_call", "tool_call"):
            saved_rules = tuple(rule for rule in self.interceptors if rule.hook == hook)
            other_rules = tuple(rule for rule in other.interceptors if rule.hook == hook)
            if len(saved_rules) != len(other_rules):
                return False
            for saved_rule, other_rule in zip(saved_rules, other_rules, strict=True):
                if (
                    saved_rule.id != other_rule.id
                    or saved_rule.version != other_rule.version
                    or saved_rule.phases != other_rule.phases
                    or not json_equal(saved_rule.config, other_rule.config)
                ):
                    return False
            if self.execution_points(hook) != other.execution_points(hook):
                return False

        saved_required = tuple(item for item in self.extensions if item.required)
        other_required = tuple(item for item in other.extensions if item.required)
        if not _is_subsequence(
            tuple(item.id for item in saved_required),
            tuple(item.id for item in other_required),
        ):
            return False
        other_extensions = {item.id: item for item in other_required}
        for requirement in saved_required:
            candidate = other_extensions[requirement.id]
            if (
                candidate.version != requirement.version
                or not _is_subsequence(requirement.points, candidate.points)
                or any(
                    key not in candidate.config or not json_equal(value, candidate.config[key])
                    for key, value in requirement.config.items()
                )
            ):
                return False
        return True

    def interceptor(self, hook: str, identity: str) -> InterceptorBinding:
        for rule in self.interceptors:
            if rule.hook == hook and rule.id == identity:
                return rule
        raise ValueError(f"Interceptor {identity!r} is not bound to {hook}")

    def execution_points(self, hook: str) -> tuple[str, ...]:
        return (
            "execution",
            *(
                point
                for extension in self.extensions
                if extension.required
                for point in extension.execution_points(hook)
            ),
        )

    def after_points(self, hook: str) -> tuple[str, ...]:
        return tuple(
            f"after:{rule.id}"
            for rule in self.interceptors
            if rule.hook == hook and "after" in rule.phases
        )


@dataclass(frozen=True, kw_only=True)
class ToolResultSpec:
    result_schema: dict[str, Json] = field(default_factory=dict)
    expires_at: datetime | None = None

    def __post_init__(self):
        valid_schema(self.result_schema)
        aware_time(self.expires_at)
        object.__setattr__(self, "result_schema", deepcopy(self.result_schema))


@dataclass(frozen=True, kw_only=True)
class ModelToolCall:
    tool_call_id: str
    name: str
    arguments: dict[str, Json]

    def __post_init__(self):
        nonblank(self.tool_call_id, "model tool call identity")
        nonblank(self.name, "tool name")
        if not isinstance(self.arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")
        finite_json(self.arguments)
        object.__setattr__(self, "arguments", deepcopy(self.arguments))


@dataclass(frozen=True, kw_only=True)
class ToolResponse:
    session_id: str
    call_id: str
    result: Json
    outcome: str = "succeeded"
    received_at: datetime | None = None

    def __post_init__(self):
        for name in ("session_id", "call_id"):
            nonblank(getattr(self, name), name)
        if self.outcome not in {"succeeded", "failed", "unknown"}:
            raise ValueError("Invalid tool report outcome")
        finite_json(self.result)
        aware_time(self.received_at)
        object.__setattr__(self, "result", deepcopy(self.result))

    def final_result(self) -> ToolResultEvent:
        from .events import ToolResultEvent

        if self.received_at is None:
            raise ValueError("Tool response requires an authoritative receipt time")
        return ToolResultEvent(
            session_id=self.session_id,
            call_id=self.call_id,
            outcome=self.outcome,
            result=self.result,
            received_at=self.received_at,
        )


@dataclass(frozen=True, kw_only=True)
class ModelResponseMetadata:
    response_id: str | None = None
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None

    def __post_init__(self):
        for name in ("response_id", "model"):
            value = getattr(self, name)
            if value is not None:
                nonblank(value, name)
        for name in ("input_tokens", "output_tokens"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer when reported")


@dataclass(frozen=True, kw_only=True)
class ModelResponse:
    session_id: str
    call_id: str
    content: str | None = None
    outcome: str = "succeeded"
    error: str | None = None
    tool_calls: tuple[ModelToolCall, ...] = ()
    stop_reason: str | None = None
    metadata: ModelResponseMetadata = field(default_factory=ModelResponseMetadata)

    def __post_init__(self):
        self._validated_output()
        object.__setattr__(self, "tool_calls", deepcopy(tuple(self.tool_calls)))

    @property
    def definitive(self) -> bool:
        return self.outcome == "failed" or self.stop_reason in {
            None,
            "stop",
            "end_turn",
            "tool_calls",
        }

    def final_result(self) -> ModelResultEvent:
        if not self.definitive:
            raise ValueError("An incomplete model report is not a Final result")
        return self._validated_output()

    def _validated_output(self) -> ModelResultEvent:
        from .events import ModelResultEvent

        return ModelResultEvent(
            session_id=self.session_id,
            call_id=self.call_id,
            outcome=self.outcome,
            content=self.content,
            error=self.error,
            tool_calls=self.tool_calls,
            stop_reason=self.stop_reason,
            metadata=self.metadata,
        )
