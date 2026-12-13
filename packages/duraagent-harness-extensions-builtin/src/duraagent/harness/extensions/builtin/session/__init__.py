"""Agent-accessible Session introspection and controlled self-metadata tools."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace

from duraagent.harness.domain._validation import Json, finite_json
from duraagent.harness.extensions.api import (
    BoundTool,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
    ToolContext,
    ToolDefinition,
)
from duraagent.harness.runtime import ModelContext

__all__ = ["SessionToolsConfig", "register", "session_tools"]

_RESERVED_METADATA_KEYS = frozenset({"archived", "archived_at", "forked_from", "mode"})
_MAX_TITLE_LENGTH = 120


def _is_reserved_key(key: str) -> bool:
    return key in _RESERVED_METADATA_KEYS or key.startswith("_")


def _visible_metadata(metadata: Mapping[str, Json]) -> dict[str, Json]:
    return {
        key: value
        for key, value in metadata.items()
        if isinstance(key, str) and not _is_reserved_key(key)
    }


def _current_title(metadata: Mapping[str, Json]) -> str | None:
    raw = metadata.get("title")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


@dataclass(frozen=True, kw_only=True)
class SessionToolsConfig:
    auto_title_hint: bool = True
    allow_metadata_keys: list[str] | None = None

    def __post_init__(self) -> None:
        if type(self.auto_title_hint) is not bool:
            raise ValueError("auto_title_hint must be a boolean")
        if self.allow_metadata_keys is not None:
            if not isinstance(self.allow_metadata_keys, list) or any(
                not isinstance(key, str) or not key.strip() for key in self.allow_metadata_keys
            ):
                raise ValueError("allow_metadata_keys must be a list of non-empty key names")
            cleaned = sorted({key.strip() for key in self.allow_metadata_keys})
            for key in cleaned:
                if _is_reserved_key(key):
                    raise ValueError(f"Reserved metadata key cannot be allowed: {key!r}")
            object.__setattr__(self, "allow_metadata_keys", cleaned)


@dataclass(frozen=True)
class _GetSessionInfoArguments:
    pass


@dataclass(frozen=True)
class _UpdateSessionMetadataArguments:
    title: str | None = None
    metadata: dict[str, Json] | None = None


def session_tools(config: SessionToolsConfig | None = None) -> Extension:
    """Expose controlled Session context projection and self-metadata tools to the Agent."""
    settings = SessionToolsConfig() if config is None else config
    allowed_keys = (
        frozenset(settings.allow_metadata_keys)
        if settings.allow_metadata_keys is not None
        else None
    )

    async def get_session_info(arguments: _GetSessionInfoArguments, context: ToolContext) -> Json:
        del arguments
        metadata: Mapping[str, Json] = context.session_metadata
        if context.runtime is not None:
            session = await context.runtime.inspect(session_id=context.session_id)
            metadata = session.metadata
        visible = _visible_metadata(metadata)
        raw_mode = metadata.get("mode")
        mode = raw_mode if isinstance(raw_mode, str) and raw_mode else "foreground"
        model_settings = context.session_config.model
        model_name = model_settings.name if model_settings is not None else None
        return {
            "session_id": context.session_id,
            "title": _current_title(metadata),
            "metadata": visible,
            "mode": mode,
            "model": model_name,
        }

    async def update_session_metadata(
        arguments: _UpdateSessionMetadataArguments, context: ToolContext
    ) -> Json:
        if context.runtime is None:
            raise RuntimeError("Session runtime handle is unavailable")
        patch: dict[str, Json] = {}
        if arguments.title is not None:
            if not isinstance(arguments.title, str) or not arguments.title.strip():
                raise ValueError("title must be a non-empty string")
            cleaned_title = arguments.title.strip()
            if len(cleaned_title) > _MAX_TITLE_LENGTH:
                raise ValueError(f"title must be at most {_MAX_TITLE_LENGTH} characters")
            if allowed_keys is not None and "title" not in allowed_keys:
                raise ValueError("Metadata key 'title' is not allowed by session extension config")
            patch["title"] = cleaned_title
        if arguments.metadata is not None:
            if not isinstance(arguments.metadata, dict):
                raise ValueError("metadata must be a JSON object")
            finite_json(arguments.metadata)
            for key, value in arguments.metadata.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError("metadata keys must be non-empty strings")
                if _is_reserved_key(key):
                    raise ValueError(f"Metadata key {key!r} is reserved and cannot be modified")
                if allowed_keys is not None and key not in allowed_keys:
                    raise ValueError(
                        f"Metadata key {key!r} is not allowed by session extension config"
                    )
                if key == "title" and value is not None:
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError("title must be a non-empty string")
                    value = value.strip()
                    if len(value) > _MAX_TITLE_LENGTH:
                        raise ValueError(f"title must be at most {_MAX_TITLE_LENGTH} characters")
                patch[key] = value
        if not patch:
            raise ValueError("Provide at least one of 'title' or 'metadata' to update")
        updated = await context.runtime.update_session_metadata(context.session_id, patch)
        visible = _visible_metadata(updated.metadata)
        return {
            "session_id": updated.session_id,
            "title": _current_title(updated.metadata),
            "metadata": visible,
        }

    def project_session_context(session, request, model_context: ModelContext) -> ModelContext:
        del request
        title = _current_title(session.metadata)
        extra_metadata = {
            k: v for k, v in _visible_metadata(session.metadata).items() if k != "title"
        }
        title_display = repr(title) if title else "(untitled)"
        lines = [f"Current Session: id={session.session_id}, title={title_display}"]
        if extra_metadata:
            rendered = json.dumps(extra_metadata, ensure_ascii=False, sort_keys=True)
            lines.append(f"Session metadata: {rendered}")
        if settings.auto_title_hint and any(
            tool.name == "update_session_metadata" for tool in model_context.tools
        ):
            lines.append(
                "You may call `update_session_metadata` to set a concise `title` when the "
                "session is untitled or when the conversation topic shifts substantially."
            )
        section = "\n".join(lines)
        system_prompt = (
            f"{model_context.system_prompt}\n\n{section}"
            if model_context.system_prompt
            else section
        )
        return replace(model_context, system_prompt=system_prompt)

    get_info_tool = BoundTool(
        definition=ToolDefinition(
            name="get_session_info",
            description="Inspect the current Session's id, title, metadata, mode, and model.",
            input_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
        arguments_type=_GetSessionInfoArguments,
        handler=get_session_info,
    )

    update_metadata_tool = BoundTool(
        definition=ToolDefinition(
            name="update_session_metadata",
            description=(
                "Update the current Session's title or custom metadata fields. "
                "System-reserved keys cannot be modified."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Concise human-readable title for this session.",
                    },
                    "metadata": {
                        "type": "object",
                        "description": (
                            "Additional custom metadata key-value pairs to merge into this "
                            "session (set a key to null to remove it)."
                        ),
                    },
                },
                "additionalProperties": False,
            },
        ),
        arguments_type=_UpdateSessionMetadataArguments,
        handler=update_session_metadata,
    )

    ext_config: dict[str, Json] = {"auto_title_hint": settings.auto_title_hint}
    if settings.allow_metadata_keys is not None:
        ext_config["allow_metadata_keys"] = list(settings.allow_metadata_keys)

    return Extension(
        id="builtin.session",
        version="1",
        config=ext_config,
        tools=(get_info_tool, update_metadata_tool),
        model_context=(project_session_context,),
    )


def register(registry: ExtensionRegistry) -> ExtensionSpec:
    registry.register("builtin.session", "1", SessionToolsConfig, session_tools)
    return ExtensionSpec(id="builtin.session", version="1")
