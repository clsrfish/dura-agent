"""Unit tests for the builtin.session extension."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from duraagent.harness.domain.value_objects import ModelSettings, SessionChoices, ToolDefinition
from duraagent.harness.extensions.api import ExtensionRegistry, ToolContext, typed_value
from duraagent.harness.extensions.builtin.session import (
    SessionToolsConfig,
    register,
    session_tools,
)
from duraagent.harness.runtime import ModelContext
from tests._support.spec import spec


class _FakeRuntime:
    def __init__(self, metadata: dict | None = None) -> None:
        self.metadata = dict(metadata or {})
        self.updated_sessions: list[tuple[str, dict]] = []

    async def inspect(self, *, session_id: str):
        return SimpleNamespace(session_id=session_id, metadata=dict(self.metadata))

    async def update_session_metadata(self, session_id: str, patch: dict, *, event_id=None):
        del event_id
        self.updated_sessions.append((session_id, dict(patch)))
        for key, value in patch.items():
            if value is None:
                self.metadata.pop(key, None)
            else:
                self.metadata[key] = value
        return SimpleNamespace(session_id=session_id, metadata=dict(self.metadata))


def _tools_by_name(ext):
    return {tool.definition.name: tool for tool in ext.resolve_tools()}


@spec(
    given="session metadata",
    when="getting or updating it",
    then="hide private keys and persist",
)
async def test_session_tools_get_and_update_metadata():
    ext = session_tools()
    tools = _tools_by_name(ext)
    fake_runtime = _FakeRuntime({"_internal": "secret", "topic": "arch"})
    context = ToolContext(
        session_id="s-1",
        call_id="c-1",
        session_metadata={"_internal": "secret", "topic": "arch"},
        session_config=SessionChoices(model=ModelSettings(name="mock/v/m")),
        runtime=fake_runtime,  # type: ignore[arg-type]
    )

    info = await tools["get_session_info"].handler(  # type: ignore[misc]
        typed_value(tools["get_session_info"].arguments_type, {}),
        context,
    )
    assert info == {
        "session_id": "s-1",
        "title": None,
        "metadata": {"topic": "arch"},
        "mode": "foreground",
        "model": "mock/v/m",
    }

    updated = await tools["update_session_metadata"].handler(  # type: ignore[misc]
        typed_value(
            tools["update_session_metadata"].arguments_type,
            {"title": "  Extension Refactor  ", "metadata": {"priority": "high"}},
        ),
        context,
    )
    assert fake_runtime.updated_sessions == [
        ("s-1", {"title": "Extension Refactor", "priority": "high"})
    ]
    assert updated == {
        "session_id": "s-1",
        "title": "Extension Refactor",
        "metadata": {"topic": "arch", "title": "Extension Refactor", "priority": "high"},
    }


@spec(
    given="reserved, disallowed, or empty updates",
    when="mutating metadata",
    then="raise error",
)
async def test_session_tools_rejects_reserved_and_disallowed_keys():
    ext = session_tools(SessionToolsConfig(allow_metadata_keys=["title", "tag"]))
    tools = _tools_by_name(ext)
    fake_runtime = _FakeRuntime()
    context = ToolContext(
        session_id="s-2",
        call_id="c-2",
        runtime=fake_runtime,  # type: ignore[arg-type]
    )
    update_tool = tools["update_session_metadata"]

    for bad_key in ("archived", "archived_at", "forked_from", "_private"):
        with pytest.raises(ValueError, match="reserved"):
            await update_tool.handler(  # type: ignore[misc]
                typed_value(update_tool.arguments_type, {"metadata": {bad_key: True}}),
                context,
            )

    with pytest.raises(ValueError, match="not allowed"):
        await update_tool.handler(  # type: ignore[misc]
            typed_value(update_tool.arguments_type, {"metadata": {"other": 1}}),
            context,
        )

    with pytest.raises(ValueError, match="Provide at least one"):
        await update_tool.handler(  # type: ignore[misc]
            typed_value(update_tool.arguments_type, {}),
            context,
        )

    with pytest.raises(ValueError, match="Reserved metadata key"):
        SessionToolsConfig(allow_metadata_keys=["archived"])


@spec(
    given="auto_title_hint and hidden keys",
    when="projecting context",
    then="show state and hint",
)
def test_session_context_projection_includes_state_and_auto_title_hint():
    ext = session_tools(SessionToolsConfig(auto_title_hint=True))
    projector = ext.model_context[0]
    session = SimpleNamespace(
        session_id="s-3",
        metadata={"_hidden": 1, "env": "prod"},
    )
    model_context = ModelContext(
        system_prompt="Base prompt.",
        tools=(ToolDefinition(name="update_session_metadata"),),
    )

    projected = projector(session, None, model_context)  # type: ignore[arg-type]
    assert projected.system_prompt is not None
    assert "Current Session: id=s-3, title=(untitled)" in projected.system_prompt
    assert '"env": "prod"' in projected.system_prompt
    assert "_hidden" not in projected.system_prompt
    assert "update_session_metadata" in projected.system_prompt


@spec(
    given="ExtensionRegistry",
    when="registering builtin.session",
    then="expose both session tools",
)
def test_register_exposes_builtin_session_extension():
    registry = ExtensionRegistry()
    spec = register(registry)
    assert spec.id == "builtin.session"
    resolved = registry.resolve(registry.configure(spec))
    assert resolved.id == "builtin.session"
    assert sorted(tool.definition.name for tool in resolved.resolve_tools()) == [
        "get_session_info",
        "update_session_metadata",
    ]
