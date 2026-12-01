import asyncio
from dataclasses import FrozenInstanceError, replace

import pytest

from duraagent.harness.domain import SessionChoices
from duraagent.harness.extensions.api import CallContributions, Extension, ToolContext
from tests._support.extension_contracts import Rule, tool
from tests._support.model_catalog import contribution


@pytest.mark.contract
@pytest.mark.requirement("EXT-002", "EXT-003")
@pytest.mark.parametrize("field", ["provider_id", "provider_type"])
@pytest.mark.parametrize("value", ["", " ", None, 1])
def test_provider_contribution_coordinates_must_be_nonblank_text(field, value):
    """Given invalid contribution coordinates, when declared, then reject the unusable binding."""
    with pytest.raises(ValueError):
        replace(contribution(), **{field: value})


@pytest.mark.contract
@pytest.mark.requirement("EXT-002", "EXT-003")
def test_provider_capabilities_cannot_be_optional_or_missing_the_provider_port():
    """Given an incomplete or optional provider, when declared, then reject that capability."""
    with pytest.raises(TypeError, match="operations"):
        replace(contribution(), provider=object())
    with pytest.raises(TypeError, match="BoundProvider"):
        Extension(id="models", version="1", providers=(object(),))
    with pytest.raises(ValueError, match="bind"):
        Extension(id="models", version="1", providers=(contribution(),), bind_to_session=False)


@pytest.mark.contract
@pytest.mark.requirement("EXT-002", "EXT-003")
@pytest.mark.mechanism("Extension", "BoundTool", "CallContributions", "Composition")
@pytest.mark.diagram(
    "harness/extensions/contracts.class:contributions",
    "harness/extensions/composition.activity:validate",
)
@pytest.mark.parametrize(
    "fault",
    [
        "empty",
        "model-input-projector",
        "call-wrapper",
        "run-wrapper",
        "event-wrapper",
        "unbound-tool",
        "unbound-policy",
    ],
)
def test_extension_contributions_must_be_supported_and_durably_bound(fault):
    """Given unsupported or unbound durable behavior, when declared, then assembly rejects it."""
    with pytest.raises(TypeError if ("wrapper" in fault or "projector" in fault) else ValueError):
        if fault == "call-wrapper":
            CallContributions(wrappers=(None,))
        else:
            fields = {
                "empty": {},
                "model-input-projector": {"model_input": (None,)},
                "run-wrapper": {"run": (None,)},
                "event-wrapper": {"event_commit": (None,)},
                "unbound-tool": {"tools": (tool(),), "bind_to_session": False},
                "unbound-policy": {
                    "model_call": CallContributions(interceptors=(Rule(),)),
                    "bind_to_session": False,
                },
            }[fault]
            Extension(id="feature", version="1", **fields)


@pytest.mark.contract
@pytest.mark.requirement("EXT-002", "EXT-011")
@pytest.mark.mechanism("Extension", "LifecycleHook")
@pytest.mark.diagram("harness/extensions/contracts.class:lifecycle")
def test_extension_lifecycle_hooks_validate_callability_and_allow_nonbinding():
    """Given lifecycle hooks, when declared, then non-callable hooks fail and nonbinding works."""

    async def noop():
        return None

    extension = Extension(id="watcher", version="1", start=noop, stop=noop, bind_to_session=False)
    assert extension.start is noop and extension.stop is noop
    with pytest.raises(TypeError, match="lifecycle"):
        Extension(id="bad-start", version="1", start="not-callable")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="lifecycle"):
        Extension(id="bad-stop", version="1", stop=123)  # type: ignore[arg-type]


@pytest.mark.contract
@pytest.mark.requirement("EXT-002", "EXT-003")
def test_extension_tools_provider_validates_callability_binding_and_immutability():
    """Given tools_provider and static tools, enforce callability, binding, and tuple storage."""
    provided = tool()
    extension = Extension(id="dynamic", version="1", tools_provider=lambda: (provided,))
    assert extension.tools == ()
    assert extension.tools_provider is not None
    assert tuple(extension.tools_provider()) == (provided,)

    static_list = [provided]
    static_ext = Extension(id="static", version="1", tools=static_list)  # type: ignore[arg-type]
    static_list.clear()
    assert static_ext.tools == (provided,)

    with pytest.raises(TypeError, match="Tool provider"):
        Extension(id="bad-provider", version="1", tools_provider="not-callable")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="BoundTool"):
        Extension(id="bad-tool", version="1", tools=(object(),))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bind"):
        Extension(
            id="unbound-provider",
            version="1",
            tools_provider=lambda: (),
            bind_to_session=False,
        )


@pytest.mark.contract
@pytest.mark.requirement("EXT-012")
@pytest.mark.mechanism("ToolContext", "ToolHandler", "ToolRuntimeHandle")
@pytest.mark.diagram("harness/extensions/contracts.class:tool-context")
def test_tool_context_is_frozen_and_deeply_read_only():
    """Given nested metadata and cancellation event, when constructing ToolContext, then freeze."""
    source = {"tenant": "acme", "nested": {"flags": ["a", "b"]}}
    cancel_event = asyncio.Event()
    context = ToolContext(
        session_id="session-1",
        call_id="call-1",
        session_metadata=source,
        session_config=SessionChoices(system_prompt="Be concise."),
        cancelled=cancel_event,
    )
    source["tenant"] = "mutated"
    source["nested"]["flags"].append("c")  # type: ignore[index]
    assert context.session_metadata["tenant"] == "acme"
    assert context.session_metadata["nested"]["flags"] == ("a", "b")  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        context.session_id = "other"  # type: ignore[misc]
    with pytest.raises(TypeError):
        context.session_metadata["tenant"] = "other"  # type: ignore[index]
    with pytest.raises(TypeError):
        context.session_metadata["nested"]["new"] = 1  # type: ignore[index]
    assert not context.is_cancelled
    cancel_event.set()
    assert context.is_cancelled
    with pytest.raises(ValueError):
        ToolContext(session_id=" ", call_id="call-1")
    with pytest.raises(ValueError):
        ToolContext(session_id="s", call_id="")
    with pytest.raises(ValueError):
        ToolContext(session_id="s", call_id="c", session_metadata={"bad": float("nan")})
    with pytest.raises(ValueError):
        ToolContext(session_id="s", call_id="c", session_metadata={1: "bad"})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        ToolContext(session_id="s", call_id="c", session_metadata={"nested": {1: "bad"}})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        ToolContext(session_id="s", call_id="c", session_config="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ToolContext(session_id="s", call_id="c", cancelled="bad")  # type: ignore[arg-type]
