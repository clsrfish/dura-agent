"""Extension API contract validation and immutable contribution storage."""

import asyncio
from dataclasses import FrozenInstanceError, replace

import pytest

from duraagent.harness.domain import SessionChoices
from duraagent.harness.extensions.api import Extension, ToolContext
from tests._support.extension_contracts import tool
from tests._support.model_catalog import contribution
from tests._support.spec import spec


@spec(
    given="invalid contribution coordinates",
    when="declared",
    then="reject the unusable binding",
)
@pytest.mark.contract
@pytest.mark.parametrize("field", ["provider_id", "provider_type"])
@pytest.mark.parametrize("value", ["", " ", None, 1])
def test_provider_contribution_coordinates_must_be_nonblank_text(field, value):
    with pytest.raises(ValueError):
        replace(contribution(), **{field: value})


@spec(
    given="an incomplete or optional provider",
    when="declared",
    then="reject that capability",
)
@pytest.mark.contract
def test_provider_capabilities_cannot_be_optional_or_missing_the_provider_port():
    with pytest.raises(TypeError, match="operations"):
        replace(contribution(), provider=object())
    with pytest.raises(TypeError, match="BoundProvider"):
        Extension(id="models", version="1", providers=(object(),))  # type: ignore[arg-type]


@spec(
    given="unsupported or empty extension contributions",
    when="declared",
    then="assembly rejects",
)
@pytest.mark.contract
@pytest.mark.parametrize(
    "fault",
    [
        "empty",
        "model-input-projector",
        "model-call-type",
        "run-wrapper",
        "event-wrapper",
    ],
)
def test_extension_contributions_must_be_supported_and_durably_bound(fault):
    with pytest.raises(
        TypeError if ("wrapper" in fault or "projector" in fault or "type" in fault) else ValueError
    ):
        fields = {
            "empty": {},
            "model-input-projector": {"model_context": (None,)},
            "model-call-type": {"model_call": "invalid"},
            "run-wrapper": {"run": (None,)},
            "event-wrapper": {"event_commit": (None,)},
        }[fault]
        Extension(id="feature", version="1", **fields)


@spec(
    given="lifecycle hooks",
    when="declared",
    then="non-callable hooks fail",
)
@pytest.mark.contract
def test_extension_lifecycle_hooks_validate_callability():

    async def noop():
        return None

    extension = Extension(id="watcher", version="1", start=noop, stop=noop)
    assert extension.start is noop and extension.stop is noop
    with pytest.raises(TypeError, match="lifecycle"):
        Extension(id="bad-start", version="1", start="not-callable")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="lifecycle"):
        Extension(id="bad-stop", version="1", stop=123)  # type: ignore[arg-type]


@spec(
    given="static tool sequences or callable tool providers",
    when="ExtensionTools is constructed",
    then="validate entries and store them immutably",
)
@pytest.mark.contract
def test_extension_tools_supports_static_and_dynamic_providers():
    provided = tool()
    extension = Extension(id="dynamic", version="1", tools=lambda: (provided,))
    assert callable(extension.tools)
    assert extension.resolve_tools() == (provided,)

    static_list = [provided]
    static_ext = Extension(id="static", version="1", tools=static_list)  # type: ignore[arg-type]
    static_list.clear()
    assert static_ext.tools == (provided,)
    assert static_ext.resolve_tools() == (provided,)

    with pytest.raises(TypeError, match="BoundTool"):
        Extension(id="bad-tool", version="1", tools=(object(),))  # type: ignore[arg-type]


@spec(
    given="nested metadata and cancellation event",
    when="constructing ToolContext",
    then="freeze",
)
@pytest.mark.contract
def test_tool_context_is_frozen_and_deeply_read_only():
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
