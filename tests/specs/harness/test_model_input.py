import pytest

from duraagent.harness.domain import (
    ContributedEvent,
    ModelCallRequestEvent,
    ModelSettings,
    SessionChoices,
    ToolProposal,
    ToolReceipt,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.extensions.api import InterceptorBinding, SessionBinding, ToolDefinition
from duraagent.harness.runtime import ModelInput, prepare_model_input


@pytest.mark.spec("MOD-001", "DEP-002", "DEP-003")
@pytest.mark.terms("Model Call", "Derivation")
@pytest.mark.diagram("harness/execution/call-execution.activity:delivery")
def test_conversation_input_excludes_processing_local_output(make_session, finish_model):
    """Given local and extension results, when conversation input is prepared, then exclude them."""
    settings = ModelSettings(name="model", reasoning_effort="high", context_window_tokens=4096)
    config = SessionChoices(max_operations_per_run=16, system_prompt="Work", model=settings)
    source = ModelCallRequestEvent(session_id="session")
    message = UserInputEvent(session_id="session", content="Original")
    binding = SessionBinding(
        interceptors=(
            InterceptorBinding(hook="model_call", id="policy", version="1", phases=("before",)),
        )
    )
    session = make_session(message, source, config=config, binding=binding)
    derived = session.calls[source.call_id].derive(
        ModelCallRequestEvent(session_id="session", prompt="Research separately"),
        point="policy",
        key="research",
    )
    session = session.accept(derived)
    tools = (ToolDefinition(name="read", description="Read", input_schema={}),)
    child_input = prepare_model_input(derived, session, tools)
    assert child_input.events == ()
    assert child_input.prompt == "Research separately"
    assert child_input.model == settings
    assert child_input.tools == tools and child_input.system_prompt == "Work"
    parent_result = finish_model(source, content="Conversation answer")
    session = session.accept(
        finish_model(derived),
        ContributedEvent(
            session_id="session",
            call_id=source.call_id,
            origin_id="policy",
            origin_version="1",
            hook="model_call",
            phase="before",
            name="note",
            value="not conversation",
        ),
        parent_result,
    )
    followup = UserInputEvent(session_id="session", content="Follow-up")
    request = ModelCallRequestEvent(session_id="session")
    session = session.accept(
        followup, request, UserInputEvent(session_id="session", content="Too late for this call")
    )
    root_input = prepare_model_input(request, session, tools)
    assert root_input.events == (message, parent_result, followup)
    assert root_input.prompt is None and root_input.model == settings
    assert root_input.tools == tools
    assert session.tool_proposals() == ()


@pytest.mark.spec("MOD-001")
def test_processing_local_model_requires_an_explicit_prompt(policy_session):
    """Given local model work without a task, when preparing input, then reject it."""
    session, source = policy_session
    child = session.calls[source.call_id].derive(
        ModelCallRequestEvent(session_id="session"), point="policy", key="work"
    )
    session = session.accept(child)
    with pytest.raises(ValueError):
        prepare_model_input(child, session, ())


@pytest.mark.spec("CAL-002", "MOD-002")
@pytest.mark.parametrize("changes", [{"prompt": "Different work"}, {"event_id": "another-request"}])
def test_model_preparation_cannot_substitute_a_committed_derived_request(
    policy_session, changes, altered
):
    """Given derived work, when its request is substituted, then preparation rejects it."""
    session, source = policy_session
    child = session.calls[source.call_id].derive(
        ModelCallRequestEvent(session_id="session", prompt="Original work"),
        point="policy",
        key="research",
    )
    session = session.accept(child)
    with pytest.raises(ValueError):
        prepare_model_input(altered(child, changes), session, ())
    assert prepare_model_input(child, session, ()).prompt == "Original work"


@pytest.mark.spec("MOD-002")
@pytest.mark.parametrize(
    "fault", ["mixed-sessions", "duplicate-event", "missing-result", "unmatched-result", "unknown"]
)
def test_model_input_requires_a_complete_unambiguous_conversation(finish_model, fault):
    """Given malformed conversation events, when preparing model input, then reject them."""
    request = ModelCallRequestEvent(session_id="session")
    proposed = finish_model(
        request, tool_calls=(ToolProposal(proposal_id="read", name="read", arguments={}),)
    )
    receipt = ToolResultEvent(
        session_id="session",
        call_id="tool-call",
        model_call_id=request.call_id,
        proposal_id="read",
        outcome="succeeded",
        result="value",
    )
    message = UserInputEvent(session_id="session", content="Hello")
    events = {
        "mixed-sessions": (message, UserInputEvent(session_id="foreign", content="Other")),
        "duplicate-event": (message, message),
        "missing-result": (proposed,),
        "unmatched-result": (receipt,),
        "unknown": (
            proposed,
            ToolReceipt(
                session_id="session",
                call_id="tool-call",
                assignment_id="assignment",
                outcome="unknown",
                result="Maybe",
            ),
        ),
    }[fault]
    with pytest.raises(ValueError):
        ModelInput(events=events)
    assert ModelInput(events=(proposed, receipt)).events == (proposed, receipt)


@pytest.mark.spec("MOD-002")
@pytest.mark.diagram("harness/execution/call-execution.activity:policy")
def test_derived_result_and_later_input_do_not_change_fixed_model_input(
    policy_session, finish_model
):
    """Given a prepared Call, when later input arrives, then its pinned input remains unchanged."""
    session, parent = policy_session
    prepared = prepare_model_input(parent, session, ())
    derived = session.calls[parent.call_id].derive(
        ModelCallRequestEvent(session_id="session", prompt="Inspect"),
        point="policy",
        key="inspect",
    )
    session = session.accept(
        derived,
        UserInputEvent(session_id="session", content="For the next call"),
        finish_model(derived),
    )
    resumed = prepare_model_input(parent, session, ())
    assert resumed == prepared
    assert not session.calls[parent.call_id].waiting


@pytest.mark.spec("PRO-002", "MOD-001")
@pytest.mark.parametrize("choices", [None, (), ("search",), ("search", "read")])
def test_model_catalog_respects_recorded_tool_choices(make_session, choices):
    """Given recorded tool choices, when preparing input, then only that ordered catalog is used."""
    request = ModelCallRequestEvent(session_id="session")
    session = make_session(request, config=SessionChoices(tools=choices))
    tools = tuple(ToolDefinition(name=name) for name in ("read", "search"))
    prepared = prepare_model_input(request, session, tools)
    assert tuple(tool.name for tool in prepared.tools) == (
        ("read", "search") if choices is None else choices
    )
