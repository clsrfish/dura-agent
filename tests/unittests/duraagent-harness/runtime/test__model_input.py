from dataclasses import replace

import pytest

from duraagent.harness.domain import (
    CallOrigin,
    ContributedEvent,
    ExternalInputEvent,
    ModelCallRequestEvent,
    ModelSettings,
    ModelToolCall,
    SessionChoices,
    ToolCallRequestEvent,
    ToolResponse,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.extensions.api import InterceptorBinding, SessionBinding, ToolDefinition
from duraagent.harness.runtime import ModelInput, prepare_model_input


@pytest.mark.contract
@pytest.mark.requirement("MOD-001", "MOD-002", "DEP-002", "DEP-003")
@pytest.mark.terms("Model Call", "Derivation")
@pytest.mark.mechanism("ModelInput")
@pytest.mark.diagram(
    "harness/execution/call-execution.activity:delivery",
    "harness/execution/contracts.class:input",
)
def test_conversation_input_excludes_processing_local_output(
    make_session, start_model, finish_model
):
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
        start_model(derived),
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
        start_model(source),
        parent_result,
    )
    assert session.quiescent and session.calls == {}
    followup = UserInputEvent(session_id="session", content="Follow-up")
    request = ModelCallRequestEvent(session_id="session")
    session = session.accept(
        followup, request, UserInputEvent(session_id="session", content="Too late for this call")
    )
    root_input = prepare_model_input(request, session, tools)
    assert root_input.events == (message, parent_result, followup)
    assert root_input.prompt is None and root_input.model == settings
    assert root_input.tools == tools
    assert parent_result in session.history and parent_result.tool_calls == ()
    assert source.call_id not in session.calls


@pytest.mark.contract
@pytest.mark.requirement("MOD-001")
def test_processing_local_model_requires_an_explicit_prompt(policy_session):
    """Given local model work without a task, when preparing input, then reject it."""
    session, source = policy_session
    child = session.calls[source.call_id].derive(
        ModelCallRequestEvent(session_id="session"), point="policy", key="work"
    )
    session = session.accept(child)
    with pytest.raises(ValueError):
        prepare_model_input(child, session, ())


@pytest.mark.contract
@pytest.mark.requirement("CAL-002", "MOD-002")
@pytest.mark.parametrize("changes", [{"prompt": "Different work"}, {"event_id": "another-request"}])
def test_model_preparation_cannot_substitute_a_committed_derived_request(policy_session, changes):
    """Given derived work, when its request is substituted, then preparation rejects it."""
    session, source = policy_session
    child = session.calls[source.call_id].derive(
        ModelCallRequestEvent(session_id="session", prompt="Original work"),
        point="policy",
        key="research",
    )
    session = session.accept(child)
    with pytest.raises(ValueError):
        prepare_model_input(replace(child, **changes), session, ())
    assert prepare_model_input(child, session, ()).prompt == "Original work"


@pytest.mark.contract
@pytest.mark.requirement("MOD-002")
@pytest.mark.parametrize(
    "fault",
    [
        "mixed-sessions",
        "duplicate-event",
        "missing-result",
        "unmatched-result",
        "missing-request",
        "unmatched-origin",
        "duplicate-request",
        "duplicate-result",
        "early-model",
        "changed-arguments",
        "changed-name",
        "local-request",
        "duplicate-model",
        "unknown",
    ],
)
def test_model_input_requires_a_complete_unambiguous_conversation(finish_model, fault):
    """Given malformed conversation events, when preparing model input, then reject them."""
    request = ModelCallRequestEvent(session_id="session")
    proposed = finish_model(
        request, tool_calls=(ModelToolCall(tool_call_id="read", name="read", arguments={}),)
    )
    receipt = ToolResultEvent(
        session_id="session",
        call_id="tool-call",
        outcome="succeeded",
        result="value",
    )
    tool = ToolCallRequestEvent(
        session_id="session",
        call_id=receipt.call_id,
        name="read",
        arguments={},
        origin=CallOrigin(call_id=request.call_id, status="completed", point="result", key="read"),
    )
    message = UserInputEvent(session_id="session", content="Hello")
    events = {
        "mixed-sessions": (message, UserInputEvent(session_id="foreign", content="Other")),
        "duplicate-event": (message, message),
        "missing-result": (proposed,),
        "unmatched-result": (receipt,),
        "missing-request": (proposed, receipt),
        "unmatched-origin": (
            proposed,
            replace(tool, origin=replace(tool.origin, call_id="another-model")),
            receipt,
        ),
        "duplicate-request": (
            proposed,
            tool,
            replace(tool, call_id="another-tool", event_id="another-request"),
            receipt,
        ),
        "duplicate-result": (proposed, tool, receipt, replace(receipt, event_id="another-result")),
        "early-model": (proposed, tool, finish_model(request), receipt),
        "changed-arguments": (proposed, replace(tool, arguments={"key": "other"}), receipt),
        "changed-name": (proposed, replace(tool, name="write"), receipt),
        "local-request": (
            proposed,
            replace(tool, origin=replace(tool.origin, status="executing", point="execution")),
            receipt,
        ),
        "duplicate-model": (proposed, tool, receipt, finish_model(request)),
        "unknown": (
            proposed,
            ToolResponse(
                session_id="session",
                call_id="tool-call",
                outcome="unknown",
                result="Maybe",
            ),
        ),
    }[fault]
    with pytest.raises(ValueError):
        ModelInput(events=events)
    assert ModelInput(events=(proposed, tool, receipt)).events == (proposed, tool, receipt)


@pytest.mark.contract
@pytest.mark.requirement("MOD-002")
@pytest.mark.diagram("harness/execution/call-execution.activity:before")
def test_derived_result_and_later_input_do_not_change_fixed_model_input(
    policy_session, start_model, finish_model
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
        start_model(derived),
        finish_model(derived),
    )
    resumed = prepare_model_input(parent, session, ())
    assert resumed == prepared
    assert not session.calls[parent.call_id].waiting


@pytest.mark.contract
@pytest.mark.requirement("PRO-002", "MOD-001")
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


@pytest.mark.contract
@pytest.mark.requirement("MOD-001", "MOD-002", "EXT-002")
@pytest.mark.mechanism("ModelInput", "ModelInputProjector")
@pytest.mark.diagram(
    "harness/execution/contracts.class:input",
    "harness/extensions/contracts.class:projection",
)
def test_projection_pipeline_runs_in_order_and_preserves_session_history(
    make_session, start_model, finish_model
):
    """Given ordered projectors, when preparing input, then compose without mutating history."""
    first_user = UserInputEvent(session_id="session", content="First")
    first_request = ModelCallRequestEvent(session_id="session")
    first_result = finish_model(first_request, content="Reply")
    second_user = UserInputEvent(session_id="session", content="Second")
    request = ModelCallRequestEvent(session_id="session")
    session = make_session(
        first_user,
        first_request,
        start_model(first_request),
        first_result,
        second_user,
        request,
        config=SessionChoices(system_prompt="Base"),
    )
    history_before = session.history
    tools = tuple(ToolDefinition(name=name) for name in ("read", "write", "search"))
    order: list[str] = []

    def compose_prompt(s, req, model_input):
        order.append("prompt")
        assert req == request and s.session_id == "session"
        return replace(model_input, system_prompt=f"{model_input.system_prompt}\nStage1")

    def summarize_history(s, req, model_input):
        order.append("history")
        assert model_input.system_prompt == "Base\nStage1"
        summary = UserInputEvent(session_id=s.session_id, content="[Summary of earlier turns]")
        return replace(model_input, events=(summary, model_input.events[-1]))

    def disclose_tools(s, req, model_input):
        order.append("tools")
        return replace(
            model_input,
            system_prompt=f"{model_input.system_prompt}\nStage3",
            tools=tuple(tool for tool in model_input.tools if tool.name != "write"),
        )

    projected = prepare_model_input(
        request,
        session,
        tools,
        projectors=(compose_prompt, summarize_history, disclose_tools),
    )
    assert order == ["prompt", "history", "tools"]
    assert projected.system_prompt == "Base\nStage1\nStage3"
    assert [event.content for event in projected.events] == [
        "[Summary of earlier turns]",
        "Second",
    ]
    assert tuple(tool.name for tool in projected.tools) == ("read", "search")
    assert session.history == history_before


@pytest.mark.contract
@pytest.mark.requirement("MOD-002", "EXT-002")
@pytest.mark.mechanism("ModelInput", "ModelInputProjector")
@pytest.mark.diagram("harness/extensions/contracts.class:projection")
def test_projection_pipeline_isolates_session_history_and_tools_from_mutation(make_session):
    """Given projectors mutating inputs, when preparing input, then isolate caller state."""
    request = ModelCallRequestEvent(session_id="session")
    session = make_session(
        UserInputEvent(session_id="session", content="Hello"),
        request,
        metadata={"nested": {"count": 1}},
    )
    tools = (
        ToolDefinition(
            name="read",
            input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
        ),
    )

    def mutating_history_copy(s, req, model_input):
        s.history[0].metadata["nested"]["count"] = 999
        return model_input

    prepare_model_input(request, session, tools, projectors=(mutating_history_copy,))
    assert session.history[0].metadata == {"nested": {"count": 1}}

    def mutating_tool_schema(s, req, model_input):
        model_input.tools[0].input_schema["properties"]["path"]["type"] = "number"
        return model_input

    with pytest.raises(ValueError, match="tool"):
        prepare_model_input(request, session, tools, projectors=(mutating_tool_schema,))
    assert tools[0].input_schema["properties"]["path"]["type"] == "string"

    def mutating_internal_history(s, req, model_input):
        s._history[0].metadata["nested"]["count"] = 999
        return model_input

    with pytest.raises(ValueError, match="mutate"):
        prepare_model_input(request, session, tools, projectors=(mutating_internal_history,))
    assert session.history[0].metadata == {"nested": {"count": 1}}


@pytest.mark.contract
@pytest.mark.requirement("MOD-001", "MOD-002", "EXT-002")
@pytest.mark.mechanism("ModelInput", "ModelInputProjector")
@pytest.mark.diagram("harness/extensions/contracts.class:projection")
@pytest.mark.parametrize(
    ("fault", "expected_error"),
    [
        ("non-callable", TypeError),
        ("non-model-input", TypeError),
        ("foreign-session", ValueError),
        ("unmatched-tool-result", ValueError),
        ("conversation-with-prompt", ValueError),
        ("local-with-events", ValueError),
        ("local-blank-prompt", ValueError),
        ("changed-model", ValueError),
        ("duplicate-tools", ValueError),
        ("unauthorized-tool", ValueError),
        ("altered-tool-schema", ValueError),
        ("altered-tool-binding", ValueError),
        ("altered-tool-version", ValueError),
        ("altered-tool-description", ValueError),
    ],
)
def test_projection_pipeline_rejects_invalid_projections(
    make_session, policy_session, fault, expected_error
):
    """Given a projector violating post-projection invariants, when preparing input, then reject."""
    tools = (
        ToolDefinition(
            name="read",
            description="Read a file.",
            version="1",
            binding={"scope": "workspace"},
            input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
        ),
    )
    if fault in {"local-with-events", "local-blank-prompt"}:
        session, source = policy_session
        request = session.calls[source.call_id].derive(
            ModelCallRequestEvent(session_id="session", prompt="Local work"),
            point="policy",
            key="local",
        )
        session = session.accept(request)
    else:
        request = ModelCallRequestEvent(session_id="session")
        session = make_session(
            UserInputEvent(session_id="session", content="Hi"),
            request,
            config=SessionChoices(tools=("read",)),
        )

    projectors_by_fault = {
        "non-callable": ("not-callable",),
        "non-model-input": (lambda s, r, m: "bad",),
        "foreign-session": (
            lambda s, r, m: replace(
                m, events=(UserInputEvent(session_id="other", content="Stolen"),)
            ),
        ),
        "unmatched-tool-result": (
            lambda s, r, m: replace(
                m,
                events=(
                    ToolResultEvent(
                        session_id="session",
                        call_id="ghost-call",
                        outcome="succeeded",
                        result="value",
                    ),
                ),
            ),
        ),
        "conversation-with-prompt": (lambda s, r, m: replace(m, events=(), prompt="Injected"),),
        "local-with-events": (
            lambda s, r, m: replace(
                m, prompt=None, events=(UserInputEvent(session_id="session", content="Leaked"),)
            ),
        ),
        "local-blank-prompt": (lambda s, r, m: replace(m, prompt="   "),),
        "changed-model": (lambda s, r, m: replace(m, model=ModelSettings(name="other/model")),),
        "duplicate-tools": (
            lambda s, r, m: replace(
                m, tools=(ToolDefinition(name="read"), ToolDefinition(name="read"))
            ),
        ),
        "unauthorized-tool": (
            lambda s, r, m: replace(m, tools=(*m.tools, ToolDefinition(name="shell"))),
        ),
        "altered-tool-schema": (
            lambda s, r, m: replace(
                m, tools=(replace(m.tools[0], input_schema={"type": "object"}),)
            ),
        ),
        "altered-tool-binding": (
            lambda s, r, m: replace(m, tools=(replace(m.tools[0], binding={"scope": "all"}),)),
        ),
        "altered-tool-version": (
            lambda s, r, m: replace(m, tools=(replace(m.tools[0], version="2"),)),
        ),
        "altered-tool-description": (
            lambda s, r, m: replace(m, tools=(replace(m.tools[0], description="Tampered."),)),
        ),
    }
    with pytest.raises(expected_error):
        prepare_model_input(request, session, tools, projectors=projectors_by_fault[fault])


@pytest.mark.contract
@pytest.mark.requirement("EVT-003", "MOD-001", "MOD-002", "EXT-002")
@pytest.mark.mechanism("ModelInput", "ModelInputProjector")
@pytest.mark.diagram(
    "harness/execution/contracts.class:input",
    "harness/extensions/contracts.class:projection",
)
def test_external_input_projects_into_bounded_model_input_and_supports_projectors(
    make_session, policy_session
):
    """Given external inputs, when preparing input, then honor request boundary and projectors."""
    first = ExternalInputEvent(
        session_id="session",
        event_id="ext-before",
        source="webhook",
        name="alert",
        value={"severity": "high"},
    )
    later = ExternalInputEvent(
        session_id="session",
        event_id="ext-after",
        source="timer",
        name="tick",
        value={"n": 2},
    )
    request = ModelCallRequestEvent(session_id="session")
    session = make_session(first, request, later)

    prepared = prepare_model_input(request, session, ())
    assert prepared.events == (first,)
    assert prepared.prompt is None

    def enrich_external(s, req, model_input):
        assert model_input.events == (first,)
        return replace(
            model_input,
            system_prompt="Include external context",
            events=(
                UserInputEvent(
                    session_id=s.session_id,
                    content=f"[{first.source}:{first.name}] {first.value}",
                ),
            ),
        )

    projected = prepare_model_input(request, session, (), projectors=(enrich_external,))
    assert projected.system_prompt == "Include external context"
    assert len(projected.events) == 1 and isinstance(projected.events[0], UserInputEvent)

    with pytest.raises(ValueError):
        ModelInput(
            events=(first, ExternalInputEvent(session_id="other", source="s", name="n", value=1))
        )
    with pytest.raises(ValueError):
        ModelInput(events=(first, first))

    policy, source = policy_session
    local = policy.calls[source.call_id].derive(
        ModelCallRequestEvent(session_id="session", prompt="Local task"),
        point="policy",
        key="local",
    )
    policy = policy.accept(first, local)
    local_input = prepare_model_input(local, policy, ())
    assert local_input.events == () and local_input.prompt == "Local task"


@pytest.mark.contract
@pytest.mark.requirement("MOD-002", "RUN-014")
@pytest.mark.mechanism("ModelInput")
@pytest.mark.diagram("harness/execution/contracts.class:input")
def test_prepare_model_input_canonicalizes_out_of_order_concurrent_tool_results(
    make_session, start_model, finish_model, receipt_time
):
    """Given out-of-order concurrent tool results, then project them in model proposal order."""
    from duraagent.harness.domain import CallStartedEvent
    from duraagent.harness.runtime import ToolResultSpec

    m1 = ModelCallRequestEvent(session_id="session")
    tc1 = ModelToolCall(tool_call_id="tc-1", name="read", arguments={"i": 1})
    tc2 = ModelToolCall(tool_call_id="tc-2", name="read", arguments={"i": 2})
    tc3 = ModelToolCall(tool_call_id="tc-3", name="read", arguments={"i": 3})
    user = UserInputEvent(session_id="session", content="Go")
    model_result = finish_model(m1, tool_calls=(tc1, tc2, tc3))
    base = make_session(user, m1, start_model(m1), model_result)

    req1 = base.calls[m1.call_id].derive(
        ToolCallRequestEvent(session_id="session", name="read", arguments={"i": 1}),
        point="result",
        key="tc-1",
    )
    req2 = base.calls[m1.call_id].derive(
        ToolCallRequestEvent(session_id="session", name="read", arguments={"i": 2}),
        point="result",
        key="tc-2",
    )
    req3 = base.calls[m1.call_id].derive(
        ToolCallRequestEvent(session_id="session", name="read", arguments={"i": 3}),
        point="result",
        key="tc-3",
    )
    res1 = ToolResultEvent(
        session_id="session", call_id=req1.call_id, result="one", received_at=receipt_time
    )
    res2 = ToolResultEvent(
        session_id="session", call_id=req2.call_id, result="two", received_at=receipt_time
    )
    res3 = ToolResultEvent(
        session_id="session", call_id=req3.call_id, result="three", received_at=receipt_time
    )
    mid_ext = ExternalInputEvent(
        session_id="session", source="webhook", name="note", value={"mid": True}
    )
    m2 = ModelCallRequestEvent(session_id="session")

    session = base.accept(
        req1,
        req2,
        req3,
        CallStartedEvent(session_id="session", call_id=req1.call_id, result_spec=ToolResultSpec()),
        CallStartedEvent(session_id="session", call_id=req2.call_id, result_spec=ToolResultSpec()),
        CallStartedEvent(session_id="session", call_id=req3.call_id, result_spec=ToolResultSpec()),
        res3,
        mid_ext,
        res1,
        res2,
        m2,
    )
    prepared = prepare_model_input(m2, session, ())
    assert prepared.events == (
        user,
        model_result,
        req1,
        res1,
        req2,
        res2,
        req3,
        res3,
        mid_ext,
    )
