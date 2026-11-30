"""Unit tests for atomic boundary splitting, token estimation, and ModelInput projection."""

from duraagent.harness.domain import (
    CallOrigin,
    CallStartedEvent,
    ContributedEvent,
    ExternalInputEvent,
    ModelCallRequestEvent,
    ModelResponseMetadata,
    ModelResultEvent,
    ModelSettings,
    ModelToolCall,
    Session,
    SessionChoices,
    SessionCreatedEvent,
    ToolCallRequestEvent,
    ToolResultEvent,
    UserInputEvent,
)
from duraagent.harness.extensions.api import InterceptorBinding, SessionBinding, ToolDefinition
from duraagent.harness.extensions.builtin.compaction._projection import (
    COMPACTION_EVENT_NAME,
    DERIVATION_KEY,
    INTERCEPTOR_ID,
    INTERCEPTOR_VERSION,
    estimate_active_tokens,
    latest_compaction_for_request,
    project_compacted_input,
    select_compaction_split,
)
from duraagent.harness.runtime import ModelInput, prepare_model_input


def _tool_exchange(session_id: str, model_call_id: str, tool_call_id: str, name: str):
    model_result = ModelResultEvent(
        session_id=session_id,
        call_id=model_call_id,
        content="",
        tool_calls=(ModelToolCall(tool_call_id=tool_call_id, name=name, arguments={"x": 1}),),
    )
    tool_req = ToolCallRequestEvent(
        session_id=session_id,
        name=name,
        arguments={"x": 1},
        origin=CallOrigin(
            call_id=model_call_id,
            status="completed",
            point="result",
            key=tool_call_id,
        ),
    )
    tool_res = ToolResultEvent(
        session_id=session_id,
        call_id=tool_req.call_id,
        outcome="succeeded",
        result={"ok": True},
    )
    return model_result, tool_req, tool_res


def test_select_compaction_split_never_splits_tool_call_and_result_group():
    u1 = UserInputEvent(session_id="s", content="first")
    m1 = ModelResultEvent(session_id="s", call_id="m1", content="reply")
    u2 = UserInputEvent(session_id="s", content="run tool")
    m2, trq, trs = _tool_exchange("s", "m2", "tc-1", "read")
    events = (u1, m1, u2, m2, trq, trs)

    # Requesting 2 recent events falls inside (m2, trq, trs); must expand to keep the full group.
    to_compact, to_keep = select_compaction_split(events, keep_recent_events=2)
    assert to_compact == (u1, m1, u2)
    assert to_keep == (m2, trq, trs)
    # Kept suffix must satisfy ModelInput conversation invariants.
    assert ModelInput(events=to_keep).events == to_keep


def test_select_compaction_split_keeps_interleaved_external_input_inside_tool_group():
    u1 = UserInputEvent(session_id="s", content="start")
    m1, trq, trs = _tool_exchange("s", "m1", "tc-1", "read")
    ext = ExternalInputEvent(session_id="s", source="timer", name="tick", value={"n": 1})
    events = (u1, m1, trq, ext, trs)

    to_compact, to_keep = select_compaction_split(events, keep_recent_events=1)
    assert to_compact == (u1,)
    assert to_keep == (m1, trq, ext, trs)
    assert ModelInput(events=to_keep).events == to_keep


def test_project_compacted_input_substitutes_range_and_strips_tools_for_compaction_call():
    binding = SessionBinding(
        interceptors=(
            InterceptorBinding(
                hook="model_call",
                id=INTERCEPTOR_ID,
                version=INTERCEPTOR_VERSION,
                phases=("before",),
            ),
        )
    )
    u1 = UserInputEvent(session_id="s", content="old message")
    m1_req = ModelCallRequestEvent(session_id="s")
    m1_start = CallStartedEvent(session_id="s", call_id=m1_req.call_id)
    m1_res = ModelResultEvent(session_id="s", call_id=m1_req.call_id, content="old reply")
    u2 = UserInputEvent(session_id="s", content="recent message")
    m2_req = ModelCallRequestEvent(session_id="s")

    session = Session(
        (
            SessionCreatedEvent(
                session_id="s",
                config=SessionChoices(system_prompt="Base prompt"),
                binding=binding,
            ),
            u1,
            m1_req,
            m1_start,
            m1_res,
            u2,
            m2_req,
        )
    )
    derived = session.derive_call(
        m2_req.call_id,
        ModelCallRequestEvent(session_id="s", prompt="Summarize old turns"),
        point=INTERCEPTOR_ID,
        key=DERIVATION_KEY,
    )
    session = session.accept(derived)
    tools = (ToolDefinition(name="read", description="Read file", input_schema={}),)

    # Compaction derived call gets empty tools and unchanged prompt.
    derived_input = prepare_model_input(
        derived, session, tools, projectors=(project_compacted_input,)
    )
    assert derived_input.prompt == "Summarize old turns"
    assert derived_input.events == ()
    assert derived_input.tools == ()

    # Finish derived call and commit durable compaction ContributedEvent.
    session = session.accept(
        CallStartedEvent(session_id="s", call_id=derived.call_id),
        ModelResultEvent(session_id="s", call_id=derived.call_id, content="Summary of old turns"),
        ContributedEvent(
            session_id="s",
            call_id=m2_req.call_id,
            origin_id=INTERCEPTOR_ID,
            origin_version=INTERCEPTOR_VERSION,
            hook="model_call",
            phase="before",
            name=COMPACTION_EVENT_NAME,
            value={
                "through_event_id": m1_res.event_id,
                "summary": "Summary of old turns",
                "summary_call_id": derived.call_id,
            },
        ),
        CallStartedEvent(session_id="s", call_id=m2_req.call_id),
    )

    projected = prepare_model_input(m2_req, session, tools, projectors=(project_compacted_input,))
    assert projected.events == (u2,)
    assert "Base prompt" in projected.system_prompt
    assert "Summary of old turns" in projected.system_prompt
    assert projected.tools == tools
    # Raw Session.history remains intact and unmutated.
    assert u1 in session.history and m1_res in session.history


def test_estimate_active_tokens_ignores_pre_compaction_usage_metadata():
    binding = SessionBinding(
        interceptors=(
            InterceptorBinding(
                hook="model_call",
                id=INTERCEPTOR_ID,
                version=INTERCEPTOR_VERSION,
                phases=("before",),
            ),
        )
    )
    u1 = UserInputEvent(session_id="s", content="a" * 400)
    m1_req = ModelCallRequestEvent(session_id="s")
    m1_res = ModelResultEvent(
        session_id="s",
        call_id=m1_req.call_id,
        content="short",
        metadata=ModelResponseMetadata(input_tokens=9000, output_tokens=50),
    )
    u2 = UserInputEvent(session_id="s", content="next")
    m2_req = ModelCallRequestEvent(session_id="s")
    compact_event = ContributedEvent(
        session_id="s",
        call_id=m2_req.call_id,
        origin_id=INTERCEPTOR_ID,
        origin_version=INTERCEPTOR_VERSION,
        hook="model_call",
        phase="before",
        name=COMPACTION_EVENT_NAME,
        value={
            "through_event_id": u1.event_id,
            "summary": "concise summary",
            "summary_call_id": "sum-1",
        },
    )
    m2_res = ModelResultEvent(session_id="s", call_id=m2_req.call_id, content="ok")
    u3 = UserInputEvent(session_id="s", content="follow up")
    m3_req = ModelCallRequestEvent(session_id="s")

    session = Session(
        (
            SessionCreatedEvent(
                session_id="s",
                config=SessionChoices(model=ModelSettings(name="m", context_window_tokens=1000)),
                binding=binding,
            ),
            u1,
            m1_req,
            CallStartedEvent(session_id="s", call_id=m1_req.call_id),
            m1_res,
            u2,
            m2_req,
            compact_event,
            CallStartedEvent(session_id="s", call_id=m2_req.call_id),
            m2_res,
            u3,
            m3_req,
        )
    )
    prior = latest_compaction_for_request(session, m3_req)
    assert prior is not None
    # m1_res occurred BEFORE compact_event, so its stale 9000 input_tokens must be ignored.
    tokens = estimate_active_tokens(
        session,
        (m1_res, u2, m2_res, u3),
        last_compaction=prior,
        chars_per_token=4,
    )
    assert tokens < 100
